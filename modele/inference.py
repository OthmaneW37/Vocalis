"""Chargement d'un checkpoint et transcription d'un signal avec le modèle maison."""

from pathlib import Path

import numpy as np
import torch

from .conformer import ConfigModele, Conformer
from .correcteur import CorrecteurPhonetique
from .decodage import decoder_faisceau, decoder_glouton
from .features import HOP, SR, LogMel
from .langue import ModeleLangueBPE
from .tokenizer import TokenizerBPE

TRANCHE_MAX_S = 20.0        # durée maximale passée au modèle en une fois
RECHERCHE_S = 5.0           # on cherche le creux d'énergie dans les 5 dernières secondes
VOLUME_CIBLE = 0.05         # volume (RMS) typique des livres audio d'entraînement
GAIN_MAX = 20.0             # n'amplifie pas un quasi-silence jusqu'à en faire du bruit
GAIN_MAX_MICRO = 30.0       # gain maximal après retrait du bourdonnement basse fréquence
FAISCEAU_DEFAUT_LM = 10     # largeur par défaut lorsqu'un modèle de langue BPE est embarqué


def _sur_cpu(objet):
    """Copie récursive avec tous les tenseurs ramenés sur CPU.

    Un tenseur sauvegardé depuis un GPU DirectML ne se recharge pas ailleurs.
    """
    if isinstance(objet, torch.Tensor):
        return objet.detach().cpu()
    if isinstance(objet, dict):
        return {cle: _sur_cpu(valeur) for cle, valeur in objet.items()}
    if isinstance(objet, (list, tuple)):
        return type(objet)(_sur_cpu(valeur) for valeur in objet)
    return objet


def sauver_checkpoint(chemin, modele: Conformer, tokenizer: TokenizerBPE, **infos) -> None:
    """Écrit un checkpoint autonome : configuration, vocabulaire et poids.

    L'écriture passe par un fichier temporaire : une coupure pendant la
    sauvegarde ne détruit pas le checkpoint précédent.
    """
    temporaire = Path(str(chemin) + ".tmp")
    torch.save(_sur_cpu({"config": modele.config.vers_dict(),
                         "fusions": [list(f) for f in tokenizer.fusions],
                         "poids": modele.state_dict(), **infos}), str(temporaire))
    temporaire.replace(chemin)


def charger_checkpoint(chemin, appareil="cpu"):
    """→ (modele en mode eval, tokenizer, dictionnaire brut du checkpoint)."""
    donnees = torch.load(str(chemin), map_location="cpu", weights_only=True)
    tokenizer = TokenizerBPE(donnees["fusions"])
    modele = Conformer(ConfigModele(**donnees["config"]))
    modele.load_state_dict(donnees["poids"])
    return modele.to(appareil).eval(), tokenizer, donnees


def decouper(audio: np.ndarray, sr: int = SR) -> list[tuple[int, int]]:
    """Découpe en tranches d'au plus TRANCHE_MAX_S, en coupant dans les creux d'énergie."""
    tranches, debut = [], 0
    maxi, recherche, trame = int(TRANCHE_MAX_S * sr), int(RECHERCHE_S * sr), int(0.03 * sr)
    while len(audio) - debut > maxi:
        zone = audio[debut + maxi - recherche: debut + maxi]
        nb = len(zone) // trame
        energie = (zone[: nb * trame].reshape(nb, trame) ** 2).mean(axis=1)
        coupe = debut + maxi - recherche + (int(energie.argmin()) * trame + trame // 2)
        tranches.append((debut, coupe))
        debut = coupe
    if len(audio) - debut > 0:
        tranches.append((debut, len(audio)))
    return tranches


def normaliser_volume(audio: np.ndarray) -> np.ndarray:
    """Ramène la voix au volume des données d'entraînement.

    Le spectrogramme n'est pas normalisé : une voix enregistrée 7 fois moins fort que
    les livres audio (micro réglé bas) décale toutes ses valeurs et dégrade la
    reconnaissance.
    """
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    if rms < 1e-4:
        return audio
    return (audio * min(VOLUME_CIBLE / rms, GAIN_MAX)).astype(np.float32)


def filtrer_grondement(audio: np.ndarray, sr: int = SR, coupe_hz: float = 60.0) -> np.ndarray:
    """Retire la composante continue et le bourdonnement grave du micro (< 60 Hz)."""
    signal = np.asarray(audio, dtype=np.float32)
    if len(signal) < 32:
        return signal
    centre = signal - float(signal.mean())
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(2, coupe_hz, btype="highpass", fs=sr, output="sos")
        return sosfiltfilt(sos, centre).astype(np.float32)
    except ImportError:
        rc = 1.0 / (2.0 * np.pi * coupe_hz)
        alpha = float(rc / (rc + 1.0 / sr))
        diff = np.empty_like(centre)
        diff[0] = 0.0
        diff[1:] = centre[1:] - centre[:-1]
        sortie = np.empty_like(centre)
        acc = 0.0
        for i in range(len(centre)):
            acc = alpha * (acc + float(diff[i]))
            sortie[i] = acc
        return sortie


def preparer_tranche(audio: np.ndarray, sr: int = SR,
                     forcer_normalisation: bool = False) -> np.ndarray:
    """Prépare un segment pour l'inférence ou l'adaptation vocale.

    Écarte le bourdonnement basse fréquence (< 60 Hz) typique des microphones PC
    et ajuste le niveau sur les seules trames parlées lorsque l'enregistrement est
    trop faible ou trop fort, sans dénaturer les audios studio déjà calibrés.
    """
    signal = np.asarray(audio, dtype=np.float32)
    rms_brut = float(np.sqrt(np.mean(signal ** 2))) if len(signal) else 0.0
    if rms_brut < 1e-4:
        return signal

    propre = filtrer_grondement(signal, sr=sr)
    rms_propre = float(np.sqrt(np.mean(propre ** 2)))
    if rms_propre < 1e-5:
        return np.zeros_like(signal)

    # Mesure le niveau sur les trames réellement parlées pour que les marges de
    # silence ne faussent pas le gain appliqué à une voix enregistrée bas.
    n = int(0.03 * sr)
    nb = len(propre) // n
    rms_actif = rms_propre
    if nb >= 4:
        trames = np.sqrt((propre[: nb * n].reshape(nb, n) ** 2).mean(axis=1))
        seuil = max(3.5 * float(np.percentile(trames, 10)), 0.0012)
        actives = trames[trames > seuil]
        if len(actives) >= 3:
            rms_actif = float(np.sqrt(np.mean(actives ** 2)))

    part_grondement = 1.0 - min(1.0, (rms_propre / max(rms_brut, 1e-9)) ** 2)
    base = propre if (forcer_normalisation or part_grondement > 0.15 or rms_actif < 0.022) else signal
    if forcer_normalisation or rms_actif < 0.022 or rms_actif > 0.16:
        gain = min(VOLUME_CIBLE / max(rms_actif, 1e-6), GAIN_MAX_MICRO)
        return np.clip(base * gain, -0.99, 0.99).astype(np.float32)
    return base.astype(np.float32)


class Transcripteur:
    def __init__(self, checkpoint: Path, largeur_faisceau: int | None = None,
                 utiliser_lm: bool = True, utiliser_correcteur: bool = True):
        self.modele, self.tokenizer, self.infos = charger_checkpoint(checkpoint)
        self.log_mel = LogMel()
        self.modele_langue: ModeleLangueBPE | None = None
        if utiliser_lm and "modele_langue" in self.infos:
            self.modele_langue = ModeleLangueBPE.depuis_dict(self.infos["modele_langue"])
        self.correcteur: CorrecteurPhonetique | None = None
        if utiliser_correcteur and "correcteur" in self.infos:
            self.correcteur = CorrecteurPhonetique.depuis_dict(self.infos["correcteur"])
        if largeur_faisceau is None:
            largeur_faisceau = FAISCEAU_DEFAUT_LM if self.modele_langue is not None else 1
        if largeur_faisceau < 1:
            raise ValueError("La largeur du faisceau doit être >= 1.")
        self.largeur_faisceau = int(largeur_faisceau)

    @torch.no_grad()
    def transcrire(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        """Signal mono 16 kHz → [(début, fin, texte)], une entrée par tranche non vide."""
        segments = []
        for debut, fin in decouper(np.asarray(audio, dtype=np.float32)):
            if fin - debut < 4 * HOP * 4:        # trop court pour le sous-échantillonnage
                continue
            tranche = preparer_tranche(np.ascontiguousarray(audio[debut:fin]))
            if float(np.sqrt(np.mean(tranche ** 2))) < 1e-4:
                continue
            mel = self.log_mel(torch.from_numpy(tranche)[None])
            log_probas, longueurs = self.modele(mel, torch.tensor([mel.shape[2]]))
            if self.largeur_faisceau > 1:
                texte = decoder_faisceau(log_probas, longueurs, self.tokenizer,
                                         largeur=self.largeur_faisceau,
                                         modele_langue=self.modele_langue)[0]
            else:
                texte = decoder_glouton(log_probas, longueurs, self.tokenizer)[0]
            if texte and self.correcteur is not None:
                texte = self.correcteur.corriger(texte)
            if texte:
                segments.append((debut / SR, fin / SR, texte))
        return segments
