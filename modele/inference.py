"""Chargement d'un checkpoint et transcription d'un signal avec le modèle maison."""

from pathlib import Path

import numpy as np
import torch

from .conformer import ConfigModele, Conformer
from .decodage import decoder_faisceau, decoder_glouton
from .features import HOP, SR, LogMel
from .tokenizer import TokenizerBPE

TRANCHE_MAX_S = 20.0        # durée maximale passée au modèle en une fois
RECHERCHE_S = 5.0           # on cherche le creux d'énergie dans les 5 dernières secondes
VOLUME_CIBLE = 0.05         # volume (RMS) typique des livres audio d'entraînement
GAIN_MAX = 20.0             # n'amplifie pas un quasi-silence jusqu'à en faire du bruit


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


class Transcripteur:
    def __init__(self, checkpoint: Path, largeur_faisceau: int = 1):
        if largeur_faisceau < 1:
            raise ValueError("La largeur du faisceau doit être >= 1.")
        self.modele, self.tokenizer, self.infos = charger_checkpoint(checkpoint)
        self.log_mel = LogMel()
        self.largeur_faisceau = int(largeur_faisceau)

    @torch.no_grad()
    def transcrire(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        """Signal mono 16 kHz → [(début, fin, texte)], une entrée par tranche non vide."""
        segments = []
        for debut, fin in decouper(np.asarray(audio, dtype=np.float32)):
            if fin - debut < 4 * HOP * 4:        # trop court pour le sous-échantillonnage
                continue
            tranche = normaliser_volume(np.ascontiguousarray(audio[debut:fin]))
            mel = self.log_mel(torch.from_numpy(tranche)[None])
            log_probas, longueurs = self.modele(mel, torch.tensor([mel.shape[2]]))
            if self.largeur_faisceau > 1:
                texte = decoder_faisceau(log_probas, longueurs, self.tokenizer,
                                         largeur=self.largeur_faisceau)[0]
            else:
                texte = decoder_glouton(log_probas, longueurs, self.tokenizer)[0]
            if texte:
                segments.append((debut / SR, fin / SR, texte))
        return segments
