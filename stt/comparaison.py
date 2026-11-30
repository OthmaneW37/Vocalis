"""Comparer les moteurs sur le même signal et avec la même mesure de WER.

La démo conserve Whisper via Transformers, comme le notebook d'origine.
Le modèle maison est chargé directement, sans repli sur Whisper.
Les temps excluent le chargement des modèles.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .evaluate import normaliser, wer
from .parametres import MODELE_DEFAUT
from .resultat import Resultat

CHOIX_MOTEURS = {"Whisper": "whisper", "Modèle maison": "maison",
                 "Comparer les deux": "les_deux"}


@dataclass
class Mesure:
    moteur: str
    resultat: Resultat | None = None
    score: dict | None = None
    erreur: str = ""

    def vers_dict(self) -> dict:
        return asdict(self)


def checkpoint_maison(chemin: str | Path | None = None) -> Path:
    from vocalis.moteurs.maison import chemin_checkpoint

    fichier = Path(chemin) if chemin is not None else chemin_checkpoint()
    if not fichier.is_file():
        raise FileNotFoundError(
            "Modèle maison absent : télécharge modele_maison.pt dans le dossier "
            "modeles/ du projet (instructions dans le README). "
            f"Fichier recherché : {fichier}")
    return fichier.resolve()


@lru_cache(maxsize=1)
def _charger_maison(chemin: str, modification_ns: int):
    """Réutilise le modèle, mais le recharge si son checkpoint a changé."""
    from vocalis.moteurs.maison import MoteurMaison

    return MoteurMaison(Path(chemin))


def _transcrire_maison(audio, checkpoint=None) -> Resultat:
    fichier = checkpoint_maison(checkpoint)
    moteur = _charger_maison(str(fichier), fichier.stat().st_mtime_ns)
    return moteur.transcrire(audio, "fr")


def _transcrire_whisper(audio, nom_modele, langue, tache) -> Resultat:
    from .transcribe import transcrire

    return transcrire(audio, nom_modele, langue, tache)


def comparer(audio: np.ndarray, choix: str = "les_deux",
             nom_modele: str = MODELE_DEFAUT, langue: str | None = "fr",
             tache: str = "transcribe", reference: str = "",
             checkpoint: str | Path | None = None) -> list[Mesure]:
    """Transcrit sans masquer les échecs et applique une normalisation commune.

    Une erreur d'un moteur laisse le résultat de l'autre disponible. Sans
    référence, le WER reste absent ; une transcription vide vaut toutes les
    suppressions lorsque la référence contient des mots.
    """
    if choix not in {"whisper", "maison", "les_deux"}:
        raise ValueError("Choix de moteur inconnu.")
    if tache not in {"transcribe", "translate"}:
        raise ValueError("Tâche inconnue.")
    if choix != "whisper" and (langue not in {None, "fr"} or tache != "transcribe"):
        raise ValueError("Le modèle maison reconnaît uniquement le français et ne traduit pas.")
    if choix != "whisper":
        langue = "fr"         # les deux moteurs reçoivent la même consigne
    if reference.strip() and not normaliser(reference):
        raise ValueError("Le texte de référence doit contenir des mots.")
    signal = np.ascontiguousarray(audio, dtype=np.float32)
    if signal.ndim != 1 or not len(signal):
        raise ValueError("L'enregistrement est vide ou n'est pas en mono.")

    travaux = []
    if choix in {"whisper", "les_deux"}:
        travaux.append((f"Whisper {nom_modele}",
                        lambda: _transcrire_whisper(signal, nom_modele, langue, tache)))
    if choix in {"maison", "les_deux"}:
        travaux.append(("Modèle maison", lambda: _transcrire_maison(signal, checkpoint)))
    mesures = []
    for nom, transcrire in travaux:
        try:
            resultat = transcrire()
            score = wer(reference, resultat.texte) if reference.strip() else None
            mesures.append(Mesure(nom, resultat, score))
        except Exception as e:
            mesures.append(Mesure(nom, erreur=str(e) or type(e).__name__))
    return mesures
