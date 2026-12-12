"""Moteurs de transcription interchangeables."""

import logging

from .base import Moteur
from .maison import ModeleMaisonAbsent, MoteurMaison, chemin_checkpoint
from .pro import MoteurPro

__all__ = ["Moteur", "MoteurPro", "MoteurMaison", "ModeleMaisonAbsent",
           "chemin_checkpoint", "creer_moteur"]

AVERTISSEMENT_REPLI = ("Le fichier du modèle maison est absent : télécharge-le dans l'onglet Modèles ; "
                       "le moteur Whisper est utilisé à la place.")


def creer_moteur(reglages) -> tuple[Moteur, str | None]:
    """Construit le moteur demandé par les réglages.

    Rend `(moteur, avertissement)` ; l'avertissement n'est pas `None` quand le
    moteur Maison a été demandé sans checkpoint et qu'on s'est replié sur Pro.
    """
    if reglages.moteur == "maison":
        try:
            return MoteurMaison(largeur_faisceau=getattr(reglages, "faisceau_maison", 1)), None
        except ModeleMaisonAbsent as e:
            logging.getLogger("vocalis").warning(
                "modèle maison introuvable (%s) : repli sur Whisper", e)
            return MoteurPro(reglages.modele_pro), AVERTISSEMENT_REPLI
    return MoteurPro(reglages.modele_pro), None
