"""Moteur Maison : le modèle Conformer + CTC entraîné de zéro dans `modele/`."""

import time
import threading
from pathlib import Path

import numpy as np

from stt.audio_base import SR
from stt.resultat import Resultat

from ..chemins import dossier_donnees


class ModeleMaisonAbsent(Exception):
    """Aucun checkpoint entraîné n'est disponible."""


NOM_FICHIER = "modele_maison.pt"
# Dossier `modeles/` du projet : visible quel que soit le programme qui lance l'app
# (un programme « empaqueté » Windows voit un autre %APPDATA% que l'utilisateur).
DOSSIER_PROJET = Path(__file__).resolve().parents[2] / "modeles"


def emplacements_checkpoint() -> list[Path]:
    """Où chercher le modèle maison, par ordre de priorité."""
    return [dossier_donnees() / NOM_FICHIER, DOSSIER_PROJET / NOM_FICHIER]


def chemin_checkpoint() -> Path:
    """Premier emplacement où le modèle existe, sinon le premier de la liste."""
    emplacements = emplacements_checkpoint()
    return next((c for c in emplacements if c.is_file()), emplacements[0])


class MoteurMaison:
    nom = "Modèle maison"

    def __init__(self, checkpoint: Path | None = None,
                 largeur_faisceau: int | None = None):
        if largeur_faisceau is not None and largeur_faisceau < 1:
            raise ValueError("La largeur du faisceau doit être >= 1.")
        self._verrou = threading.Lock()
        checkpoint = Path(checkpoint or chemin_checkpoint())
        if not checkpoint.is_file():
            raise ModeleMaisonAbsent(
                "cherché dans : " + ", ".join(str(c) for c in emplacements_checkpoint()))
        # PyTorch n'est importé qu'ici : l'app reste légère avec le moteur Pro.
        from modele.inference import Transcripteur

        self._transcripteur = Transcripteur(checkpoint, largeur_faisceau=largeur_faisceau)
        self.largeur_faisceau = self._transcripteur.largeur_faisceau

    def transcrire(self, audio: np.ndarray, langue: str | None = None) -> Resultat:
        with self._verrou:
            return self._transcrire(audio, langue)

    def _transcrire(self, audio, langue):
        if len(audio) == 0:
            return Resultat("", langue="fr")
        t0 = time.perf_counter()
        segments = self._transcripteur.transcrire(audio)
        return Resultat(
            texte=" ".join(t for _, _, t in segments),
            segments=segments, langue="fr",
            duree_audio=len(audio) / SR,
            temps_calcul=time.perf_counter() - t0)
