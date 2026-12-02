"""Fenêtre audio bornée pour l'aperçu périodique, sans consommer la dictée."""
import numpy as np
from stt.audio_base import SR

DUREE_FENETRE_S = 15.0
INTERVALLE_MS = 2500


def derniers_echantillons(blocs, secondes=DUREE_FENETRE_S, sr=SR):
    restant = max(0, int(secondes * sr))
    extraits = []
    for bloc in reversed(blocs):
        if restant <= 0:
            break
        extrait = bloc[-restant:]
        extraits.append(extrait)
        restant -= len(extrait)
    return np.concatenate(list(reversed(extraits))).astype(np.float32, copy=True) if extraits else np.zeros(0, dtype=np.float32)
