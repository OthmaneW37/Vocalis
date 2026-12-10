"""Fenêtre audio bornée pour l'aperçu périodique, sans consommer la dictée."""
import numpy as np
from stt.audio_base import SR

DUREE_FENETRE_S = 15.0
INTERVALLE_MS = 2500
INTERVALLE_DEFAUT_S = INTERVALLE_MS / 1000
INTERVALLE_MIN_S = 1.0
INTERVALLE_MAX_S = 10.0
FENETRE_MIN_S = 5.0
FENETRE_MAX_S = 30.0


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
