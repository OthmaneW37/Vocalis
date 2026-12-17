"""Spectre de la voix sur 80 bandes Mel, en NumPy pur pour rester léger en direct.

Sert uniquement à l'affichage : les moteurs calculent leurs propres
caractéristiques. Les niveaux sont rendus entre 0 (silence) et 1 (crête).
"""

from functools import lru_cache

import numpy as np

from stt.audio_base import SR

NB_BANDES = 80
TAILLE_FENETRE = 1024           # 64 ms à 16 kHz
F_MIN, F_MAX = 60.0, 8000.0
DB_PLANCHER, DB_PLAFOND = -78.0, -24.0


def _vers_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _vers_hertz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=1)
def _banc() -> tuple[np.ndarray, np.ndarray]:
    """(fenêtre de Hann normalisée, filtres triangulaires de somme 1)."""
    bords = _vers_hertz(np.linspace(_vers_mel(F_MIN), _vers_mel(F_MAX), NB_BANDES + 2))
    pas = SR / TAILLE_FENETRE
    frequences = np.arange(TAILLE_FENETRE // 2 + 1) * pas
    filtres = np.empty((NB_BANDES, len(frequences)), dtype=np.float32)
    for i in range(NB_BANDES):
        centre = bords[i + 1]
        # Dans le grave, un triangle peut être plus étroit que deux raies de FFT.
        gauche = min(bords[i], centre - pas)
        droite = max(bords[i + 2], centre + pas)
        triangle = np.minimum((frequences - gauche) / (centre - gauche),
                              (droite - frequences) / (droite - centre))
        filtres[i] = np.maximum(triangle, 0.0)
    filtres /= filtres.sum(axis=1, keepdims=True)
    fenetre = np.hanning(TAILLE_FENETRE).astype(np.float32)
    return fenetre * (2.0 / fenetre.sum()), filtres


def colonnes(audio: np.ndarray, fins) -> np.ndarray:
    """Niveaux (80, n) des fenêtres de 64 ms se terminant aux échantillons `fins`."""
    fins = np.asarray(fins, dtype=np.int64)
    if not len(fins):
        return np.zeros((NB_BANDES, 0), dtype=np.float32)
    fenetre, filtres = _banc()
    signal = np.concatenate([np.zeros(TAILLE_FENETRE, dtype=np.float32),
                             np.asarray(audio, dtype=np.float32)])
    fins = np.clip(fins, 0, len(audio))
    trames = signal[fins[:, None] + np.arange(TAILLE_FENETRE)[None, :]]
    puissance = np.abs(np.fft.rfft(trames * fenetre, axis=1)) ** 2
    db = 10.0 * np.log10(np.maximum(puissance @ filtres.T, 1e-12))
    niveaux = (db - DB_PLANCHER) / (DB_PLAFOND - DB_PLANCHER)
    return np.clip(niveaux, 0.0, 1.0).T.astype(np.float32)


def spectrogramme(audio: np.ndarray, nb_colonnes: int = 1200) -> np.ndarray:
    """Vue d'ensemble d'un enregistrement, quelle que soit sa durée."""
    n = len(audio)
    if n == 0:
        return np.zeros((NB_BANDES, 0), dtype=np.float32)
    nb = min(nb_colonnes, max(1, n // 80))      # jamais plus fin que 5 ms
    return colonnes(audio, np.linspace(0, n, nb, endpoint=False) + TAILLE_FENETRE // 2)


def niveau_voix(rms: float) -> float:
    """Niveau perçu 0..1 : une voix normale (RMS ≈ 0,05) se place vers 0,6."""
    return float(np.clip((20.0 * np.log10(max(rms, 1e-6)) + 55.0) / 48.0, 0.0, 1.0))
