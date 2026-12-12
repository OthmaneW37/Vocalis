"""Détection de voix par énergie : coupe les silences de début et de fin."""

import numpy as np

from stt.audio_base import SR

TRAME_S = 0.03          # trames de 30 ms
SEUIL_MIN = 0.0012      # en dessous (dans la bande vocale > 80 Hz), c'est du silence
SEUIL_MAX = 0.05        # au-dessus, c'est de la voix même si on parle sans pause
FACTEUR_BRUIT = 3.5     # multiple du plancher de bruit (10e centile)
TRAMES_MIN = 3          # au moins 90 ms actives, sinon c'est un clic
COUPE_BASSE_HZ = 80.0   # écarte composante continue, secteur 50 Hz et vibrations micro


def filtrer_bande_vocale(audio: np.ndarray, sr: int = SR,
                         frequence_coupe: float = COUPE_BASSE_HZ) -> np.ndarray:
    """Filtre passe-haut à 80 Hz : retire le grondement micro sans toucher à la voix."""
    signal = np.asarray(audio, dtype=np.float32)
    if len(signal) < 16:
        return signal - (float(signal.mean()) if len(signal) else 0.0)
    centre = signal - float(signal.mean())
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(2, frequence_coupe, btype="highpass", fs=sr, output="sos")
        return sosfiltfilt(sos, centre).astype(np.float32)
    except ImportError:
        # Repli pur NumPy : filtre passe-haut RC du 1er ordre si scipy n'est pas installé
        rc = 1.0 / (2.0 * np.pi * frequence_coupe)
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


def rogner_silences(audio: np.ndarray, sr: int = SR, marge_s: float = 0.2) -> np.ndarray:
    """Rend la partie parlée du signal, ou un tableau vide s'il n'y a pas de voix.

    L'énergie est mesurée au-dessus de 80 Hz pour qu'un bourdonnement grave du
    microphone ne masque pas les consonnes ou les voix faibles. Le seuil vaut
    3,5 fois le plancher de bruit (10ᵉ centile), borné entre SEUIL_MIN et SEUIL_MAX.
    """
    vide = np.zeros(0, dtype=np.float32)
    n = int(TRAME_S * sr)
    nb = len(audio) // n
    if nb == 0:
        return vide
    bande_vocale = filtrer_bande_vocale(audio, sr)
    trames = bande_vocale[: nb * n].reshape(nb, n)
    rms = np.sqrt((trames ** 2).mean(axis=1))
    seuil = float(np.clip(FACTEUR_BRUIT * np.percentile(rms, 10), SEUIL_MIN, SEUIL_MAX))
    actives = np.flatnonzero(rms > seuil)
    if len(actives) < TRAMES_MIN:
        return vide
    marge = int(marge_s * sr)
    debut = max(0, int(actives[0]) * n - marge)
    fin = min(len(audio), (int(actives[-1]) + 1) * n + marge)
    return np.asarray(audio[debut:fin], dtype=np.float32)
