"""Étape 3 : extraction de caractéristiques (spectrogramme log-Mel) et figures."""

import librosa
import numpy as np

from .audio import SR
from .palette import SPECTRE

N_FFT = 400        # fenêtre de 25 ms à 16 kHz
HOP = 160          # décalage de 10 ms → 100 trames par seconde
N_MELS = 80        # 80 bandes Mel (128 pour large-v3 / turbo)


def log_mel(audio: np.ndarray, sr: int = SR, n_mels: int = N_MELS) -> np.ndarray:
    """Spectrogramme log-Mel calculé exactement comme Whisper.

    1. STFT : fenêtres de Hann de 25 ms, pas de 10 ms
    2. Spectre de puissance |X|²
    3. Banc de filtres Mel (80 filtres triangulaires)
    4. log10, plancher à (max - 8), puis mise à l'échelle (x + 4) / 4
    """
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP, window="hann",
                        center=True, pad_mode="reflect")
    puissance = np.abs(stft[:, :-1]) ** 2
    filtres = librosa.filters.mel(sr=sr, n_fft=N_FFT, n_mels=n_mels)
    mel = filtres @ puissance
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


def figure_signal(audio: np.ndarray, sr: int = SR, titre: str = ""):
    """Forme d'onde + spectrogramme log-Mel, alignés sur le même axe du temps."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure   # import local : log_mel reste utilisable sans matplotlib

    papier, encre, pierre, sable = "#F4F1EA", "#141413", "#57534E", "#DDD7CA"
    duree = len(audio) / sr
    spec = log_mel(audio, sr)
    t = np.arange(len(audio)) / sr

    # Figure créée sans pyplot : sûr dans les threads du serveur Gradio
    # et sans effet sur le backend d'affichage du notebook.
    fig = Figure(figsize=(11, 5.6), facecolor=papier)
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    fig.subplots_adjust(left=0.07, right=0.91, top=0.92, bottom=0.1, hspace=0.28)

    ax1.plot(t, audio, linewidth=0.5, color=encre)
    ax1.set_ylabel("Amplitude")
    ax1.set_ylim(-1, 1)
    ax1.set_title(titre or "Forme d'onde (signal numérique, 16 kHz)")

    degrade = LinearSegmentedColormap.from_list("vocalis", SPECTRE)
    im = ax2.imshow(spec, origin="lower", aspect="auto", cmap=degrade,
                    extent=[0, duree, 0, spec.shape[0]])
    ax2.set_ylabel("Bande Mel")
    ax2.set_xlabel("Temps (s)")
    ax2.set_title(f"Spectrogramme log-Mel ({spec.shape[0]} × {spec.shape[1]}) "
                  "— l'« image » que lit Whisper")
    barre = fig.colorbar(im, cax=fig.add_axes([0.93, 0.1, 0.012, 0.53]), label="log-énergie")
    barre.outline.set_visible(False)

    for ax in (ax1, ax2, barre.ax):
        ax.set_facecolor(papier)
        ax.tick_params(colors=pierre, labelsize=8.5, length=4)
        ax.xaxis.label.set_color(pierre)
        ax.yaxis.label.set_color(pierre)
        for etiquette in ax.get_xticklabels() + ax.get_yticklabels():
            etiquette.set_fontfamily(["Consolas", "DejaVu Sans Mono"])
    for ax in (ax1, ax2):
        ax.title.set(color=encre, fontsize=11, fontweight="bold", position=(0, 1), ha="left")
        for cote in ("top", "right", "left"):
            ax.spines[cote].set_visible(False)
        ax.spines["bottom"].set_color(encre)
    ax1.axhline(0, color=sable, linewidth=0.8, zorder=0)
    return fig
