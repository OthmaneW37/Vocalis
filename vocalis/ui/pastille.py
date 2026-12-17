"""Pastille flottante affichée pendant la dictée (ne prend jamais le focus)."""

import time
from collections import deque

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetrics, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..controleur import ECOUTE, RELECTURE, REPOS
from ..spectre import niveau_voix
from .composants import IPS, chrono, peindre_balayage
from .style import (ANTHRACITE, BLANC, CHARBON, ORANGE, PAPIER, dessiner_marque, mono,
                    sans)

HAUTEUR, NB_BARRES, PAS = 56, 44, 4
X_CONTENU, MARGE = 56, 20
LARGEUR_ONDE = NB_BARRES * PAS
LARGEUR_MAX = 620
SEUIL_PIC = 0.78                # au-dessus, la barre passe à l'orange


class Pastille(QWidget):
    def __init__(self):
        super().__init__(None,
                         Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool
                         | Qt.WindowType.WindowDoesNotAcceptFocus
                         | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.etat = REPOS
        self.texte = ""
        self._niveaux = deque([0.0] * NB_BARRES, maxlen=NB_BARRES)
        self._halo = 0.0
        self._phase = 0.0
        self._debut = 0.0
        self._animation = QTimer(self, interval=IPS, timerType=Qt.TimerType.PreciseTimer)
        self._animation.timeout.connect(self._animer)
        self._masquage = QTimer(self, singleShot=True)
        self._masquage.timeout.connect(self._fin_message)

    # --- API -----------------------------------------------------------------

    def afficher_etat(self, etat: str) -> None:
        self.etat = etat
        self._masquage.stop()
        if etat == REPOS:
            self._animation.stop()
            self.hide()
            return
        self.texte = ("Écoute…" if etat == ECOUTE
                      else "Relecture locale…" if etat == RELECTURE
                      else "Transcription…")
        if etat == ECOUTE:
            self._niveaux.extend([0.0] * NB_BARRES)
            self._halo = 0.0
            self._debut = time.monotonic()
        self._animation.start()
        self._montrer()

    def afficher_niveau(self, rms: float) -> None:
        self._niveaux.append(niveau_voix(rms))

    def afficher_message(self, texte: str, duree_ms: int = 2500) -> None:
        if self.etat != REPOS:
            return                      # ne pas masquer l'écoute en cours
        self.texte = texte
        self._montrer()
        self._masquage.start(duree_ms)

    # --- Interne -------------------------------------------------------------

    def _fin_message(self) -> None:
        if self.etat == REPOS:
            self.hide()

    def _animer(self) -> None:
        self._phase = (self._phase + 0.025) % 1.0
        self._halo = max(self._niveaux[-1], self._halo * 0.86)
        self.update()

    def _largeur(self) -> int:
        texte = QFontMetrics(sans(11, True)).horizontalAdvance(self.texte) + 4
        if self.etat == ECOUTE:
            return X_CONTENU + LARGEUR_ONDE + 18 + 66 + MARGE
        if self.etat == REPOS:
            return min(LARGEUR_MAX, X_CONTENU + texte + MARGE)
        return MARGE + LARGEUR_ONDE + 18 + texte + MARGE

    def _montrer(self) -> None:
        self.setFixedSize(self._largeur(), HAUTEUR)
        ecran = QGuiApplication.primaryScreen()
        if ecran is not None:
            zone = ecran.availableGeometry()
            self.move(zone.center().x() - self.width() // 2, zone.bottom() - HAUTEUR - 40)
        self.show()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, cy = self.width(), HAUTEUR / 2
        p.setPen(QPen(QColor(ANTHRACITE), 1))
        p.setBrush(QColor(CHARBON))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, HAUTEUR - 1), 4, 4)
        p.setPen(Qt.PenStyle.NoPen)

        if self.etat == ECOUTE:
            cx = X_CONTENU / 2 + 2
            halo = QColor(ORANGE)
            halo.setAlpha(80)
            for rayon, couleur in ((9 + 11 * self._halo, halo), (8, QColor(ORANGE))):
                p.setBrush(couleur)
                p.drawEllipse(QRectF(cx - rayon, cy - rayon, 2 * rayon, 2 * rayon))
            for i, niveau in enumerate(self._niveaux):
                h = 2 + 34 * niveau
                p.fillRect(QRectF(X_CONTENU + i * PAS, cy - h / 2, 2, h),
                           QColor(ORANGE if niveau > SEUIL_PIC else PAPIER))
            x, police = X_CONTENU + LARGEUR_ONDE + 18, mono(12, True)
            texte = chrono(time.monotonic() - self._debut)
        elif self.etat == REPOS:
            dessiner_marque(p, QRectF(18, cy - 10, 22, 20), BLANC, ORANGE)
            x, police, texte = X_CONTENU, sans(11, True), self.texte
        else:
            peindre_balayage(p, QRectF(MARGE, 10, LARGEUR_ONDE, HAUTEUR - 20),
                             NB_BARRES, self._phase)
            x, police, texte = MARGE + LARGEUR_ONDE + 18, sans(11, True), self.texte

        p.setPen(QColor(BLANC))
        p.setFont(police)
        place = int(w - x - MARGE + 8)
        p.drawText(QRectF(x, 0, place, HAUTEUR), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(texte, Qt.TextElideMode.ElideRight, place))
        p.end()
