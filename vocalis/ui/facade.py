"""La façade : règle de navigation et déclencheur de dictée.

La règle porte 80 graduations, une par bande Mel lue par les moteurs. Au repos,
une aiguille orange y désigne la page ouverte, comme sur un cadran de radio.
Pendant l'écoute, la façade passe au noir et chaque graduation affiche l'énergie
réelle de sa bande.
"""

import math

import numpy as np
from PySide6.QtCore import (QEasingCurve, QRectF, QSize, Qt, QTimer, QVariantAnimation,
                            Signal)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QLabel, QVBoxLayout,
                               QWidget)

from ..controleur import ECOUTE, REPOS
from ..spectre import NB_BANDES, niveau_voix
from .composants import IPS, peindre_balayage
from .style import (ANTHRACITE, BLANC, CHARBON, ENCRE, GRIS_CHAUD, ORANGE,
                    ORANGE_FONCE, ORANGE_HOVER, PAPIER_DENSE, PIERRE, PIERRE_DOUX,
                    SABLE, animations_actives, couleur_spectre, dessiner_marque,
                    melange, mono, sans)

LARGEUR = 252
MARGE = 24


class _Station(QAbstractButton):
    """Nom d'une page posé sur la règle."""

    def __init__(self, libelle: str, regle: "Regle"):
        super().__init__(regle)
        self._regle = regle
        self.setText(libelle)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._au_clavier = False

    def focusInEvent(self, e):
        self._au_clavier = e.reason() in (Qt.FocusReason.TabFocusReason,
                                          Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(e)

    def enterEvent(self, e):
        self._regle.update()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._regle.update()
        super().leaveEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        nuit = self._regle.nuit
        if self.isChecked() or self.underMouse():
            couleur = melange(ENCRE, BLANC, nuit)
        else:
            couleur = melange(PIERRE, PIERRE_DOUX, nuit)
        p.setFont(sans(12.5, self.isChecked()))
        p.setPen(couleur)
        p.drawText(self.rect().adjusted(MARGE, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter,
                   self.text())
        if self.hasFocus() and self._au_clavier:
            largeur = p.fontMetrics().horizontalAdvance(self.text())
            p.fillRect(QRectF(MARGE, self.height() - 4, largeur, 1), QColor(ORANGE))
        p.end()


class Regle(QWidget):
    """Navigation sur 80 graduations, analyseur de spectre pendant l'écoute."""

    page_choisie = Signal(int)
    PORTEE = 92                 # longueur maximale d'une graduation

    def __init__(self, pages: list[tuple[str, int]]):
        """`pages` : (libellé, index de la page), de haut en bas."""
        super().__init__()
        self.nuit = 0.0
        self.etat = REPOS
        self._niveaux = np.zeros(NB_BANDES, dtype=np.float32)
        self._cible = np.zeros(NB_BANDES, dtype=np.float32)
        self._phase = 0.0
        self._stations: dict[int, _Station] = {}
        groupe = QButtonGroup(self)
        for libelle, index in pages:
            station = _Station(libelle, self)
            station.clicked.connect(lambda _=False, i=index: self.page_choisie.emit(i))
            groupe.addButton(station)
            self._stations[index] = station
        self._rangs = {index: rang for rang, (_, index) in enumerate(pages)}
        self._aiguille = self._bande(0)
        self._glisse = QVariantAnimation(self, duration=320)
        self._glisse.setEasingCurve(QEasingCurve.Type.OutExpo)
        self._glisse.valueChanged.connect(self._deplacer)
        self.setMinimumHeight(270)

    def _bande(self, rang: int) -> float:
        """Graduation (depuis le haut) de la page numéro `rang`."""
        return (rang + 0.5) * NB_BANDES / len(self._stations)

    def _deplacer(self, valeur) -> None:
        self._aiguille = valeur
        self.update()

    def ouvrir(self, index: int) -> None:
        self._stations[index].setChecked(True)
        arrivee = self._bande(self._rangs[index])
        self._glisse.stop()
        if self.isVisible() and animations_actives():
            self._glisse.setStartValue(float(self._aiguille))
            self._glisse.setEndValue(float(arrivee))
            self._glisse.start()
        else:
            self._deplacer(arrivee)

    def definir_niveaux(self, colonne) -> None:
        self._cible = colonne

    def animer(self) -> None:
        """Montée immédiate, retombée douce, comme un vumètre."""
        cible = self._cible if self.etat == ECOUTE else np.zeros_like(self._niveaux)
        self._niveaux = np.maximum(cible, self._niveaux * 0.82)
        self._phase = (self._phase + 0.02) % 1.0
        self.update()

    def resizeEvent(self, _):
        pas = self.height() / len(self._stations)
        for index, station in self._stations.items():
            milieu = (self._rangs[index] + 0.5) * pas
            station.setGeometry(0, round(milieu - 18), self.width(), 36)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, pas = self.width(), self.height() / NB_BANDES
        if self.etat not in (REPOS, ECOUTE):
            peindre_balayage(p, QRectF(w - self.PORTEE, 0, self.PORTEE, self.height()),
                             NB_BANDES, self._phase, vertical=True)
        else:
            survol = next((self._bande(self._rangs[i]) for i, s in self._stations.items()
                           if s.underMouse() and not s.isChecked()), None)
            for i in range(NB_BANDES):
                centre = i + 0.5
                longueur = 13.0 if i % 10 == 0 else 7.0
                longueur += 30 * math.exp(-((centre - self._aiguille) / 2.6) ** 2)
                if survol is not None:
                    longueur += 14 * math.exp(-((centre - survol) / 2.2) ** 2)
                niveau = float(self._niveaux[NB_BANDES - 1 - i])    # graves en bas
                longueur += (4 + self.PORTEE * niveau - longueur) * self.nuit
                couleur = melange(melange(GRIS_CHAUD, ENCRE, (longueur - 7) / 30),
                                  couleur_spectre(0.22 + 0.78 * niveau), self.nuit)
                p.fillRect(QRectF(w - longueur, centre * pas - 0.75, longueur, 1.5), couleur)
        y = self._aiguille * pas
        depart = w - self.PORTEE + 34 * self.nuit
        p.fillRect(QRectF(depart, y - 1.25, w - depart, 2.5), QColor(ORANGE))
        p.end()


class Declencheur(QAbstractButton):
    """Le grand disque orange : démarre ou termine une dictée."""

    RAYON = 34

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(112)
        self.nuit = 0.0
        self.etat = REPOS
        self.raccourci = ""
        self._niveau = 0.0
        self._phase = 0.0
        self._maj_texte()

    def sizeHint(self) -> QSize:
        return QSize(LARGEUR, 112)

    def _maj_texte(self) -> None:
        self.setText({REPOS: "Dicter", ECOUTE: "Terminer"}.get(self.etat, "Transcription"))
        self.setEnabled(self.etat in (REPOS, ECOUTE))

    def afficher_etat(self, etat: str) -> None:
        self.etat, self._niveau = etat, 0.0
        self._maj_texte()
        self.update()

    def afficher_niveau(self, rms: float) -> None:
        self._niveau = max(niveau_voix(rms), self._niveau * 0.85)

    def animer(self) -> None:
        self._phase = (self._phase + 0.025) % 1.0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy, r = MARGE + self.RAYON + 8, self.height() / 2, float(self.RAYON)

        def disque(rayon, couleur):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(couleur)
            p.drawEllipse(QRectF(cx - rayon, cy - rayon, 2 * rayon, 2 * rayon))

        if self.etat == ECOUTE:
            halo = QColor(ORANGE)
            halo.setAlpha(70)
            disque(r - 4 + 15 * self._niveau, halo)
            disque(r - 6, QColor(ORANGE_HOVER if self.underMouse() else ORANGE))
            p.fillRect(QRectF(cx - 8, cy - 8, 16, 16), QColor(BLANC))
        elif self.etat == REPOS:
            disque(r, QColor(ORANGE_FONCE if self.isDown() else
                             ORANGE_HOVER if self.underMouse() else ORANGE))
        else:
            for i in range(28):
                force = max(0.0, 1 - ((self._phase * 28 - i) % 28) / 12)
                angle = 2 * math.pi * i / 28 - math.pi / 2
                p.setPen(QPen(couleur_spectre(0.25 + 0.5 * force), 2))
                dx, dy = math.cos(angle), math.sin(angle)
                p.drawLine(round(cx + dx * (r - 11)), round(cy + dy * (r - 11)),
                           round(cx + dx * r), round(cy + dy * r))
        if self.hasFocus():
            p.setPen(QPen(melange(ENCRE, BLANC, self.nuit), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(cx - r - 5, cy - r - 5, 2 * r + 10, 2 * r + 10))

        x = cx + r + 18
        p.setFont(sans(13, True))
        p.setPen(melange(ENCRE, BLANC, self.nuit))
        p.drawText(QRectF(x, cy - 24, self.width() - x, 24), Qt.AlignmentFlag.AlignVCenter,
                   self.text())
        if self.etat in (REPOS, ECOUTE):
            p.setFont(mono(9))
            p.setPen(melange(PIERRE, PIERRE_DOUX, self.nuit))
            p.drawText(QRectF(x, cy + 2, self.width() - x - 6, 20),
                       Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(self.raccourci, Qt.TextElideMode.ElideRight,
                                                  int(self.width() - x - 6)))
        p.end()


class Facade(QWidget):
    """Colonne de gauche : marque, règle, état du moteur et déclencheur."""

    def __init__(self, pages: list[tuple[str, int]]):
        super().__init__()
        self.setFixedWidth(LARGEUR)
        self.nuit = 0.0
        self._etat = REPOS
        self.regle = Regle(pages)
        self.declencheur = Declencheur()
        self.statut = QLabel("")
        self.statut.setWordWrap(True)
        self.statut.setContentsMargins(MARGE, 0, MARGE, 0)
        self.statut.setMinimumHeight(52)
        self.statut.setAlignment(Qt.AlignmentFlag.AlignBottom)

        colonne = QVBoxLayout(self)
        colonne.setContentsMargins(0, 92, 0, 10)
        colonne.setSpacing(0)
        colonne.addWidget(self.regle, 1)
        colonne.addSpacing(18)
        colonne.addWidget(self.statut)
        colonne.addWidget(self.declencheur)

        self._fondu = QVariantAnimation(self, duration=220)
        self._fondu.valueChanged.connect(self._definir_nuit)
        self._images = QTimer(self, interval=IPS, timerType=Qt.TimerType.PreciseTimer)
        self._images.timeout.connect(self._animer)
        self._teinter_statut()

    def _teinter_statut(self) -> None:
        self.statut.setStyleSheet(
            f"font-size: 9pt; color: {PIERRE_DOUX if self.nuit > 0.5 else PIERRE};")

    def _definir_nuit(self, valeur) -> None:
        bascule = (self.nuit > 0.5) != (valeur > 0.5)
        self.nuit = self.regle.nuit = self.declencheur.nuit = float(valeur)
        if bascule:
            self._teinter_statut()
        self.update()
        self.regle.update()
        self.declencheur.update()

    def _animer(self) -> None:
        if self.isVisible():
            self.regle.animer()
            self.declencheur.animer()

    def afficher_etat(self, etat: str) -> None:
        self._etat = self.regle.etat = etat
        self.declencheur.afficher_etat(etat)
        arrivee = 0.0 if etat == REPOS else 1.0
        if etat == REPOS:
            self._images.stop()
            self.regle.definir_niveaux(np.zeros(NB_BANDES, dtype=np.float32))
        else:
            self._images.start()
        self._fondu.stop()
        if self.isVisible() and animations_actives() and self.nuit != arrivee:
            self._fondu.setStartValue(float(self.nuit))
            self._fondu.setEndValue(arrivee)
            self._fondu.start()
        else:
            self._definir_nuit(arrivee)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), melange(PAPIER_DENSE, CHARBON, self.nuit))
        p.fillRect(self.width() - 1, 0, 1, self.height(), melange(SABLE, ANTHRACITE, self.nuit))
        encre = melange(ENCRE, BLANC, self.nuit)
        dessiner_marque(p, QRectF(MARGE, 32, 33, 30), encre, ORANGE)
        p.setFont(sans(19, True))
        p.setPen(encre)
        p.drawText(QRectF(MARGE + 44, 24, 180, 44), Qt.AlignmentFlag.AlignVCenter, "Vocalis")
        p.end()
