"""Composants sur mesure : l'écran spectral, la capture du spectre et les contrôles."""

import math
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFontMetrics, QFontMetricsF, QImage, QPainter,
                           QPen, QTextLayout)
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFrame, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QStyle,
                               QStyledItemDelegate, QWidget)

from stt.audio_base import SR

from ..controleur import ECOUTE
from ..spectre import NB_BANDES, TAILLE_FENETRE, colonnes
from .style import (ANTHRACITE, BLANC, CHARBON, ENCRE, GRIS_CHAUD, ORANGE,
                    ORANGE_PAPIER, PAPIER, PAPIER_DENSE, PIERRE, PIERRE_DOUX, SABLE,
                    TABLE_SPECTRE, animations_actives, couleur_spectre, mono, sans)

MARGE = 36                  # marge latérale commune à toutes les pages
IPS = 33                    # ms entre deux images (≈ 30 par seconde)


def filet(fort: bool = False) -> QFrame:
    """Séparateur horizontal de 1 px."""
    ligne = QFrame()
    ligne.setObjectName("filet_fort" if fort else "filet")
    ligne.setFixedHeight(1)
    return ligne


def repolir(widget: QWidget) -> None:
    """Réapplique la feuille de style après un changement de nom ou de propriété."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def definir_message(label: QLabel, texte: str, erreur: bool = False) -> None:
    label.setObjectName("erreur" if erreur else "doux")
    label.setText(texte)
    repolir(label)


def chrono(secondes: float) -> str:
    minutes, reste = divmod(max(0.0, secondes), 60)
    return f"{int(minutes):02d}:{reste:04.1f}".replace(".", ",")


class EnTete(QWidget):
    """Grand titre de page, avec sa mesure alignée sur la même ligne de base."""

    def __init__(self, titre: str, mesure: str = ""):
        super().__init__()
        self._titre = QLabel(titre)
        self._titre.setObjectName("titre")
        self._mesure = QLabel(mesure)
        self._mesure.setObjectName("mesure")
        ligne = QHBoxLayout(self)
        ligne.setContentsMargins(0, 0, 0, 0)
        ligne.addWidget(self._titre)
        ligne.addStretch(1)
        ligne.addWidget(self._mesure, 0, Qt.AlignmentFlag.AlignBottom)
        self._mesure.setContentsMargins(0, 0, 0, 9)

    def definir_mesure(self, texte: str) -> None:
        self._mesure.setText(texte)


# --- Signal en direct --------------------------------------------------------

class CapteurSpectre(QObject):
    """Découpe le micro en colonnes de 80 bandes pendant l'écoute.

    `source(secondes)` rend les derniers échantillons captés. La dernière prise
    reste disponible dans `donnees` après l'arrêt.
    """

    avance = Signal()
    PAS_S = 0.02
    CAPACITE = 600              # 12 s affichées

    def __init__(self, visible, parent=None):
        super().__init__(parent)
        self.source = None
        self._visible = visible
        self._debut = 0.0
        self._nb = 0
        self.duree = 0.0
        self.rms = 0.0
        self.donnees = np.zeros((NB_BANDES, 0), dtype=np.float32)
        self._timer = QTimer(self, interval=IPS, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._lire)

    @property
    def derniere(self) -> np.ndarray | None:
        return self.donnees[:, -1] if self.donnees.shape[1] else None

    def afficher_etat(self, etat: str) -> None:
        if etat == ECOUTE:
            self._debut, self._nb = time.monotonic(), 0
            self.duree = self.rms = 0.0
            self.donnees = np.zeros((NB_BANDES, 0), dtype=np.float32)
            self._timer.start()
        elif self._timer.isActive():
            self.duree = time.monotonic() - self._debut
            self._timer.stop()

    def _lire(self) -> None:
        self.duree = time.monotonic() - self._debut
        attendues = int(self.duree / self.PAS_S)
        nouvelles = min(attendues - self._nb, self.CAPACITE)
        self._nb = attendues
        if self.source is None or nouvelles <= 0 or not self._visible():
            return
        pas = int(self.PAS_S * SR)
        audio = self.source((nouvelles * pas + TAILLE_FENETRE) / SR)
        if not len(audio):
            return
        fins = len(audio) - pas * np.arange(nouvelles - 1, -1, -1)
        self.ajouter(colonnes(audio, fins))

    def ajouter(self, blocs: np.ndarray) -> None:
        self.donnees = np.concatenate([self.donnees, blocs], axis=1)[:, -self.CAPACITE:]
        self.avance.emit()


class Ecran(QWidget):
    """Écran noir pleine largeur : le spectrogramme réel du signal.

    Au repos et sans signal, il affiche une consigne.
    """

    depose = Signal(str)                # chemin d'un fichier lâché sur l'écran
    clique = Signal()                   # clic sur l'écran encore vide

    def __init__(self, accepte_fichiers: bool = False):
        super().__init__()
        self.setAcceptDrops(accepte_fichiers)
        self._grand = self._petit = ""
        self._legende = ""
        self._donnees = np.zeros((NB_BANDES, 0), dtype=np.float32)
        self._duree = 0.0               # durée représentée par toute la largeur
        self._origine = 0.0             # instant du bord gauche
        self._remplissage = 1.0         # part de la largeur déjà écrite
        self._chrono: float | None = None
        self._tete = False
        self._segments: list[tuple[float, float]] = []
        self._actif = -1
        self._survol = False
        self._balayage: float | None = None
        self._timer = QTimer(self, interval=IPS, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._balayer)

    # --- Contenu -------------------------------------------------------------

    def definir_consigne(self, grand: str, petit: str = "") -> None:
        self._grand, self._petit = grand, petit
        self.update()

    def afficher_fichier(self, donnees: np.ndarray, duree: float, legende: str) -> None:
        self._donnees, self._duree, self._legende = donnees, duree, legende
        self._origine, self._remplissage, self._tete = 0.0, 1.0, False
        self._chrono = None
        self._segments, self._actif = [], -1
        self.update()

    def afficher_direct(self, capteur: CapteurSpectre, ecoute: bool) -> None:
        self._donnees = capteur.donnees
        self._duree = capteur.CAPACITE * capteur.PAS_S
        presentes = self._donnees.shape[1]
        self._remplissage = presentes / capteur.CAPACITE
        self._origine = max(0.0, capteur.duree - self._duree)
        self._chrono, self._tete = capteur.duree, ecoute
        self._legende = ""
        self.update()

    def definir_segments(self, segments, actif: int = -1) -> None:
        self._segments, self._actif = list(segments), actif
        self.update()

    def effacer(self) -> None:
        self.afficher_fichier(np.zeros((NB_BANDES, 0), dtype=np.float32), 0.0, "")

    def definir_analyse(self, en_cours: bool) -> None:
        """Balaye l'écran tant qu'un moteur travaille."""
        if en_cours and self._balayage is None:
            self._balayage = 0.0
            if animations_actives():
                self._timer.start()
        elif not en_cours:
            self._balayage = None
            self._timer.stop()
        self.update()

    def _balayer(self) -> None:
        self._balayage = (self._balayage + 0.018) % 1.0
        self.update()

    # --- Dépôt de fichier ----------------------------------------------------

    def mouseReleaseEvent(self, _):
        if self.acceptDrops() and not self._donnees.shape[1]:
            self.clique.emit()

    @staticmethod
    def _fichier(evenement) -> str:
        urls = evenement.mimeData().urls()
        return urls[0].toLocalFile() if urls else ""

    def dragEnterEvent(self, e):
        if self._fichier(e):
            self._survol = True
            self.update()
            e.acceptProposedAction()

    def dragLeaveEvent(self, _):
        self._survol = False
        self.update()

    def dropEvent(self, e):
        self._survol = False
        self.update()
        if (chemin := self._fichier(e)):
            e.acceptProposedAction()
            self.depose.emit(chemin)

    # --- Dessin --------------------------------------------------------------

    def _image(self, largeur: int, hauteur: int) -> QImage:
        """Spectrogramme à la résolution exacte de l'écran, une ligne par bande Mel."""
        n = self._donnees.shape[1]
        xs = np.arange(largeur) * n // largeur
        y = (hauteur - 1 - np.arange(hauteur)) * NB_BANDES / hauteur
        bandes = y.astype(np.int64)
        pixels = (self._donnees[bandes][:, xs] * 255).astype(np.uint8)
        if hauteur >= NB_BANDES * 2.5:      # interligne : chaque bande reste lisible
            pixels[np.diff(bandes, prepend=bandes[0]) != 0] = 0
        pixels = np.ascontiguousarray(pixels)
        image = QImage(pixels.data, largeur, hauteur, largeur, QImage.Format.Format_Indexed8)
        image.setColorTable([c.rgb() for c in TABLE_SPECTRE])
        return image.copy()

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(CHARBON))
        if self._donnees.shape[1]:
            self._peindre_signal(p, w, h)
        elif self._balayage is None:
            self._peindre_consigne(p, w, h)
        if self._balayage is not None:
            x = self._balayage * w * self._remplissage
            trainee = 90
            for i in range(0, trainee, 2):
                c = QColor(ORANGE)
                c.setAlphaF(0.38 * (1 - i / trainee) ** 2)
                p.fillRect(QRectF(x - i, 0, 2, h), c)
            p.fillRect(QRectF(x, 0, 2, h), QColor(ORANGE))
        if self._survol:
            p.setPen(QPen(QColor(ORANGE), 3))
            p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        p.end()

    def _peindre_consigne(self, p, w, h):
        # Les graduations des 80 bandes, en attente de signal.
        for i in range(NB_BANDES):
            y = h - (i + 0.5) * h / NB_BANDES
            p.fillRect(QRectF(w - (16 if i % 10 else 30), y, 30, 1), QColor(ANTHRACITE))
        zone = QRect(MARGE, 0, w - 2 * MARGE - 30, h)
        grand, petit = sans(27, True), sans(11.5)
        options = Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft
        boite = QFontMetrics(grand).boundingRect(zone, options, self._grand)
        ecart = 12
        boite_petit = QFontMetrics(petit).boundingRect(zone, options, self._petit)
        y = (h - boite.height() - ecart - boite_petit.height()) // 2
        p.setFont(grand)
        p.setPen(QColor(BLANC))
        p.drawText(QRect(MARGE, y, zone.width(), boite.height()), options, self._grand)
        p.setFont(petit)
        p.setPen(QColor(PIERRE_DOUX))
        p.drawText(QRect(MARGE, y + boite.height() + ecart, zone.width(),
                         boite_petit.height()), options, self._petit)

    def _peindre_signal(self, p, w, h):
        regle = 24                          # bande des secondes, en bas
        ht = h - regle
        ratio = self.devicePixelRatioF()
        utile = w * self._remplissage
        if utile >= 1:
            p.drawImage(QRectF(0, 0, utile, ht),
                        self._image(max(1, round(utile * ratio)), max(1, round(ht * ratio))))
        if self._tete:
            p.fillRect(QRectF(utile, 0, 2, ht), QColor(ORANGE))

        # Échelle des temps
        p.setFont(mono(8))
        p.fillRect(QRectF(0, ht, w, 1), QColor(ANTHRACITE))
        if self._duree > 0:
            pas = next((s for s in (1, 2, 5, 10, 30, 60, 300, 600, 1800)
                        if w * s / self._duree >= 56), 3600)
            t = math.ceil(self._origine / pas) * pas
            while t < self._origine + self._duree:
                x = (t - self._origine) / self._duree * w
                p.fillRect(QRectF(x, ht, 1, 6), QColor(GRIS_CHAUD))
                p.setPen(QColor(PIERRE_DOUX))
                p.drawText(QRectF(x + 5, ht, 60, regle), Qt.AlignmentFlag.AlignVCenter,
                           f"{t} s" if t < 60 else f"{t // 60}:{t % 60:02d}")
                t += pas

        # Segments transcrits : le segment choisi ressort, le reste s'assombrit
        if self._segments and self._duree > 0:
            for i, (debut, fin) in enumerate(self._segments):
                x0, x1 = debut / self._duree * w, fin / self._duree * w
                if self._actif >= 0 and i != self._actif:
                    p.fillRect(QRectF(x0, 0, x1 - x0, ht), QColor(20, 20, 19, 150))
                p.fillRect(QRectF(x0, 0, 1, ht), QColor(PIERRE_DOUX))
            if 0 <= self._actif < len(self._segments):
                debut, fin = self._segments[self._actif]
                x0, x1 = debut / self._duree * w, fin / self._duree * w
                p.fillRect(QRectF(x0, ht - 1, x1 - x0, 3), QColor(ORANGE))

        if self._chrono is not None:
            self._etiquette(p, chrono(self._chrono), mono(21, True), MARGE, 18)
        elif self._legende:
            self._etiquette(p, self._legende, mono(10), MARGE, 14)

    def _etiquette(self, p, texte, police, x, y):
        fm = QFontMetricsF(police)
        texte = fm.elidedText(texte, Qt.TextElideMode.ElideMiddle, self.width() - 2 * MARGE)
        zone = QRectF(x - 10, y, fm.horizontalAdvance(texte) + 20, fm.height() + 8)
        p.fillRect(zone, QColor(CHARBON))
        p.setFont(police)
        p.setPen(QColor(BLANC))
        p.drawText(zone, Qt.AlignmentFlag.AlignCenter, texte)


# --- Contrôles ---------------------------------------------------------------

class Interrupteur(QCheckBox):
    """Case à cocher dessinée comme un inverseur de façade."""

    RAIL_L, RAIL_H, ECART = 38, 20, 12

    def __init__(self, texte: str = ""):
        super().__init__(texte)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(self.RAIL_L + self.ECART + fm.horizontalAdvance(self.text()) + 6,
                     max(32, fm.height() + 8))

    minimumSizeHint = sizeHint

    def hitButton(self, position) -> bool:
        return self.rect().contains(position)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        actif = self.isChecked()
        y = (self.height() - self.RAIL_H) / 2
        rail = QRectF(0.5, y + 0.5, self.RAIL_L - 1, self.RAIL_H - 1)
        survol = self.underMouse() or self.hasFocus()
        p.setPen(QPen(QColor(ORANGE if self.hasFocus() else ENCRE if actif or survol
                             else GRIS_CHAUD), 1))
        p.setBrush(QColor(ENCRE if actif else PAPIER_DENSE))
        p.drawRoundedRect(rail, 3, 3)
        cote = self.RAIL_H - 8
        x = self.RAIL_L - cote - 4 if actif else 4
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ORANGE if actif else GRIS_CHAUD))
        p.drawRoundedRect(QRectF(x, y + 4, cote, cote), 1.5, 1.5)
        p.setPen(QColor(ENCRE if self.isEnabled() else GRIS_CHAUD))
        p.drawText(QRectF(self.RAIL_L + self.ECART, 0, self.width(), self.height()),
                   Qt.AlignmentFlag.AlignVCenter, self.text())
        p.end()


class ChoixExclusif(QWidget):
    """Un choix parmi quelques options visibles, avec la même API qu'une QComboBox."""

    currentIndexChanged = Signal(int)

    def __init__(self):
        super().__init__()
        self._donnees: list = []
        self._groupe = QButtonGroup(self)
        self._groupe.setExclusive(True)
        self._groupe.idToggled.connect(
            lambda i, coche: coche and self.currentIndexChanged.emit(i))

    def _ajouter_bouton(self, bouton, donnee) -> None:
        bouton.setCheckable(True)
        bouton.setCursor(Qt.CursorShape.PointingHandCursor)
        self._groupe.addButton(bouton, len(self._donnees))
        self._donnees.append(donnee)
        if len(self._donnees) == 1:
            bouton.setChecked(True)

    def count(self) -> int:
        return len(self._donnees)

    def findData(self, donnee) -> int:
        return self._donnees.index(donnee) if donnee in self._donnees else -1

    def currentIndex(self) -> int:
        return self._groupe.checkedId()

    def currentData(self):
        index = self.currentIndex()
        return self._donnees[index] if index >= 0 else None

    def setCurrentIndex(self, index: int) -> None:
        if (bouton := self._groupe.button(index)) is not None:
            bouton.setChecked(True)


class Segments(ChoixExclusif):
    """Sélecteur segmenté horizontal."""

    def __init__(self):
        super().__init__()
        self._ligne = QHBoxLayout(self)
        self._ligne.setContentsMargins(0, 0, 0, 0)
        self._ligne.setSpacing(0)

    def addItem(self, libelle: str, donnee) -> None:
        if (precedent := self._groupe.button(len(self._donnees) - 1)) is not None:
            precedent.setProperty("place", "")
        bouton = QPushButton(libelle)
        bouton.setObjectName("segment")
        bouton.setProperty("place", "fin")
        self._ajouter_bouton(bouton, donnee)
        self._ligne.addWidget(bouton, 1)


class SansMolette(QObject):
    """Empêche la molette de changer une valeur quand on fait défiler la page."""

    def eventFilter(self, objet, evenement) -> bool:
        if evenement.type() == QEvent.Type.Wheel:
            evenement.ignore()
            return True
        return super().eventFilter(objet, evenement)


class JaugeGraduee(QProgressBar):
    """Progression sur une règle de cent graduations."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)
        self._phase = 0.0
        self._timer = QTimer(self, interval=IPS, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._animer)

    def _animer(self) -> None:
        self._phase = (self._phase + 1.6) % 120
        self.update()

    def showEvent(self, e):
        if animations_actives():
            self._timer.start()
        super().showEvent(e)

    def hideEvent(self, e):
        self._timer.stop()
        super().hideEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(PAPIER))
        indetermine = self.maximum() == self.minimum()
        place = 64
        pas = (self.width() - place) / 100
        for i in range(101):
            if indetermine:
                proche = max(0.0, 1 - abs(i - self._phase + 10) / 10)
                h, c = 10 + 22 * proche, QColor(ORANGE if proche > 0.05 else GRIS_CHAUD)
            else:
                faite = self.value() > 0 and i <= self.value()
                h = 32 if i == self.value() and faite else 18 if i % 10 == 0 else 10
                c = QColor(ORANGE if faite else GRIS_CHAUD)
            p.fillRect(QRectF(i * pas, self.height() - h, 1.5, h), c)
        if not indetermine:
            p.setFont(mono(12, True))
            p.setPen(QColor(ENCRE))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                       f"{self.value()} %")
        p.end()


# --- Historique --------------------------------------------------------------

ROLE_META = int(Qt.ItemDataRole.UserRole) + 1


def composer_lignes(texte: str, police, largeur: float, maximum: int) -> list[str]:
    """Coupe un texte en lignes ; la dernière finit par … s'il en reste."""
    texte = texte.replace("\n", " ")
    mise = QTextLayout(texte, police)
    mise.beginLayout()
    lignes = []
    while (ligne := mise.createLine()).isValid():
        ligne.setLineWidth(largeur)
        debut = ligne.textStart()
        if len(lignes) == maximum - 1:
            reste = texte[debut:].replace(" ", " ")
            lignes.append(QFontMetricsF(police).elidedText(
                reste, Qt.TextElideMode.ElideRight, largeur))
            break
        lignes.append(texte[debut:debut + ligne.textLength()].replace(" ", ""))
    mise.endLayout()
    return lignes


class DelegueHistorique(QStyledItemDelegate):
    """Une dictée : l'heure, le texte, la mesure.

    Le filet du bas est une jauge : sa part épaisse est proportionnelle à la
    durée de l'enregistrement.
    """

    X_TEXTE, COL_DROITE, LIGNES_MAX = 130, 150, 3

    def _lignes(self, meta, largeur):
        return composer_lignes(meta["texte"], sans(12), max(
            120, largeur - self.X_TEXTE - self.COL_DROITE - MARGE), self.LIGNES_MAX)

    def paint(self, p, option, index) -> None:
        meta = index.data(ROLE_META)
        p.save()
        r = option.rect
        choisi = bool(option.state & QStyle.StateFlag.State_Selected)
        survol = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if choisi or survol:
            p.fillRect(r, QColor(ORANGE_PAPIER if choisi else PAPIER_DENSE))

        interligne = QFontMetrics(sans(12)).height()
        y = r.top() + 15
        p.setFont(mono(11, True))
        p.setPen(QColor(ORANGE if choisi else ENCRE))
        p.drawText(QRect(r.left() + MARGE, y, 90, interligne),
                   Qt.AlignmentFlag.AlignVCenter, meta["heure"])
        p.setFont(mono(9))
        p.setPen(QColor(PIERRE))
        p.drawText(QRect(r.left() + MARGE, y + interligne, 90, interligne),
                   Qt.AlignmentFlag.AlignVCenter, meta["jour"])

        p.setFont(sans(12))
        p.setPen(QColor(ENCRE))
        for i, ligne in enumerate(self._lignes(meta, r.width())):
            p.drawText(QRect(r.left() + self.X_TEXTE, y + i * interligne,
                             r.width(), interligne), Qt.AlignmentFlag.AlignVCenter, ligne)

        droite = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        x = r.right() - MARGE - self.COL_DROITE
        p.setFont(mono(11))
        p.setPen(QColor(ENCRE))
        p.drawText(QRect(x, y, self.COL_DROITE, interligne), droite,
                   f"{meta['duree']:.1f} s".replace(".", ","))
        p.setFont(mono(9))
        p.setPen(QColor(PIERRE))
        p.drawText(QRect(x, y + interligne, self.COL_DROITE, interligne), droite, meta["moteur"])

        base = r.width() - self.X_TEXTE - MARGE
        p.fillRect(r.left() + MARGE, r.bottom(), r.width() - 2 * MARGE, 1, QColor(SABLE))
        p.fillRect(QRectF(r.left() + self.X_TEXTE, r.bottom() - 1,
                          max(3, base * meta["part"]), 2), QColor(ORANGE if choisi else ENCRE))
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        largeur = option.widget.viewport().width() if option.widget else 700
        nb = max(2, len(self._lignes(index.data(ROLE_META), largeur)))
        return QSize(largeur, nb * QFontMetrics(sans(12)).height() + 32)


def peindre_balayage(p: QPainter, zone: QRectF, nombre: int, phase: float,
                     vertical: bool = False) -> None:
    """Vague qui parcourt une rangée de graduations pendant un calcul."""
    for i in range(nombre):
        ecart = (phase * (nombre + 12) - i) % (nombre + 12)
        force = max(0.0, 1 - ecart / 12)
        c = couleur_spectre(0.25 + 0.5 * force)
        if vertical:
            pas, longueur = zone.height() / nombre, 8 + (zone.width() - 8) * force * 0.7
            p.fillRect(QRectF(zone.right() - longueur, zone.bottom() - (i + 1) * pas,
                              longueur, 1.5), c)
        else:
            pas, longueur = zone.width() / nombre, 4 + (zone.height() - 4) * force
            p.fillRect(QRectF(zone.left() + i * pas, zone.center().y() - longueur / 2,
                              2, longueur), c)

