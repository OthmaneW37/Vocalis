"""Téléchargements en arrière-plan et disponibilité des modèles."""

import threading

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QAbstractButton, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from .. import modeles
from .composants import MARGE, ChoixExclusif, EnTete, JaugeGraduee
from .style import (ENCRE, GRIS_CHAUD, ORANGE, ORANGE_PAPIER, PAPIER_DENSE, PIERRE,
                    SABLE, mono, sans)


def formater_taille(octets: int) -> str:
    mo = octets / 1024**2
    return f'{mo / 1024:.2f} Go'.replace('.', ',') if mo >= 1000 else f'{mo:.0f} Mo'


class _RangeeModele(QAbstractButton):
    """Un modèle : son nom, son dépôt d'origine et la place qu'il occupe."""

    def __init__(self, nom: str, depot: str):
        super().__init__()
        self.setText(nom)
        self._depot = depot
        self._taille: int | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def definir_taille(self, octets: int | None) -> None:
        self._taille = octets
        self.setAccessibleDescription('Absent' if octets is None else
                                      f'Installé, {formater_taille(octets)}')
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(400, 78)

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        choisi, present = self.isChecked(), self._taille is not None
        if choisi or self.underMouse():
            p.fillRect(self.rect(), QColor(ORANGE_PAPIER if choisi else PAPIER_DENSE))
        p.fillRect(MARGE, h - 1, w - 2 * MARGE, 1, QColor(SABLE))
        if choisi:
            p.fillRect(MARGE, h - 2, w - 2 * MARGE, 2, QColor(ORANGE))

        gauche = QRect(MARGE, 13, w - 2 * MARGE - 170, 28)
        p.setFont(sans(14, True))
        p.setPen(QColor(ENCRE if present else PIERRE))
        p.drawText(gauche, Qt.AlignmentFlag.AlignVCenter, self.text())
        p.setFont(mono(9))
        p.setPen(QColor(PIERRE))
        p.drawText(gauche.translated(0, 27), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self._depot, Qt.TextElideMode.ElideRight, gauche.width()))

        droite = QRect(w - MARGE - 160, 13, 160, 28)
        options = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        p.setFont(mono(14, present))
        p.setPen(QColor(ENCRE if present else GRIS_CHAUD))
        p.drawText(droite, options, formater_taille(self._taille) if present else '—')
        p.setFont(sans(9))
        p.setPen(QColor(PIERRE))
        p.drawText(droite.translated(0, 27), options, 'Installé' if present else 'À télécharger')
        if self.hasFocus():
            p.setPen(QColor(ORANGE))
            p.drawRect(self.rect().adjusted(2, 2, -3, -3))
        p.end()


class ListeModeles(ChoixExclusif):
    def __init__(self):
        super().__init__()
        colonne = QVBoxLayout(self)
        colonne.setContentsMargins(0, 0, 0, 0)
        colonne.setSpacing(0)
        self.rangees: dict[str, _RangeeModele] = {}
        for cle, (nom, depot) in modeles.CATALOGUE.items():
            self.rangees[cle] = rangee = _RangeeModele(nom, depot)
            self._ajouter_bouton(rangee, cle)
            colonne.addWidget(rangee)


class OngletModeles(QWidget):
    modele_installe = Signal(str)
    modele_supprime = Signal(str)
    _avance = Signal(object)
    _termine = Signal(str, str, bool)

    def __init__(self):
        super().__init__()
        self.occupe = False
        self._annulation = None
        self.entete = EnTete('Modèles')
        self.choix = ListeModeles()
        self.choix.currentIndexChanged.connect(lambda _: self._maj_bouton())

        self.b_telecharger = QPushButton('Télécharger')
        self.b_telecharger.setObjectName('principal')
        self.b_telecharger.clicked.connect(self.demarrer)
        self.b_annuler = QPushButton('Annuler le téléchargement')
        self.b_annuler.clicked.connect(self.annuler)
        self.b_supprimer = QPushButton('Supprimer du disque')
        self.b_supprimer.setObjectName('discret')
        self.b_supprimer.clicked.connect(self.supprimer)

        self.progression = JaugeGraduee()
        self.progression.setValue(0)
        self.progression.hide()

        self.message = QLabel('Un modèle se télécharge une seule fois, puis fonctionne hors ligne.')
        self.message.setObjectName('doux')
        self.message.setWordWrap(True)

        self._avance.connect(self._sur_avance)
        self._termine.connect(self._sur_termine)

        haut = QVBoxLayout()
        haut.setContentsMargins(MARGE, 26, MARGE, 18)
        haut.setSpacing(14)
        haut.addWidget(self.entete)
        haut.addWidget(self.message)

        boutons = QHBoxLayout()
        boutons.setSpacing(10)
        boutons.addWidget(self.b_telecharger)
        boutons.addWidget(self.b_annuler)
        boutons.addStretch(1)
        boutons.addWidget(self.b_supprimer)
        bas = QVBoxLayout()
        bas.setContentsMargins(MARGE, 20, MARGE, 24)
        bas.setSpacing(20)
        bas.addLayout(boutons)
        bas.addWidget(self.progression)

        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addLayout(haut)
        page.addWidget(self.choix)
        page.addLayout(bas)
        page.addStretch(1)
        self.rafraichir()

    def rafraichir(self):
        total = 0
        for cle, rangee in self.choix.rangees.items():
            chemin = modeles.chemin_disponible(cle)
            taille = modeles.taille_locale(chemin) if chemin else None
            total += taille or 0
            rangee.definir_taille(taille)
        self.entete.definir_mesure(f'{formater_taille(total)} sur le disque' if total else '')
        self._maj_bouton()

    def _maj_bouton(self):
        cle = self.choix.currentData()
        self.b_telecharger.setEnabled(not self.occupe and modeles.chemin_disponible(cle) is None)
        self.b_annuler.setVisible(self.occupe)
        self.b_annuler.setEnabled(self.occupe and self._annulation is not None and not self._annulation.is_set())
        self.b_supprimer.setEnabled(not self.occupe and modeles.chemin_supprimable(cle) is not None)

    def demarrer(self):
        if self.occupe:
            return
        self.occupe = True
        self._annulation = threading.Event()
        cle = self.choix.currentData()
        self.choix.setEnabled(False)
        self._maj_bouton()
        self.progression.setRange(0, 0)
        self.progression.show()
        self.message.setText(f'Téléchargement de {modeles.CATALOGUE[cle][0]}…')
        threading.Thread(target=self._travail, args=(cle, self._annulation), daemon=True).start()

    def annuler(self):
        if not self.occupe or self._annulation is None:
            return
        self._annulation.set()
        self.b_annuler.setEnabled(False)
        self.message.setText('Annulation du téléchargement…')

    def supprimer(self):
        if self.occupe:
            return
        cle = self.choix.currentData()
        if modeles.supprimer(cle):
            self.message.setText(f'{modeles.CATALOGUE[cle][0]} supprimé du dossier local.')
            self.rafraichir()
            self.modele_supprime.emit(cle)
        else:
            self.message.setText('Ce modèle provient d’un cache externe et n’est pas supprimé ici.')
            self.rafraichir()

    def _travail(self, cle, annulation):
        try:
            modeles.telecharger(cle, lambda n, total, unite: self._avance.emit((n, total, unite)), annulation)
            self._termine.emit(cle, '', False)
        except modeles.TelechargementAnnule:
            self._termine.emit(cle, '', True)
        except Exception as e:
            self._termine.emit(cle, str(e) or type(e).__name__, False)

    def _sur_avance(self, valeurs):
        n, total, unite = valeurs
        if total:
            self.progression.setRange(0, 100)
            self.progression.setValue(max(0, min(100, int(100 * n / total))))

    def _sur_termine(self, cle, erreur, annule):
        self.occupe = False
        self._annulation = None
        self.choix.setEnabled(True)
        self.progression.setRange(0, 100)
        self.progression.setValue(0 if (erreur or annule) else 100)
        self.progression.hide()
        if annule:
            self.message.setText('Téléchargement annulé.')
        elif erreur:
            self.message.setText(f'Téléchargement impossible : {erreur}')
        else:
            self.message.setText('Modèle installé et disponible hors ligne.')
        self.rafraichir()
        if not erreur and not annule:
            self.modele_installe.emit(cle)
