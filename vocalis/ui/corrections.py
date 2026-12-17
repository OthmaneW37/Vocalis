"""Dictionnaire personnel de remplacements locaux."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .composants import MARGE, EnTete, Interrupteur, definir_message, filet
from .style import PIERRE, sans


class OngletCorrections(QWidget):
    enregistres = Signal(object, bool)

    def __init__(self, reglages):
        super().__init__()
        self.entete = EnTete('Corrections')
        note = QLabel('Vocalis remplace ces mots dans chaque dictée. Seuls les mots entiers '
                      'sont remplacés, sans tenir compte des majuscules.')
        note.setObjectName('doux')
        note.setWordWrap(True)
        self.actif = Interrupteur('Appliquer mes corrections pendant la dictée')
        self.actif.setChecked(reglages.corrections_actives)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(['Vocalis entend', 'Il écrit'])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(46)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for source, cible in reglages.corrections.items():
            self.ajouter(source, cible)

        self.message = QLabel('')
        self.message.setObjectName('doux')

        ajouter = QPushButton('Ajouter une correction')
        supprimer = QPushButton('Supprimer la ligne')
        supprimer.setObjectName('discret')
        enregistrer = QPushButton('Enregistrer')
        enregistrer.setObjectName('principal')
        ajouter.clicked.connect(self._nouvelle_ligne)
        supprimer.clicked.connect(
            lambda: self.table.removeRow(self.table.currentRow()) if self.table.currentRow() >= 0 else None)
        enregistrer.clicked.connect(self.valider)

        boutons = QHBoxLayout()
        boutons.setSpacing(10)
        boutons.addWidget(ajouter)
        boutons.addWidget(supprimer)
        boutons.addWidget(self.message, 1, Qt.AlignmentFlag.AlignRight)
        boutons.addWidget(enregistrer)

        page = QVBoxLayout(self)
        page.setContentsMargins(MARGE, 26, MARGE, 24)
        page.setSpacing(14)
        page.addWidget(self.entete)
        page.addWidget(note)
        page.addWidget(self.actif)
        page.addSpacing(6)
        page.addWidget(self.table, 1)
        page.addWidget(filet())
        page.addLayout(boutons)

    def _nouvelle_ligne(self):
        self.ajouter()
        ligne = self.table.rowCount() - 1
        self.table.setCurrentCell(ligne, 0)
        self.table.editItem(self.table.item(ligne, 0))

    def ajouter(self, source='', cible=''):
        ligne = self.table.rowCount()
        self.table.insertRow(ligne)
        entendu, ecrit = QTableWidgetItem(source), QTableWidgetItem(cible)
        barre = sans(13)
        barre.setStrikeOut(True)            # comme une correction sur épreuve
        entendu.setFont(barre)
        entendu.setForeground(QColor(PIERRE))
        ecrit.setFont(sans(13, True))
        self.table.setItem(ligne, 0, entendu)
        self.table.setItem(ligne, 1, ecrit)

    def valider(self):
        corrections, deja = {}, set()
        for i in range(self.table.rowCount()):
            source = self.table.item(i, 0).text().strip()
            cible = self.table.item(i, 1).text()
            if not source and not cible:
                continue
            if not source:
                definir_message(self.message, 'Chaque correction doit avoir une expression source.', True)
                return
            if source.casefold() in deja:
                definir_message(self.message, f'Correction en double : {source}', True)
                return
            deja.add(source.casefold())
            corrections[source] = cible
        self.enregistres.emit(corrections, self.actif.isChecked())
        definir_message(self.message, 'Corrections enregistrées.')
