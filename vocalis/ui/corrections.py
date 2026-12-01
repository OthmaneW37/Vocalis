"""Dictionnaire personnel de remplacements locaux."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QHeaderView, QHBoxLayout, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)


class OngletCorrections(QWidget):
    enregistres = Signal(object, bool)

    def __init__(self, reglages):
        super().__init__()
        self.actif = QCheckBox('Appliquer mes corrections pendant la dictée')
        self.actif.setChecked(reglages.corrections_actives)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(['Mot / expression reconnu(e)', 'Remplacer par'])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for source, cible in reglages.corrections.items():
            self.ajouter(source, cible)
        self.message = QLabel('')
        ajouter = QPushButton('Ajouter une correction')
        supprimer = QPushButton('Supprimer la ligne')
        enregistrer = QPushButton('Enregistrer les corrections')
        ajouter.clicked.connect(lambda: self.ajouter())
        supprimer.clicked.connect(lambda: self.table.removeRow(self.table.currentRow()) if self.table.currentRow() >= 0 else None)
        enregistrer.clicked.connect(self.valider)
        boutons = QHBoxLayout()
        for bouton in (ajouter, supprimer, enregistrer):
            boutons.addWidget(bouton)
        disposition = QVBoxLayout(self)
        note = QLabel('Exemple : vocalisse → Vocalis. Les mots entiers sont remplacés, sans tenir compte des majuscules.')
        note.setWordWrap(True)
        disposition.addWidget(note)
        disposition.addWidget(self.actif)
        disposition.addWidget(self.table, 1)
        disposition.addLayout(boutons)
        disposition.addWidget(self.message)

    def ajouter(self, source='', cible=''):
        ligne = self.table.rowCount()
        self.table.insertRow(ligne)
        self.table.setItem(ligne, 0, QTableWidgetItem(source))
        self.table.setItem(ligne, 1, QTableWidgetItem(cible))

    def valider(self):
        corrections, deja = {}, set()
        for i in range(self.table.rowCount()):
            source = self.table.item(i, 0).text().strip()
            cible = self.table.item(i, 1).text()
            if not source and not cible:
                continue
            if not source:
                self.message.setText('Chaque correction doit avoir une expression source.')
                return
            if source.casefold() in deja:
                self.message.setText(f'Correction en double : {source}')
                return
            deja.add(source.casefold())
            corrections[source] = cible
        self.enregistres.emit(corrections, self.actif.isChecked())
        self.message.setText('Corrections enregistrées localement.')
