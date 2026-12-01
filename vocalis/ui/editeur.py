"""Correction des transcriptions par segment, sans modifier les horaires."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHeaderView, QLabel, QPlainTextEdit, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..edition import DocumentTranscription


class EditeurTranscription(QWidget):
    modifie = Signal()

    def __init__(self):
        super().__init__()
        self.document = None
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Début (s)', 'Fin (s)', 'Texte à corriger'])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._sur_modification)
        self.apercu = QPlainTextEdit()
        self.apercu.setReadOnly(True)
        self.apercu.setMaximumHeight(90)
        self.apercu.setPlaceholderText('Le texte corrigé apparaîtra ici.')
        self.b_retablir = QPushButton('Rétablir la transcription originale')
        self.b_retablir.clicked.connect(self.retablir)
        disposition = QVBoxLayout(self)
        disposition.setContentsMargins(0, 0, 0, 0)
        disposition.addWidget(QLabel('Double-clique sur le texte d’un segment pour le corriger.'))
        disposition.addWidget(self.table, 1)
        disposition.addWidget(self.apercu)
        disposition.addWidget(self.b_retablir)
        self.effacer()

    def effacer(self):
        self.document = None
        self.table.setRowCount(0)
        self.apercu.clear()
        self.b_retablir.setEnabled(False)

    def charger(self, resultat):
        self.document = DocumentTranscription(resultat)
        self._remplir()

    def _remplir(self):
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self.document.segments))
            for i, segment in enumerate(self.document.segments):
                for j, valeur in enumerate((f'{segment.debut:.2f}', f'{segment.fin:.2f}', segment.texte)):
                    item = QTableWidgetItem(valeur)
                    if j < 2:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(i, j, item)
        finally:
            self.table.blockSignals(False)
        self.apercu.setPlainText(self.document.texte)
        self.b_retablir.setEnabled(True)
        self.modifie.emit()

    def _sur_modification(self, item):
        if self.document is not None and item.column() == 2:
            self.document.modifier(item.row(), item.text())
            self.apercu.setPlainText(self.document.texte)
            self.modifie.emit()

    def retablir(self):
        if self.document is not None:
            self.document.reinitialiser()
            self._remplir()

    def texte(self):
        return self.document.texte if self.document else ''
