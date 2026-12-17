"""Correction des transcriptions par segment, sans modifier les horaires."""

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit,
                               QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..edition import DocumentTranscription
from .style import PIERRE, mono, sans


class EditeurTranscription(QWidget):
    modifie = Signal()
    segment_choisi = Signal(int)        # -1 si aucun

    def __init__(self):
        super().__init__()
        self.document = None
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Début', 'Fin', 'Texte (double-clic pour corriger)'])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setVerticalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        entete = self.table.horizontalHeader()
        entete.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        entete.setHighlightSections(False)
        entete.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        entete.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        entete.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 74)
        self.table.setColumnWidth(1, 74)
        self.table.verticalHeader().setMinimumSectionSize(40)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        entete.sectionResized.connect(
            lambda *_: QTimer.singleShot(0, self.table.resizeRowsToContents))
        self.table.itemChanged.connect(self._sur_modification)
        self.table.currentCellChanged.connect(lambda ligne, *_: self.segment_choisi.emit(ligne))

        self.apercu = QPlainTextEdit()
        self.apercu.setObjectName('assemble')
        self.apercu.setReadOnly(True)
        self.apercu.document().setDocumentMargin(0)
        self.apercu.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.apercu.setPlaceholderText('Le texte corrigé apparaîtra ici.')

        self.b_retablir = QPushButton('Rétablir l’original')
        self.b_retablir.setObjectName('discret')
        self.b_retablir.setToolTip('Annule toutes les corrections de cette transcription.')
        self.b_retablir.clicked.connect(self.retablir)

        titre = QLabel('Texte complet')
        titre.setObjectName('groupe')
        haut = QHBoxLayout()
        haut.setContentsMargins(0, 0, 0, 0)
        haut.addWidget(titre)
        haut.addStretch(1)
        haut.addWidget(self.b_retablir)

        droite = QVBoxLayout()
        droite.setSpacing(6)
        droite.addLayout(haut)
        droite.addWidget(self.apercu, 1)

        disposition = QHBoxLayout(self)
        disposition.setContentsMargins(0, 0, 0, 0)
        disposition.setSpacing(32)
        disposition.addWidget(self.table, 3)
        disposition.addLayout(droite, 2)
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
                        item.setFont(mono(10))
                        item.setForeground(QColor(PIERRE))
                    else:
                        item.setFont(sans(11))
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
