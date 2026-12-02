"""Téléchargements en arrière-plan et disponibilité des modèles."""
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QHeaderView, QLabel, QProgressBar, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import modeles


class OngletModeles(QWidget):
    modele_installe = Signal(str)
    _avance = Signal(object)
    _termine = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.occupe = False
        self.choix = QComboBox()
        for cle, (nom, _) in modeles.CATALOGUE.items():
            self.choix.addItem(nom, cle)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Modèle', 'État', 'Taille locale'])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.b_telecharger = QPushButton('Télécharger le modèle sélectionné')
        self.b_telecharger.clicked.connect(self.demarrer)
        self.choix.currentIndexChanged.connect(self._maj_bouton)
        self.progression = QProgressBar()
        self.progression.setValue(0)
        self.message = QLabel('Les modèles sont téléchargés une fois, puis utilisés hors ligne.')
        self.message.setWordWrap(True)
        self._avance.connect(self._sur_avance)
        self._termine.connect(self._sur_termine)
        disposition = QVBoxLayout(self)
        for widget in (self.message, self.table, self.choix, self.b_telecharger, self.progression):
            disposition.addWidget(widget)
        self.rafraichir()

    def rafraichir(self):
        self.table.setRowCount(len(modeles.CATALOGUE))
        for ligne, (cle, (nom, _)) in enumerate(modeles.CATALOGUE.items()):
            chemin = modeles.chemin_disponible(cle)
            taille = f'{modeles.taille_locale(chemin) / 1024**2:.1f} Mo' if chemin else '—'
            for colonne, texte in enumerate((nom, 'Disponible' if chemin else 'Absent', taille)):
                item = QTableWidgetItem(texte)
                from PySide6.QtCore import Qt
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(ligne, colonne, item)
        self._maj_bouton()

    def _maj_bouton(self):
        self.b_telecharger.setEnabled(not self.occupe and modeles.chemin_disponible(self.choix.currentData()) is None)

    def demarrer(self):
        if self.occupe:
            return
        self.occupe = True
        cle = self.choix.currentData()
        self.choix.setEnabled(False)
        self.b_telecharger.setEnabled(False)
        self.progression.setRange(0, 0)
        self.message.setText(f'Téléchargement de {modeles.CATALOGUE[cle][0]}…')
        threading.Thread(target=self._travail, args=(cle,), daemon=True).start()

    def _travail(self, cle):
        try:
            modeles.telecharger(cle, lambda n, total, unite: self._avance.emit((n, total, unite)))
            self._termine.emit(cle, '')
        except Exception as e:
            self._termine.emit(cle, str(e) or type(e).__name__)

    def _sur_avance(self, valeurs):
        n, total, unite = valeurs
        if total:
            self.progression.setRange(0, 100)
            self.progression.setValue(max(0, min(100, int(100 * n / total))))
            self.progression.setFormat('Fichier courant : %p%')

    def _sur_termine(self, cle, erreur):
        self.occupe = False
        self.choix.setEnabled(True)
        self.progression.setRange(0, 100)
        self.progression.setValue(0 if erreur else 100)
        self.message.setText(f'Téléchargement impossible : {erreur}' if erreur else 'Modèle installé et disponible hors ligne.')
        self.rafraichir()
        if not erreur:
            self.modele_installe.emit(cle)
