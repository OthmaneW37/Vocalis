"""Téléchargements en arrière-plan et disponibilité des modèles."""
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel, QProgressBar,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import modeles


class OngletModeles(QWidget):
    modele_installe = Signal(str)
    modele_supprime = Signal(str)
    _avance = Signal(object)
    _termine = Signal(str, str, bool)

    def __init__(self):
        super().__init__()
        self.occupe = False
        self._annulation = None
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
        self.b_annuler = QPushButton('Annuler')
        self.b_annuler.clicked.connect(self.annuler)
        self.b_supprimer = QPushButton('Supprimer le modèle local')
        self.b_supprimer.clicked.connect(self.supprimer)
        self.choix.currentIndexChanged.connect(self._maj_bouton)
        self.progression = QProgressBar()
        self.progression.setValue(0)
        self.message = QLabel('Les modèles sont téléchargés une fois, puis utilisés hors ligne.')
        self.message.setWordWrap(True)
        self._avance.connect(self._sur_avance)
        self._termine.connect(self._sur_termine)
        boutons = QHBoxLayout()
        for bouton in (self.b_telecharger, self.b_annuler, self.b_supprimer):
            boutons.addWidget(bouton)
        disposition = QVBoxLayout(self)
        for widget in (self.message, self.table, self.choix):
            disposition.addWidget(widget)
        disposition.addLayout(boutons)
        disposition.addWidget(self.progression)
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
        cle = self.choix.currentData()
        self.b_telecharger.setEnabled(not self.occupe and modeles.chemin_disponible(cle) is None)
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
            self.progression.setFormat('Fichier courant : %p%')

    def _sur_termine(self, cle, erreur, annule):
        self.occupe = False
        self._annulation = None
        self.choix.setEnabled(True)
        self.progression.setRange(0, 100)
        self.progression.setValue(0 if (erreur or annule) else 100)
        if annule:
            self.message.setText('Téléchargement annulé.')
        elif erreur:
            self.message.setText(f'Téléchargement impossible : {erreur}')
        else:
            self.message.setText('Modèle installé et disponible hors ligne.')
        self.rafraichir()
        if not erreur and not annule:
            self.modele_installe.emit(cle)
