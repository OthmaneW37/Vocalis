"""Fenêtre principale : historique, transcription de fichiers, réglages."""

import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QPushButton,
                               QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from stt.resultat import vers_srt

from ..config import FAISCEAU_MAX, FAISCEAU_MIN, MODELES_PRO, Reglages
from ..direct import FENETRE_MAX_S, FENETRE_MIN_S, INTERVALLE_MAX_S, INTERVALLE_MIN_S
from ..historique import exporter_csv, exporter_texte
from ..micro import lister_micros
from ..moteurs import chemin_checkpoint
from ..raccourci import analyser
from ..relecture import AIDE_RELECTURE, MODELE_RELECTURE_DEFAUT
from .style import FEUILLE, icone
from .editeur import EditeurTranscription
from .corrections import OngletCorrections
from .modeles import OngletModeles
from .direct import OngletDirect
from ..texte import AIDE_COMMANDES, appliquer_corrections

LANGUES = [("Français", "fr"), ("Anglais", "en"), ("Arabe", "ar"),
           ("Espagnol", "es"), ("Détection automatique", None)]
MODES = [("Maintenir pour parler", "maintenir"),
         ("Appuyer pour démarrer, appuyer pour arrêter", "basculer")]
MOTEURS = [("Whisper (moteur Pro)", "pro"), ("Modèle maison (entraîné de zéro)", "maison")]


def _liste(choix, valeur) -> QComboBox:
    combo = QComboBox()
    for libelle, donnee in choix:
        combo.addItem(libelle, donnee)
    index = combo.findData(valeur)
    combo.setCurrentIndex(index if index >= 0 else 0)
    return combo


class OngletReglages(QWidget):
    enregistres = Signal(object)        # Reglages

    def __init__(self, reglages: Reglages):
        super().__init__()
        self._base = reglages
        self.raccourci = QLineEdit(reglages.raccourci)
        self.raccourci.setPlaceholderText("ex. ctrl+space, f9, ctrl+shift+d")
        self.mode = _liste(MODES, reglages.mode)
        self.moteur = _liste(MOTEURS, reglages.moteur)
        self.modele_pro = _liste([(m, m) for m in MODELES_PRO], reglages.modele_pro)
        self.faisceau_maison = QSpinBox()
        self.faisceau_maison.setRange(FAISCEAU_MIN, FAISCEAU_MAX)
        self.faisceau_maison.setValue(reglages.faisceau_maison)
        self.faisceau_maison.setToolTip(
            "1 = décodage glouton (rapide) ; 3 à 5 = faisceau CTC (plus lent, parfois plus précis).")
        self.langue = _liste(LANGUES, reglages.langue)
        self.micro = _liste([("Micro par défaut de Windows", None)] + [
            (nom, i) for i, nom in lister_micros()], reglages.micro)
        self.coller = QCheckBox("Coller le texte dans la fenêtre active")
        self.coller.setChecked(reglages.coller)
        self.demarrage = QCheckBox("Lancer Vocalis au démarrage de Windows")
        self.demarrage.setChecked(reglages.demarrage_auto)
        self.commandes = QCheckBox("Interpréter les commandes vocales en français")
        self.commandes.setChecked(reglages.commandes_vocales)
        self.relecture_ia = QCheckBox("Relecture après dictée par LLM local (Ollama)")
        self.relecture_ia.setChecked(reglages.relecture_ia)
        self.relecture_ia.setToolTip(AIDE_RELECTURE)
        self.modele_relecture = QLineEdit(reglages.modele_relecture)
        self.modele_relecture.setPlaceholderText(f"ex. {MODELE_RELECTURE_DEFAUT}, llama3.2:1b")
        self.modele_relecture.setToolTip(AIDE_RELECTURE)
        self.relecture_ia.toggled.connect(self._maj_relecture)
        self.apercu_direct = QCheckBox('Aperçu pendant la dictée (consomme davantage de CPU)')
        self.apercu_direct.setChecked(reglages.apercu_direct)
        self.apercu_intervalle = QDoubleSpinBox()
        self.apercu_intervalle.setRange(INTERVALLE_MIN_S, INTERVALLE_MAX_S)
        self.apercu_intervalle.setSingleStep(0.5)
        self.apercu_intervalle.setDecimals(1)
        self.apercu_intervalle.setSuffix(" s")
        self.apercu_intervalle.setValue(reglages.apercu_intervalle_s)
        self.apercu_fenetre = QDoubleSpinBox()
        self.apercu_fenetre.setRange(FENETRE_MIN_S, FENETRE_MAX_S)
        self.apercu_fenetre.setSingleStep(1.0)
        self.apercu_fenetre.setDecimals(0)
        self.apercu_fenetre.setSuffix(" s")
        self.apercu_fenetre.setValue(reglages.apercu_fenetre_s)
        self.apercu_direct.toggled.connect(self._maj_apercu)
        self.commandes.setToolTip(AIDE_COMMANDES)
        self.message = QLabel("")
        self.note_maison = QLabel("")
        self.note_maison.setObjectName("doux")
        self.note_maison.setWordWrap(True)
        self.moteur.currentIndexChanged.connect(self._maj_note)

        formulaire = self._formulaire = QFormLayout()
        formulaire.setVerticalSpacing(12)
        formulaire.addRow("Raccourci", self.raccourci)
        formulaire.addRow("Déclenchement", self.mode)
        formulaire.addRow("Moteur", self.moteur)
        formulaire.addRow("", self.note_maison)
        formulaire.addRow("Modèle Whisper", self.modele_pro)
        formulaire.addRow("Faisceau maison (CTC)", self.faisceau_maison)
        formulaire.addRow("Langue", self.langue)
        formulaire.addRow("Micro", self.micro)
        formulaire.addRow("", self.coller)
        formulaire.addRow("", self.commandes)
        formulaire.addRow("", self.relecture_ia)
        formulaire.addRow("Modèle Ollama", self.modele_relecture)
        formulaire.addRow("", self.apercu_direct)
        formulaire.addRow("Intervalle d'aperçu", self.apercu_intervalle)
        formulaire.addRow("Fenêtre d'aperçu", self.apercu_fenetre)
        formulaire.addRow("", self.demarrage)

        bouton = QPushButton("Enregistrer")
        bouton.setObjectName("principal")
        bouton.clicked.connect(self.valider)
        bas = QHBoxLayout()
        bas.addWidget(self.message, 1)
        bas.addWidget(bouton)

        page = QVBoxLayout(self)
        page.setContentsMargins(20, 20, 20, 20)
        page.addLayout(formulaire)
        page.addStretch(1)
        page.addLayout(bas)
        self._maj_note()
        self._maj_apercu()
        self._maj_relecture()

    def _maj_relecture(self) -> None:
        self.modele_relecture.setEnabled(self.relecture_ia.isChecked())

    def _maj_apercu(self) -> None:
        actif = self.apercu_direct.isChecked()
        self.apercu_intervalle.setEnabled(actif)
        self.apercu_fenetre.setEnabled(actif)

    def _maj_note(self) -> None:
        est_maison = self.moteur.currentData() == "maison"
        self.faisceau_maison.setEnabled(est_maison)
        if est_maison and not chemin_checkpoint().is_file():
            self.note_maison.setText(
                "Le modèle maison est absent : télécharge-le dans l'onglet Modèles. "
                "Whisper sera utilisé tant que le fichier n'est pas installé.")
        else:
            self.note_maison.setText("")
        self._formulaire.setRowVisible(self.note_maison, bool(self.note_maison.text()))

    def lire(self) -> Reglages:
        """Rend les réglages saisis ; lève `ValueError` si le raccourci est invalide."""
        raccourci = self.raccourci.text().strip().lower()
        analyser(raccourci)
        return replace(self._base, raccourci=raccourci,
                       mode=self.mode.currentData(), moteur=self.moteur.currentData(),
                       modele_pro=self.modele_pro.currentData(),
                       langue=self.langue.currentData(), micro=self.micro.currentData(),
                       coller=self.coller.isChecked(),
                       commandes_vocales=self.commandes.isChecked(),
                       apercu_direct=self.apercu_direct.isChecked(),
                       apercu_intervalle_s=round(self.apercu_intervalle.value(), 1),
                       apercu_fenetre_s=float(round(self.apercu_fenetre.value())),
                       faisceau_maison=self.faisceau_maison.value(),
                       relecture_ia=self.relecture_ia.isChecked(),
                       modele_relecture=(self.modele_relecture.text().strip()
                                         or MODELE_RELECTURE_DEFAUT),
                       demarrage_auto=self.demarrage.isChecked())

    def valider(self) -> None:
        try:
            reglages = self.lire()
        except ValueError as e:
            self.message.setObjectName("erreur")
            self.message.setText(str(e))
        else:
            self._base = reglages
            self.message.setObjectName("doux")
            self.message.setText("Réglages enregistrés.")
            self.enregistres.emit(reglages)
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)


class OngletHistorique(QWidget):
    def __init__(self, historique):
        super().__init__()
        self.historique = historique
        self._entrees = []
        self.recherche = QLineEdit()
        self.recherche.setPlaceholderText("Rechercher dans l'historique…")
        self.recherche.setClearButtonEnabled(True)
        self.recherche.textChanged.connect(self.rafraichir)
        self.liste = QListWidget()
        self.liste.setWordWrap(True)
        self.liste.itemDoubleClicked.connect(lambda _: self.copier())
        self.vide = QLabel("Aucune dictée pour l'instant.\nTes transcriptions apparaîtront ici.")
        self.vide.setObjectName("doux")
        self.vide.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.b_copier = QPushButton("Copier")
        self.b_supprimer = QPushButton("Supprimer")
        self.b_exporter = QPushButton("Exporter…")
        self.b_vider = QPushButton("Tout effacer")
        self.b_copier.clicked.connect(self.copier)
        self.b_supprimer.clicked.connect(self.supprimer)
        self.b_exporter.clicked.connect(self.exporter)
        self.b_vider.clicked.connect(self.vider)
        boutons = QHBoxLayout()
        boutons.addWidget(self.b_copier)
        boutons.addWidget(self.b_supprimer)
        boutons.addWidget(self.b_exporter)
        boutons.addStretch(1)
        boutons.addWidget(self.b_vider)

        page = QVBoxLayout(self)
        page.setContentsMargins(20, 20, 20, 20)
        page.addWidget(self.recherche)
        page.addWidget(self.liste, 1)
        page.addWidget(self.vide, 1)
        page.addLayout(boutons)
        self.rafraichir()

    def rafraichir(self) -> None:
        self.liste.clear()
        filtre = self.recherche.text().strip()
        entrees = self.historique.lister(recherche=filtre)
        self._entrees = entrees
        for e in entrees:
            try:
                date = datetime.fromisoformat(e.date).strftime("%d/%m %H:%M")
            except ValueError:
                date = e.date
            item = QListWidgetItem(f"{e.texte}\n{date} · {e.moteur} · {e.duree_audio:.1f} s")
            item.setData(Qt.ItemDataRole.UserRole, (e.id, e.texte))
            self.liste.addItem(item)
        self.vide.setText(
            "Aucune dictée ne correspond à ta recherche." if filtre and not entrees
            else "Aucune dictée pour l'instant.\nTes transcriptions apparaîtront ici.")
        self.liste.setVisible(bool(entrees))
        self.vide.setVisible(not entrees)
        for bouton in (self.b_copier, self.b_supprimer, self.b_exporter):
            bouton.setEnabled(bool(entrees))
        self.b_vider.setEnabled(bool(entrees or (filtre and self.historique.lister(limite=1))))
        if entrees:
            self.liste.setCurrentRow(0)

    def _selection(self):
        item = self.liste.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def copier(self) -> None:
        if (choix := self._selection()):
            QGuiApplication.clipboard().setText(choix[1])

    def supprimer(self) -> None:
        if (choix := self._selection()):
            self.historique.supprimer(choix[0])
            self.rafraichir()

    def exporter_vers(self, chemin: Path) -> bool:
        if not self._entrees:
            return False
        chemin = Path(chemin)
        if chemin.suffix.lower() == ".csv":
            chemin.write_text(exporter_csv(self._entrees), encoding="utf-8-sig")
        else:
            chemin.write_text(exporter_texte(self._entrees), encoding="utf-8")
        return True

    def exporter(self) -> None:
        if not self._entrees:
            return
        chemin, _ = QFileDialog.getSaveFileName(
            self, "Exporter l'historique", "historique_vocalis.txt",
            "Texte (*.txt);;CSV (*.csv)")
        if chemin:
            self.exporter_vers(Path(chemin))

    def vider(self) -> None:
        self.historique.vider()
        self.rafraichir()


class OngletFichier(QWidget):
    _termine = Signal(object, object)       # (Resultat | None, message d'erreur | None)

    def __init__(self, obtenir_moteur: Callable, obtenir_langue: Callable, obtenir_reglages=None):
        super().__init__()
        self._obtenir_moteur = obtenir_moteur
        self._obtenir_langue = obtenir_langue
        self._obtenir_reglages = obtenir_reglages
        self.resultat = None
        self.chemin: Path | None = None
        self.b_choisir = QPushButton("Choisir un fichier audio…")
        self.b_choisir.setObjectName("principal")
        self.b_srt = QPushButton("Exporter en .srt")
        self.b_copier = QPushButton("Copier le texte")
        self.b_corrections = QPushButton('Appliquer mes corrections')
        self.b_corrections.clicked.connect(self.corriger)
        self.etat = QLabel("Formats lus : wav, mp3, flac, ogg.")
        self.etat.setObjectName("doux")
        self.editeur = EditeurTranscription()
        self.texte = self.editeur.apercu
        self.editeur.modifie.connect(self._maj_boutons)
        self.b_choisir.clicked.connect(self.choisir)
        self.b_srt.clicked.connect(self.exporter)
        self.b_copier.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.editeur.texte()))
        self._termine.connect(self._sur_termine)
        self._maj_boutons()

        haut = QHBoxLayout()
        haut.addWidget(self.b_choisir)
        haut.addWidget(self.etat, 1)
        bas = QHBoxLayout()
        bas.addWidget(self.b_copier)
        bas.addWidget(self.b_corrections)
        bas.addWidget(self.b_srt)
        bas.addStretch(1)
        page = QVBoxLayout(self)
        page.setContentsMargins(20, 20, 20, 20)
        page.addLayout(haut)
        page.addWidget(self.editeur, 1)
        page.addLayout(bas)

    def _maj_boutons(self) -> None:
        pret = self.resultat is not None and bool(self.editeur.texte())
        self.b_srt.setEnabled(pret)
        self.b_copier.setEnabled(pret)
        self.b_corrections.setEnabled(pret and self._obtenir_reglages is not None)

    def corriger(self):
        if self.editeur.document and self._obtenir_reglages:
            reglages = self._obtenir_reglages()
            if not reglages.corrections_actives:
                self.etat.setText('Les corrections personnalisées sont désactivées.')
                return
            self.editeur.document.transformer(lambda t: appliquer_corrections(t, reglages.corrections))
            self.editeur._remplir()

    def choisir(self) -> None:
        chemin, _ = QFileDialog.getOpenFileName(
            self, "Choisir un fichier audio", "",
            "Audio (*.wav *.mp3 *.flac *.ogg);;Tous les fichiers (*)")
        if chemin:
            self.transcrire(Path(chemin))

    def transcrire(self, chemin: Path) -> None:
        moteur = self._obtenir_moteur()
        if moteur is None:
            self.etat.setText("Le moteur est encore en chargement, réessaie dans un instant.")
            return
        self.chemin, self.resultat = chemin, None
        self.editeur.effacer()
        self.editeur.setEnabled(False)
        self.b_choisir.setEnabled(False)
        self._maj_boutons()
        self.etat.setText(f"Transcription de {chemin.name} avec {moteur.nom}…")
        threading.Thread(target=self._travail,
                         args=(moteur, chemin, self._obtenir_langue()), daemon=True).start()

    def _travail(self, moteur, chemin, langue) -> None:
        try:
            from stt.audio import charger_audio     # librosa : importé à la demande
            self._termine.emit(moteur.transcrire(charger_audio(str(chemin)), langue), None)
        except Exception as e:
            self._termine.emit(None, f"Lecture ou transcription impossible : {e}")

    def _sur_termine(self, resultat, erreur) -> None:
        self.b_choisir.setEnabled(True)
        self.editeur.setEnabled(True)
        if erreur:
            self.etat.setText(erreur)
        else:
            self.resultat = resultat
            self.editeur.charger(resultat)
            self.etat.setText(
                f"{self.chemin.name} · {resultat.duree_audio:.1f} s d'audio · "
                f"transcrit en {resultat.temps_calcul:.1f} s"
                if resultat.texte else f"{self.chemin.name} : aucune parole reconnue.")
        self._maj_boutons()

    def exporter(self) -> None:
        if not self.editeur.document or not self.editeur.texte():
            return
        defaut = str(self.chemin.with_suffix(".srt")) if self.chemin else "transcription.srt"
        chemin, _ = QFileDialog.getSaveFileName(self, "Exporter les sous-titres", defaut,
                                                "Sous-titres (*.srt)")
        if chemin:
            Path(chemin).write_text(
                self.editeur.document.srt(), encoding="utf-8")
            self.etat.setText(f"Sous-titres enregistrés : {Path(chemin).name}")


class FenetrePrincipale(QWidget):
    modele_installe = Signal(str)
    modele_supprime = Signal(str)
    def __init__(self, reglages: Reglages, historique, obtenir_moteur: Callable):
        super().__init__()
        self.setWindowTitle("Vocalis")
        self.setWindowIcon(icone())
        self.setStyleSheet(FEUILLE)
        self.resize(800, 650)
        self._reglages = reglages

        titre = QLabel("Vocalis")
        titre.setObjectName("titre")
        self.statut = QLabel("")
        self.statut.setObjectName("doux")
        self.statut.setWordWrap(True)

        self.historique = OngletHistorique(historique)
        self.reglages = OngletReglages(reglages)
        self.fichier = OngletFichier(obtenir_moteur, lambda: self._reglages.langue, lambda: self._reglages)
        self.corrections = OngletCorrections(reglages)
        self.corrections.enregistres.connect(self._sur_corrections)
        self.modeles = OngletModeles()
        self.direct = OngletDirect(reglages.apercu_direct, reglages.apercu_intervalle_s,
                                   reglages.apercu_fenetre_s)
        self.modeles.modele_installe.connect(self.modele_installe.emit)
        self.modeles.modele_installe.connect(lambda _: self.reglages._maj_note())
        self.modeles.modele_supprime.connect(self.modele_supprime.emit)
        self.modeles.modele_supprime.connect(lambda _: self.reglages._maj_note())
        self.reglages.enregistres.connect(self._garder)
        self.onglets = QTabWidget()
        self.onglets.addTab(self.historique, "Historique")
        self.onglets.addTab(self.fichier, "Fichier audio")
        self.onglets.addTab(self.reglages, "Réglages")
        self.onglets.addTab(self.corrections, 'Corrections')
        self.onglets.addTab(self.modeles, 'Modèles')
        self.onglets.addTab(self.direct, 'Dictée en direct')

        entete = QVBoxLayout()
        entete.setContentsMargins(20, 18, 20, 6)
        entete.addWidget(titre)
        entete.addWidget(self.statut)
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.addLayout(entete)
        page.addWidget(self.onglets, 1)

    def _garder(self, reglages: Reglages) -> None:
        self._reglages = reglages
        self.reglages._base = reglages
        self.direct.regler(reglages.apercu_direct, reglages.apercu_intervalle_s,
                           reglages.apercu_fenetre_s)

    def _sur_corrections(self, corrections, actif):
        self.reglages.enregistres.emit(replace(self._reglages, corrections=corrections,
                                              corrections_actives=actif))

    def afficher_statut(self, texte: str) -> None:
        self.statut.setText(texte)

    def montrer(self, onglet: int | None = None) -> None:
        if onglet is not None:
            self.onglets.setCurrentIndex(onglet)
        self.historique.rafraichir()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, evenement):
        evenement.ignore()      # fermer la fenêtre ne quitte pas l'app (zone de notification)
        self.hide()
