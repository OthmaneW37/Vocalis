"""Fenêtre principale : façade, historique, transcription de fichiers, réglages."""

import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QScrollArea, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from stt.audio_base import SR

from ..config import FAISCEAU_MAX, FAISCEAU_MIN, MODELES_PRO, Reglages
from ..controleur import ECOUTE, REPOS
from ..direct import FENETRE_MAX_S, FENETRE_MIN_S, INTERVALLE_MAX_S, INTERVALLE_MIN_S
from ..historique import exporter_csv, exporter_texte
from ..micro import lister_micros
from ..moteurs import chemin_checkpoint
from ..raccourci import analyser
from ..relecture import AIDE_RELECTURE, MODELE_RELECTURE_DEFAUT
from ..spectre import spectrogramme
from ..texte import AIDE_COMMANDES, appliquer_corrections
from .composants import (MARGE, ROLE_META, CapteurSpectre, DelegueHistorique, Ecran,
                         EnTete, Interrupteur, SansMolette, Segments, definir_message,
                         filet)
from .corrections import OngletCorrections
from .direct import OngletDirect
from .editeur import EditeurTranscription
from .facade import Facade
from .modeles import OngletModeles
from .style import ENCRE, FEUILLE, PAPIER_DENSE, icone, teinter_barre_titre

# Index des pages : ils servent aussi au menu de la zone de notification.
HISTORIQUE, FICHIER, REGLAGES, CORRECTIONS, MODELES, DICTEE = range(6)
# Ordre sur la règle : d'abord ce qu'on fait, ensuite ce qu'on règle.
PAGES = [("Dictée", DICTEE), ("Fichier audio", FICHIER), ("Historique", HISTORIQUE),
         ("Corrections", CORRECTIONS), ("Modèles", MODELES), ("Réglages", REGLAGES)]

LANGUES = [("Français", "fr"), ("Anglais", "en"), ("Arabe", "ar"),
           ("Espagnol", "es"), ("Détection automatique", None)]
MODES = [("Maintenir pour parler", "maintenir"),
         ("Appuyer, puis réappuyer", "basculer")]
MOTEURS = [("Whisper", "pro"), ("Modèle maison", "maison")]


def _remplir(selecteur, choix, valeur):
    for libelle, donnee in choix:
        selecteur.addItem(libelle, donnee)
    selecteur.setCurrentIndex(max(0, selecteur.findData(valeur)))
    return selecteur


def _rangee(libelle: str, champ: QWidget, aide: str = "") -> QWidget:
    """Une ligne de réglage : le nom à gauche, le contrôle à droite."""
    rangee = QWidget()
    ligne = QHBoxLayout(rangee)
    ligne.setContentsMargins(0, 0, 0, 0)
    ligne.setSpacing(16)
    nom = QLabel(libelle)
    nom.setFixedWidth(128)
    nom.setBuddy(champ)
    ligne.addWidget(nom)
    ligne.addWidget(champ, 1)
    if aide:
        rangee.setToolTip(aide)
    return rangee


def _groupe(titre: str, *rangees: QWidget) -> QWidget:
    """Un groupe de réglages : titre dans la marge, rangées en regard."""
    groupe = QWidget()
    nom = QLabel(titre)
    nom.setObjectName("groupe")
    nom.setFixedWidth(120)
    colonne = QVBoxLayout()
    colonne.setSpacing(14)
    for rangee in rangees:
        colonne.addWidget(rangee)
    ligne = QHBoxLayout()
    ligne.setContentsMargins(0, 20, 0, 24)
    ligne.setSpacing(20)
    ligne.addWidget(nom, 0, Qt.AlignmentFlag.AlignTop)
    ligne.addLayout(colonne, 1)
    page = QVBoxLayout(groupe)
    page.setContentsMargins(0, 0, 0, 0)
    page.setSpacing(0)
    page.addWidget(filet(fort=True))
    page.addLayout(ligne)
    return groupe


class OngletReglages(QWidget):
    enregistres = Signal(object)        # Reglages

    def __init__(self, reglages: Reglages):
        super().__init__()
        self._base = reglages
        self.raccourci = QLineEdit(reglages.raccourci)
        self.raccourci.setObjectName("mono")
        self.raccourci.setPlaceholderText("ex. ctrl+space, f9, ctrl+shift+d")
        self.mode = _remplir(Segments(), MODES, reglages.mode)
        self.moteur = _remplir(Segments(), MOTEURS, reglages.moteur)
        self.modele_pro = _remplir(Segments(), [(m, m) for m in MODELES_PRO], reglages.modele_pro)
        self.faisceau_maison = QSpinBox()
        self.faisceau_maison.setRange(FAISCEAU_MIN, FAISCEAU_MAX)
        self.faisceau_maison.setValue(reglages.faisceau_maison)
        self.faisceau_maison.setToolTip(
            "1 = décodage glouton (rapide) ; 3 à 5 = faisceau CTC (plus lent, parfois plus précis).")
        self.langue = _remplir(QComboBox(), LANGUES, reglages.langue)
        self.micro = _remplir(QComboBox(), [("Micro par défaut de Windows", None)] + [
            (nom, i) for i, nom in lister_micros()], reglages.micro)
        self.coller = Interrupteur("Coller le texte dans la fenêtre active")
        self.coller.setChecked(reglages.coller)
        self.demarrage = Interrupteur("Lancer Vocalis au démarrage de Windows")
        self.demarrage.setChecked(reglages.demarrage_auto)
        self.commandes = Interrupteur("Interpréter les commandes vocales en français")
        self.commandes.setChecked(reglages.commandes_vocales)
        self.relecture_ia = Interrupteur("Relire chaque dictée avec un modèle local (Ollama)")
        self.relecture_ia.setChecked(reglages.relecture_ia)
        self.relecture_ia.setToolTip(AIDE_RELECTURE)
        self.modele_relecture = QLineEdit(reglages.modele_relecture)
        self.modele_relecture.setObjectName("mono")
        self.modele_relecture.setPlaceholderText(f"ex. {MODELE_RELECTURE_DEFAUT}, llama3.2:1b")
        self.modele_relecture.setToolTip(AIDE_RELECTURE)
        self.relecture_ia.toggled.connect(self._maj_relecture)
        self.apercu_direct = Interrupteur("Aperçu pendant la dictée (utilise plus le processeur)")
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
        self.message.setObjectName("doux")
        self.note_maison = QLabel("")
        self.note_maison.setObjectName("alerte")
        self.note_maison.setWordWrap(True)
        self.moteur.currentIndexChanged.connect(self._maj_note)

        contenu = QWidget()
        liste = QVBoxLayout(contenu)
        liste.setContentsMargins(MARGE, 26, MARGE, 8)
        liste.setSpacing(0)
        liste.addWidget(EnTete("Réglages"))
        liste.addSpacing(18)
        liste.addWidget(_groupe(
            "Dicter",
            _rangee("Raccourci", self.raccourci),
            _rangee("Déclenchement", self.mode),
            _rangee("Micro", self.micro),
            _rangee("Langue parlée", self.langue)))
        liste.addWidget(_groupe(
            "Reconnaître",
            _rangee("Moteur", self.moteur),
            self.note_maison,
            _rangee("Modèle Whisper", self.modele_pro),
            _rangee("Faisceau maison", self.faisceau_maison)))
        liste.addWidget(_groupe(
            "Écrire", self.coller, self.commandes, self.relecture_ia,
            _rangee("Modèle Ollama", self.modele_relecture)))
        liste.addWidget(_groupe(
            "Aperçu", self.apercu_direct,
            _rangee("Intervalle", self.apercu_intervalle),
            _rangee("Fenêtre analysée", self.apercu_fenetre)))
        liste.addWidget(_groupe("Windows", self.demarrage))
        liste.addStretch(1)

        self._sans_molette = SansMolette(self)
        for champ in (self.langue, self.micro, self.faisceau_maison,
                      self.apercu_intervalle, self.apercu_fenetre):
            champ.installEventFilter(self._sans_molette)

        defilement = QScrollArea()
        defilement.setWidgetResizable(True)
        defilement.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        defilement.setWidget(contenu)

        bouton = QPushButton("Enregistrer")
        bouton.setObjectName("principal")
        bouton.clicked.connect(self.valider)
        bas = QHBoxLayout()
        bas.setContentsMargins(MARGE, 14, MARGE, 24)
        bas.setSpacing(16)
        bas.addWidget(self.message, 1)
        bas.addWidget(bouton)

        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addWidget(defilement, 1)
        page.addWidget(filet())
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
        self.note_maison.setVisible(bool(self.note_maison.text()))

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
            definir_message(self.message, str(e), erreur=True)
        else:
            self._base = reglages
            definir_message(self.message, "Réglages enregistrés.")
            self.enregistres.emit(reglages)


class OngletHistorique(QWidget):
    def __init__(self, historique):
        super().__init__()
        self.historique = historique
        self._entrees = []
        self.entete = EnTete("Historique")

        self.recherche = QLineEdit()
        self.recherche.setPlaceholderText("Rechercher un mot ou un moteur")
        self.recherche.setObjectName("recherche")
        self.recherche.setClearButtonEnabled(True)
        self.recherche.textChanged.connect(self.rafraichir)

        self.liste = QListWidget()
        self.liste.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.liste.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.liste.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.liste.setMouseTracking(True)
        self.liste.setItemDelegate(DelegueHistorique(self.liste))
        self.liste.itemDoubleClicked.connect(lambda _: self.copier())

        self.vide = QLabel("")
        self.vide.setObjectName("vide")
        self.vide.setWordWrap(True)
        self.vide.setContentsMargins(MARGE, 40, MARGE, 0)
        self.vide.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.b_copier = QPushButton("Copier")
        self.b_copier.setObjectName("principal")
        self.b_supprimer = QPushButton("Supprimer")
        self.b_supprimer.setObjectName("discret")
        self.b_exporter = QPushButton("Exporter…")
        self.b_vider = QPushButton("Tout effacer")
        self.b_vider.setObjectName("discret")
        self.b_copier.clicked.connect(self.copier)
        self.b_supprimer.clicked.connect(self.supprimer)
        self.b_exporter.clicked.connect(self.exporter)
        self.b_vider.clicked.connect(self.vider)

        boutons = QHBoxLayout()
        boutons.setContentsMargins(MARGE, 14, MARGE, 24)
        boutons.setSpacing(10)
        boutons.addWidget(self.b_copier)
        boutons.addWidget(self.b_exporter)
        boutons.addWidget(self.b_supprimer)
        boutons.addStretch(1)
        boutons.addWidget(self.b_vider)

        haut = QVBoxLayout()
        haut.setContentsMargins(MARGE, 26, MARGE, 10)
        haut.setSpacing(12)
        haut.addWidget(self.entete)
        haut.addWidget(self.recherche)

        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addLayout(haut)
        page.addWidget(self.liste, 1)
        page.addWidget(self.vide, 1)
        page.addWidget(filet())
        page.addLayout(boutons)
        self.rafraichir()

    def rafraichir(self) -> None:
        self.liste.clear()
        filtre = self.recherche.text().strip()
        entrees = self.historique.lister(recherche=filtre)
        self._entrees = entrees
        plus_longue = max((e.duree_audio for e in entrees), default=0) or 1
        for e in entrees:
            try:
                date = datetime.fromisoformat(e.date)
                jour, heure = date.strftime("%d/%m/%y"), date.strftime("%H:%M")
            except ValueError:
                jour, heure = e.date, ""
            item = QListWidgetItem(f"{e.texte}\n{jour} {heure} · {e.moteur} · {e.duree_audio:.1f} s")
            item.setData(Qt.ItemDataRole.UserRole, (e.id, e.texte))
            item.setData(ROLE_META, {
                "texte": e.texte, "moteur": e.moteur, "jour": jour, "heure": heure,
                "duree": e.duree_audio, "part": e.duree_audio / plus_longue,
            })
            self.liste.addItem(item)

        n, total = len(entrees), sum(e.duree_audio for e in entrees)
        parle = f"{total:.0f} s" if total < 60 else f"{total / 60:.0f} min"
        self.entete.definir_mesure(f"{n} dictée{'s' if n > 1 else ''}, {parle} de voix" if n else "")
        self.vide.setText(
            "Aucune dictée ne correspond à ta recherche." if filtre and not entrees
            else "Aucune dictée pour l'instant. La première apparaîtra ici.")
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
    _signal_pret = Signal(object, float, str)   # (spectrogramme, durée, nom du fichier)

    def __init__(self, obtenir_moteur: Callable, obtenir_langue: Callable, obtenir_reglages=None):
        super().__init__()
        self._obtenir_moteur = obtenir_moteur
        self._obtenir_langue = obtenir_langue
        self._obtenir_reglages = obtenir_reglages
        self.resultat = None
        self.chemin: Path | None = None

        self.ecran = Ecran(accepte_fichiers=True)
        self.ecran.setMinimumHeight(170)
        self.ecran.definir_consigne("Dépose un enregistrement ici.",
                                    "wav, mp3, flac ou ogg. Tu obtiens le texte, corrigeable, "
                                    "et les sous-titres .srt.")
        self.ecran.clique.connect(self.choisir)
        self.ecran.depose.connect(lambda chemin: self.transcrire(Path(chemin)))

        self.b_choisir = QPushButton("Choisir un fichier audio…")
        self.b_choisir.setObjectName("principal")
        self.b_srt = QPushButton("Exporter en .srt")
        self.b_copier = QPushButton("Copier le texte")
        self.b_corrections = QPushButton('Appliquer mes corrections')
        self.b_corrections.clicked.connect(self.corriger)

        self.etat = QLabel("")
        self.etat.setObjectName("mesure")
        self.etat.setWordWrap(True)

        self.editeur = EditeurTranscription()
        self.texte = self.editeur.apercu
        self.editeur.modifie.connect(self._maj_boutons)
        self.b_choisir.clicked.connect(self.choisir)
        self.b_srt.clicked.connect(self.exporter)
        self.b_copier.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.editeur.texte()))
        self._termine.connect(self._sur_termine)
        self.editeur.segment_choisi.connect(self._montrer_segments)
        self._signal_pret.connect(self.ecran.afficher_fichier)

        haut = QHBoxLayout()
        haut.setSpacing(18)
        haut.addWidget(self.b_choisir)
        haut.addWidget(self.etat, 1)

        self._actions = QWidget()
        bas = QHBoxLayout(self._actions)
        bas.setContentsMargins(0, 0, 0, 0)
        bas.setSpacing(10)
        bas.addWidget(self.b_copier)
        bas.addWidget(self.b_srt)
        bas.addWidget(self.b_corrections)
        bas.addStretch(1)

        corps = QVBoxLayout()
        corps.setContentsMargins(MARGE, 22, MARGE, 24)
        corps.setSpacing(16)
        corps.addLayout(haut)
        corps.addWidget(self.editeur, 1)
        corps.addWidget(self._actions)

        self._page = QVBoxLayout(self)
        self._page.setContentsMargins(0, 0, 0, 0)
        self._page.setSpacing(0)
        self._page.addWidget(self.ecran, 1)
        self._page.addLayout(corps)
        self._montrer_editeur(False)
        self._maj_boutons()

    def _montrer_editeur(self, visible: bool) -> None:
        """Sans transcription, l'écran occupe toute la page."""
        self.editeur.setVisible(visible)
        self._actions.setVisible(visible)
        self._page.setStretch(1, 2 if visible else 0)

    def _montrer_segments(self, actif: int = -1) -> None:
        if self.editeur.document:
            self.ecran.definir_segments(
                [(s.debut, s.fin) for s in self.editeur.document.segments], actif)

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
        self._montrer_editeur(False)
        self.ecran.effacer()
        self.ecran.definir_analyse(True)
        self.ecran.setAcceptDrops(False)
        self.b_choisir.setEnabled(False)
        self._maj_boutons()
        self.etat.setText(f"Transcription de {chemin.name} avec {moteur.nom}…")
        threading.Thread(target=self._travail,
                         args=(moteur, chemin, self._obtenir_langue()), daemon=True).start()

    def _travail(self, moteur, chemin, langue) -> None:
        try:
            from stt.audio import charger_audio     # librosa : importé à la demande
            audio = charger_audio(str(chemin))
            self._signal_pret.emit(spectrogramme(audio), len(audio) / SR, chemin.name)
            self._termine.emit(moteur.transcrire(audio, langue), None)
        except Exception as e:
            self._termine.emit(None, f"Lecture ou transcription impossible : {e}")

    def _sur_termine(self, resultat, erreur) -> None:
        self.b_choisir.setEnabled(True)
        self.ecran.setAcceptDrops(True)
        self.ecran.definir_analyse(False)
        if erreur:
            self.etat.setText(erreur)
        else:
            self.resultat = resultat
            self.editeur.charger(resultat)
            self._montrer_editeur(bool(resultat.texte))
            self._montrer_segments()
            self.etat.setText(
                f"{resultat.duree_audio:.1f} s d'audio transcrites en "
                f"{resultat.temps_calcul:.1f} s".replace(".", ",")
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
        self.resize(1120, 760)
        self.setMinimumSize(980, 640)
        self._reglages = reglages
        self._etat = REPOS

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

        self.facade = Facade(PAGES)
        self.statut = self.facade.statut
        self.onglets = QStackedWidget()
        for page in (self.historique, self.fichier, self.reglages,     # ordre des index
                     self.corrections, self.modeles, self.direct):
            self.onglets.addWidget(page)
        self.onglets.currentChanged.connect(self.facade.regle.ouvrir)
        self.facade.regle.page_choisie.connect(self.onglets.setCurrentIndex)
        self.facade.declencheur.clicked.connect(self._sur_declencheur)
        self.onglets.setCurrentIndex(DICTEE)

        self.capteur = CapteurSpectre(self.isVisible, self)
        self.capteur.avance.connect(self._sur_spectre)

        page = QHBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addWidget(self.facade)
        page.addWidget(self.onglets, 1)
        self._maj_raccourci()

    def brancher_micro(self, source: Callable) -> None:
        """`source(secondes)` rend les derniers échantillons du micro."""
        self.capteur.source = source

    def _maj_raccourci(self) -> None:
        r = self._reglages
        self.facade.declencheur.raccourci = r.raccourci.upper()
        self.facade.declencheur.update()
        self.direct.definir_consigne(r.raccourci, r.mode, r.coller)

    def _sur_declencheur(self) -> None:
        if self._etat == REPOS:
            self.onglets.setCurrentIndex(DICTEE)
            self.direct.demarrer.emit()
        elif self._etat == ECOUTE:
            self.direct.arreter.emit()

    def _sur_spectre(self) -> None:
        self.facade.regle.definir_niveaux(self.capteur.derniere)
        self.direct.ecran.afficher_direct(self.capteur, ecoute=True)

    def _garder(self, reglages: Reglages) -> None:
        self._reglages = reglages
        self.reglages._base = reglages
        self._maj_raccourci()
        self.direct.regler(reglages.apercu_direct, reglages.apercu_intervalle_s,
                           reglages.apercu_fenetre_s)

    def _sur_corrections(self, corrections, actif):
        self.reglages.enregistres.emit(replace(self._reglages, corrections=corrections,
                                              corrections_actives=actif))

    def afficher_statut(self, texte: str) -> None:
        self.statut.setText(texte)

    def afficher_etat(self, etat: str) -> None:
        self._etat = etat
        self.capteur.afficher_etat(etat)
        self.facade.afficher_etat(etat)
        if etat != ECOUTE and self.capteur.donnees.shape[1]:
            self.direct.ecran.afficher_direct(self.capteur, ecoute=False)

    def afficher_niveau(self, rms: float) -> None:
        self.facade.declencheur.afficher_niveau(rms)

    def montrer(self, onglet: int | None = None) -> None:
        if onglet is not None:
            self.onglets.setCurrentIndex(onglet)
        self.historique.rafraichir()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def showEvent(self, evenement):
        teinter_barre_titre(self, PAPIER_DENSE, ENCRE)
        super().showEvent(evenement)

    def closeEvent(self, evenement):
        evenement.ignore()      # fermer la fenêtre ne quitte pas l'app (zone de notification)
        self.hide()
