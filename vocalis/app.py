"""Assemblage de l'app : zone de notification, raccourci, contrôleur, fenêtres."""

import logging
import sys
import threading

from PySide6.QtCore import QLockFile, QObject, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

from . import demarrage
from .chemins import dossier_donnees
from .config import Reglages
from .controleur import ECOUTE, REPOS, Controleur
from .historique import Historique
from .micro import Enregistreur
from .moteurs import creer_moteur
from .raccourci import DetecteurRaccourci, EcouteurClavier, analyser
from .saisie import coller_texte
from .ui.fenetre import (CORRECTIONS, DICTEE, FICHIER, HISTORIQUE, MODELES,
                         REGLAGES, FenetrePrincipale)
from .ui.pastille import Pastille
from .ui.style import FEUILLE, icone

journal = logging.getLogger("vocalis")


class Vocalis(QObject):
    _moteur_pret = Signal(object, object, int)      # moteur, avertissement, n° de demande
    _moteur_echec = Signal(str, int)
    _touche_debut = Signal()        # émis depuis le fil du crochet clavier
    _touche_fin = Signal()

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.app = app
        self.reglages = Reglages.charger()
        self.historique = Historique()
        self.controleur = Controleur(None, Enregistreur(self.reglages.micro),
                                     self.historique, self.reglages, parent=self)
        self.pastille = Pastille()
        self.fenetre = FenetrePrincipale(self.reglages, self.historique,
                                         lambda: self.controleur.moteur)
        self.fenetre.brancher_micro(self.controleur.enregistreur.instantane)
        self._demande = 0
        self._dictee_fenetre = False
        self._rechargement = QTimer(self)
        self._rechargement.setSingleShot(True)
        self._rechargement.timeout.connect(self._recharger_apres_installation)
        self._ecouteur: EcouteurClavier | None = None

        c = self.controleur
        c.etat_change.connect(self.pastille.afficher_etat)
        c.etat_change.connect(self.fenetre.afficher_etat)
        c.etat_change.connect(self._sur_etat)
        c.niveau.connect(self.pastille.afficher_niveau)
        c.niveau.connect(self.fenetre.afficher_niveau)
        c.texte_pret.connect(self._sur_texte)
        c.info.connect(self.pastille.afficher_message)
        c.erreur.connect(lambda m: self.pastille.afficher_message(m, 4000))
        c.etat_change.connect(self.fenetre.direct.afficher_etat)
        c.apercu.connect(self.fenetre.direct.texte.setPlainText)
        c.apercu_erreur.connect(self.fenetre.direct.statut.setText)
        c.erreur.connect(self.fenetre.direct.statut.setText)
        c.info.connect(self.fenetre.direct.statut.setText)
        c.texte_pret.connect(self.fenetre.direct.afficher_final)
        self.fenetre.direct.demarrer.connect(self._demarrer_depuis_fenetre)
        self.fenetre.direct.arreter.connect(self._terminer_depuis_fenetre)
        self.fenetre.direct.annuler.connect(self._annuler_depuis_fenetre)
        self._touche_debut.connect(self._demarrer_depuis_raccourci)
        self._touche_fin.connect(c.fin_dictee)
        self._moteur_pret.connect(self._sur_moteur_pret)
        self._moteur_echec.connect(self._sur_moteur_echec)
        self.fenetre.reglages.enregistres.connect(self._sur_reglages)
        self.fenetre.modele_installe.connect(self._sur_installation)

        self._creer_icone()
        self._brancher_raccourci()
        self._charger_moteur()

    # --- Zone de notification ------------------------------------------------

    def _creer_icone(self) -> None:
        self.icone_repos, self.icone_ecoute = icone(), icone(ecoute=True)
        self.tray = QSystemTrayIcon(self.icone_repos, self)
        menu = QMenu()
        menu.setStyleSheet(FEUILLE)
        for libelle, onglet in (("Historique", HISTORIQUE), ("Transcrire un fichier…", FICHIER),
                                ("Réglages", REGLAGES), ("Corrections", CORRECTIONS),
                                ("Modèles", MODELES), ("Dictée en direct", DICTEE)):
            action = QAction(libelle, menu)
            action.triggered.connect(lambda _=False, o=onglet: self.fenetre.montrer(o))
            menu.addAction(action)
        menu.addSeparator()
        quitter = QAction("Quitter Vocalis", menu)
        quitter.triggered.connect(self.quitter)
        menu.addAction(quitter)
        self._menu = menu
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda raison: raison == QSystemTrayIcon.ActivationReason.Trigger
            and self.fenetre.montrer())
        self.tray.show()

    def _statut(self, texte: str, consigne: str = "") -> None:
        """La fenêtre affiche déjà la consigne : seule l'icône la répète."""
        self.tray.setToolTip(f"Vocalis — {texte}{consigne and ' · ' + consigne}")
        self.fenetre.afficher_statut(texte[:1].upper() + texte[1:])

    def _sur_etat(self, etat: str) -> None:
        self.tray.setIcon(self.icone_ecoute if etat == ECOUTE else self.icone_repos)
        if etat == REPOS:
            QTimer.singleShot(0, self._fin_mode_fenetre)

    def _fin_mode_fenetre(self):
        if self.controleur.etat == REPOS:
            self._dictee_fenetre = False

    # --- Raccourci -----------------------------------------------------------

    def _brancher_raccourci(self) -> None:
        if self._ecouteur is not None:
            self._ecouteur.arreter()
        detecteur = DetecteurRaccourci(analyser(self.reglages.raccourci), self.reglages.mode,
                                       self._touche_debut.emit, self._touche_fin.emit)
        self._ecouteur = EcouteurClavier(detecteur)
        self._ecouteur.demarrer()

    def _consigne(self) -> str:
        geste = "maintiens" if self.reglages.mode == "maintenir" else "appuie sur"
        return f"{geste} {self.reglages.raccourci.upper()} pour dicter"

    # --- Moteur --------------------------------------------------------------

    def _charger_moteur(self) -> None:
        self._demande += 1
        self.controleur.changer_moteur(None)
        nom = "du modèle maison" if self.reglages.moteur == "maison" else "de Whisper"
        self.controleur.raison_indisponible = (f"Chargement {nom} en cours, "
                                               "réessaie dans quelques secondes.")
        journal.info("chargement du moteur %s (demande %d)", self.reglages.moteur, self._demande)
        self._statut(f"chargement {nom}…")
        threading.Thread(target=self._travail_moteur,
                         args=(self.reglages, self._demande), daemon=True).start()

    def _travail_moteur(self, reglages, demande) -> None:
        try:
            moteur, avertissement = creer_moteur(reglages)
            self._moteur_pret.emit(moteur, avertissement, demande)
        except Exception as e:
            journal.exception("échec du chargement du moteur %s", reglages.moteur)
            self._moteur_echec.emit(str(e), demande)

    def _sur_moteur_pret(self, moteur, avertissement, demande) -> None:
        if demande != self._demande:
            return              # un réglage plus récent a relancé un chargement
        journal.info("moteur prêt : %s%s", moteur.nom,
                     f" (avertissement : {avertissement})" if avertissement else "")
        self.controleur.changer_moteur(moteur)
        self._statut(f"{moteur.nom} prêt", self._consigne())
        self.pastille.afficher_message(avertissement or f"Prêt · {self._consigne()}", 3500)

    def _sur_moteur_echec(self, message, demande) -> None:
        if demande != self._demande:
            return
        self.controleur.raison_indisponible = f"Moteur indisponible : {message}"
        self._statut(f"moteur indisponible : {message}")
        self.pastille.afficher_message("Le moteur n'a pas pu être chargé", 4000)

    # --- Événements ----------------------------------------------------------

    def _sur_installation(self, cle):
        attendu = 'maison' if self.reglages.moteur == 'maison' else self.reglages.modele_pro
        if cle == attendu:
            self._rechargement.start(500)

    def _recharger_apres_installation(self):
        if self.controleur.etat != REPOS:
            self._rechargement.start(500)
        else:
            self._charger_moteur()

    def _sur_texte(self, texte: str) -> None:
        journal.info("dictée (%s) : %d caractères", self.controleur.moteur.nom, len(texte))
        presse_papiers = self.app.clipboard()
        if self.reglages.coller and not self._dictee_fenetre:
            coller_texte(texte, presse_papiers)
        else:
            presse_papiers.setText(texte)
            self.pastille.afficher_message("Texte copié")
        if self.fenetre.isVisible():
            self.fenetre.historique.rafraichir()

    def _demarrer_depuis_fenetre(self):
        if self.controleur.etat == REPOS:
            self._dictee_fenetre = True
            self.controleur.debut_dictee()
            if self.controleur.etat != ECOUTE:
                self._dictee_fenetre = False

    def _demarrer_depuis_raccourci(self):
        if self.controleur.etat == REPOS:
            self._dictee_fenetre = False
        self.controleur.debut_dictee()

    def _terminer_depuis_fenetre(self):
        self.controleur.fin_dictee()
        self._brancher_raccourci()

    def _annuler_depuis_fenetre(self):
        self._dictee_fenetre = False
        self.controleur.annuler()
        self._brancher_raccourci()

    def _sur_reglages(self, nouveaux: Reglages) -> None:
        anciens, self.reglages = self.reglages, nouveaux
        nouveaux.enregistrer()
        self.controleur.reglages = nouveaux
        self.controleur.enregistreur.peripherique = nouveaux.micro
        if (nouveaux.raccourci, nouveaux.mode) != (anciens.raccourci, anciens.mode):
            self._brancher_raccourci()
        if nouveaux.demarrage_auto != anciens.demarrage_auto:
            try:
                demarrage.activer(nouveaux.demarrage_auto)
            except OSError as e:
                self.pastille.afficher_message(f"Démarrage automatique impossible : {e}", 4000)
        changement_moteur = (
            (nouveaux.moteur, nouveaux.modele_pro) != (anciens.moteur, anciens.modele_pro)
            or (nouveaux.moteur == "maison" and nouveaux.faisceau_maison != anciens.faisceau_maison)
        )
        if changement_moteur:
            if self.controleur.etat == REPOS:
                self._charger_moteur()
            else:
                self._rechargement.start(500)
        elif self.controleur.moteur is not None:
            self._statut(f"{self.controleur.moteur.nom} prêt", self._consigne())

    def quitter(self) -> None:
        self._rechargement.stop()
        self.controleur.annuler()
        if self._ecouteur is not None:
            self._ecouteur.arreter()
        self.tray.hide()
        self.app.quit()


def configurer_journal() -> None:
    r"""Journal dans %APPDATA%\Vocalis\vocalis.log (le texte dicté n'y est pas écrit)."""
    from logging.handlers import RotatingFileHandler

    sortie = RotatingFileHandler(dossier_donnees() / "vocalis.log", maxBytes=1_000_000,
                                 backupCount=1, encoding="utf-8")
    sortie.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    journal.addHandler(sortie)
    journal.setLevel(logging.INFO)


NOM_CANAL_IPC = "VocalisInstanceLocale"


def _reveiller_instance_existante() -> bool:
    """Demande à l'instance déjà lancée d'afficher sa fenêtre au premier plan."""
    prise = QLocalSocket()
    prise.connectToServer(NOM_CANAL_IPC)
    if not prise.waitForConnected(400):
        return False
    prise.write(b"montrer")
    prise.flush()
    prise.waitForBytesWritten(400)
    prise.disconnectFromServer()
    return True


def main() -> int:
    configurer_journal()
    journal.info("démarrage de Vocalis")
    app = QApplication(sys.argv)
    app.setApplicationName("Vocalis")
    app.setQuitOnLastWindowClosed(False)

    verrou = QLockFile(str(dossier_donnees() / "vocalis.lock"))
    verrou.setStaleLockTime(0)
    if not verrou.tryLock(100):
        if _reveiller_instance_existante():
            return 0
        QMessageBox.information(None, "Vocalis", "Vocalis est déjà lancé : "
                                "cherche son icône dans la zone de notification.")
        return 0

    vocalis = Vocalis(app)
    QLocalServer.removeServer(NOM_CANAL_IPC)
    serveur_ipc = QLocalServer(vocalis)

    def _sur_demande_reveil() -> None:
        while serveur_ipc.hasPendingConnections():
            client = serveur_ipc.nextPendingConnection()
            if client is not None:
                client.close()
                client.deleteLater()
        vocalis.fenetre.montrer()

    serveur_ipc.newConnection.connect(_sur_demande_reveil)
    serveur_ipc.listen(NOM_CANAL_IPC)

    if not Reglages.chemin().exists():      # premier lancement : on se présente
        vocalis.reglages.enregistrer()
        vocalis.fenetre.montrer(REGLAGES)
    elif "--minimise" not in sys.argv:
        vocalis.fenetre.montrer(DICTEE)
    code = app.exec()
    serveur_ipc.close()
    verrou.unlock()
    return code
