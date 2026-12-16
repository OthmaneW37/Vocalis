"""Machine à états de la dictée : REPOS → ECOUTE → TRANSCRIPTION → REPOS."""

import threading
import weakref

from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal

from stt.audio_base import SR

from .micro import MicroIndisponible
from .relecture import RelectureIndisponible, relire_texte
from .texte import appliquer_corrections, traiter_texte
from .direct import INTERVALLE_MS
from .vad import rogner_silences

REPOS, ECOUTE, TRANSCRIPTION, RELECTURE = "repos", "ecoute", "transcription", "relecture"
DUREE_MIN_S = 0.3           # en dessous, c'est un appui accidentel
DUREE_MAX_S = 300           # arrêt automatique d'un enregistrement oublié


class Controleur(QObject):
    etat_change = Signal(str)
    niveau = Signal(float)          # niveau du micro pendant l'écoute
    texte_pret = Signal(str)
    info = Signal(str)              # message non bloquant (rien entendu…)
    erreur = Signal(str)
    apercu = Signal(str)
    apercu_erreur = Signal(str)
    _apercu_termine = Signal(int, object, object)
    _relecture_debut = Signal(int)
    _termine = Signal(object, object)   # (Resultat | None, Exception | None)

    def __init__(self, moteur, enregistreur, historique, reglages, parent=None):
        super().__init__(parent if parent is not None else QCoreApplication.instance())
        self.moteur = moteur            # None tant que le modèle se charge
        self.enregistreur = enregistreur
        self.historique = historique
        self.reglages = reglages
        self.etat = REPOS
        self._session = 0
        self._apercu_occupe = False
        self._verrou_moteur = threading.Lock()
        self._direct_timer = QTimer(self)
        self._direct_timer.setInterval(INTERVALLE_MS)
        self._direct_timer.timeout.connect(self.actualiser_apercu)
        self._apercu_termine.connect(self._sur_apercu)
        self._relecture_debut.connect(self._sur_relecture_debut)
        # Message affiché si on dicte alors qu'aucun moteur n'est disponible.
        self.raison_indisponible = "Le moteur se charge encore, réessaie dans quelques secondes."
        reference = weakref.ref(self)
        def transmettre_niveau(valeur):
            controleur = reference()
            if controleur is not None:
                try:
                    controleur.niveau.emit(valeur)
                except RuntimeError:
                    pass  # le récepteur Qt a déjà été fermé
        enregistreur.sur_niveau = transmettre_niveau
        self._termine.connect(self._sur_termine)
        self._garde_fou = QTimer(self)
        self._garde_fou.setSingleShot(True)
        self._garde_fou.setInterval(DUREE_MAX_S * 1000)
        self._garde_fou.timeout.connect(self.fin_dictee)

    def _passer(self, etat: str) -> None:
        self.etat = etat
        self.etat_change.emit(etat)

    def changer_moteur(self, moteur) -> None:
        self.moteur = moteur

    def debut_dictee(self) -> None:
        if self.etat != REPOS:
            return                  # déjà en écoute, ou transcription en cours
        if self.moteur is None:
            self.erreur.emit(self.raison_indisponible)
            return
        try:
            self.enregistreur.demarrer()
        except MicroIndisponible as e:
            self.erreur.emit(str(e))
            return
        self._garde_fou.start()
        self._session += 1
        self.apercu.emit('')
        self._passer(ECOUTE)
        if self.reglages.apercu_direct and hasattr(self.enregistreur, 'instantane'):
            self._direct_timer.setInterval(int(round(self.reglages.apercu_intervalle_s * 1000)))
            self._direct_timer.start()

    def fin_dictee(self) -> None:
        if self.etat != ECOUTE:
            return
        self._garde_fou.stop()
        self._direct_timer.stop()
        self._session += 1     # ignore un aperçu qui finirait après le relâchement
        audio = self.enregistreur.arreter()
        if len(audio) / SR < DUREE_MIN_S:
            self._passer(REPOS)
            return
        voix = rogner_silences(audio)
        if len(voix) == 0:
            self._passer(REPOS)
            self.info.emit("Aucune voix détectée")
            return
        self._passer(TRANSCRIPTION)
        moteur, langue = self.moteur, self.reglages.langue
        threading.Thread(target=self._travail, args=(moteur, voix, langue, self._session),
                         daemon=True).start()

    def _sur_relecture_debut(self, session: int) -> None:
        if session == self._session and self.etat == TRANSCRIPTION:
            self._passer(RELECTURE)

    def _travail(self, moteur, voix, langue, session) -> None:
        try:
            with self._verrou_moteur:
                resultat = moteur.transcrire(voix, langue)
            avertissement = ""
            texte_brut = resultat.texte.strip()
            reglages = self.reglages
            if texte_brut and reglages.relecture_ia:
                langue_eff = resultat.langue or langue
                pre_corrige = traiter_texte(
                    texte_brut,
                    commandes=reglages.commandes_vocales and langue_eff in {None, "fr"},
                    corrections=reglages.corrections if reglages.corrections_actives else {},
                )
                if pre_corrige:
                    self._relecture_debut.emit(session)
                    try:
                        relu = relire_texte(pre_corrige, modele=reglages.modele_relecture)
                    except RelectureIndisponible as e:
                        avertissement = f"Relecture locale indisponible ({e}) : texte brut conservé"
                    else:
                        if reglages.corrections_actives and reglages.corrections:
                            relu = appliquer_corrections(relu, reglages.corrections)
                        resultat.texte = relu
                        self._termine.emit((session, moteur, resultat, True, avertissement), None)
                        return
            self._termine.emit((session, moteur, resultat, False, avertissement), None)
        except Exception as e:      # le fil ne doit jamais mourir en silence
            self._termine.emit((session, moteur, None), e)

    def _sur_termine(self, retour, exception) -> None:
        deja_traite = False
        avertissement = ""
        if retour is not None and len(retour) == 5:
            session, moteur, resultat, deja_traite, avertissement = retour
            if session != self._session:
                return
            retour = (moteur, resultat)
        elif retour is not None and len(retour) == 3:
            session, moteur, resultat = retour
            if session != self._session:
                return
            retour = (moteur, resultat)
        self._passer(REPOS)
        if exception is not None:
            self.erreur.emit(f"Échec de la transcription : {exception}")
            return
        moteur, resultat = retour
        texte = resultat.texte.strip()
        if not texte:
            self.info.emit("Rien n'a été reconnu")
            return
        if not deja_traite:
            langue = resultat.langue or self.reglages.langue
            texte = traiter_texte(
                texte,
                commandes=self.reglages.commandes_vocales and langue in {None, "fr"},
                corrections=self.reglages.corrections if self.reglages.corrections_actives else {},
            )
            if not texte:
                self.info.emit("Le texte a été supprimé par les corrections personnalisées")
                return
        if avertissement:
            self.info.emit(avertissement)
        self.historique.ajouter(texte, moteur.nom, resultat.duree_audio,
                                resultat.temps_calcul)
        self.texte_pret.emit(texte)

    def actualiser_apercu(self):
        if self.etat != ECOUTE or not self.reglages.apercu_direct or self._apercu_occupe:
            return
        if not hasattr(self.enregistreur, 'instantane'):
            return
        try:
            audio = self.enregistreur.instantane(self.reglages.apercu_fenetre_s)
        except TypeError:
            audio = self.enregistreur.instantane()
        if len(audio) < int(.6 * SR):
            return
        voix = rogner_silences(audio)
        if not len(voix):
            return
        self._apercu_occupe = True
        threading.Thread(target=self._travail_apercu,
                         args=(self._session, self.moteur, voix, self.reglages.langue), daemon=True).start()

    def _travail_apercu(self, session, moteur, audio, langue):
        try:
            with self._verrou_moteur:
                resultat = moteur.transcrire(audio, langue)
            self._apercu_termine.emit(session, resultat, None)
        except Exception as e:
            self._apercu_termine.emit(session, None, e)

    def _sur_apercu(self, session, resultat, erreur):
        self._apercu_occupe = False
        if session != self._session or self.etat != ECOUTE:
            return
        if erreur:
            self.apercu_erreur.emit(f'Aperçu indisponible : {erreur}. La transcription finale reste disponible à l’arrêt.')
            return
        langue = resultat.langue or self.reglages.langue
        self.apercu.emit(traiter_texte(resultat.texte.strip(),
            commandes=self.reglages.commandes_vocales and langue in {None, 'fr'},
            corrections=self.reglages.corrections if self.reglages.corrections_actives else {}))

    def annuler(self):
        self._session += 1
        self._garde_fou.stop()
        self._direct_timer.stop()
        if self.etat == ECOUTE:
            self.enregistreur.arreter()
        self._passer(REPOS)
        self.apercu.emit('')
        self.info.emit('Dictée annulée')
