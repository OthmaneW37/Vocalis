"""Page de dictée : spectrogramme de la voix et texte, sans collage provisoire."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
                               QVBoxLayout, QWidget)

from ..controleur import ECOUTE, REPOS
from ..direct import DUREE_FENETRE_S, INTERVALLE_DEFAUT_S
from .composants import MARGE, Ecran, filet, repolir


def _formater_secondes(valeur: float) -> str:
    texte = f'{valeur:.1f}'.rstrip('0').rstrip('.')
    return texte.replace('.', ',')


class OngletDirect(QWidget):
    demarrer = Signal()
    arreter = Signal()
    annuler = Signal()

    def __init__(self, actif, intervalle_s=INTERVALLE_DEFAUT_S, fenetre_s=DUREE_FENETRE_S):
        super().__init__()
        self.ecran = Ecran()
        self.ecran.setMinimumHeight(200)

        self.texte = QPlainTextEdit()
        self.texte.setObjectName('dictee')
        self.texte.setReadOnly(True)
        self.texte.document().setDocumentMargin(0)
        self.texte.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.texte.setPlaceholderText('Le texte de ta dictée s’écrira ici.')

        self.statut = QLabel('Prêt')
        self.statut.setObjectName('mesure')
        self.note = QLabel()
        self.note.setObjectName('doux')
        self.note.setWordWrap(True)

        # Démarrer et terminer passent par le déclencheur de la façade.
        self.b_annuler = QPushButton('Annuler')
        self.b_annuler.clicked.connect(self.annuler.emit)

        pied = QWidget()
        pied.setFixedHeight(40)
        actions = QHBoxLayout(pied)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(20)
        actions.addWidget(self.note, 1)
        actions.addWidget(self.statut)
        actions.addWidget(self.b_annuler)

        corps = QVBoxLayout()
        corps.setContentsMargins(MARGE, 26, MARGE, 24)
        corps.setSpacing(14)
        corps.addWidget(self.texte, 1)
        corps.addWidget(filet())
        corps.addWidget(pied)

        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addWidget(self.ecran, 5)
        page.addLayout(corps, 6)

        self.regler(actif, intervalle_s, fenetre_s)
        self.afficher_etat(REPOS)

    def regler(self, actif, intervalle_s=INTERVALLE_DEFAUT_S, fenetre_s=DUREE_FENETRE_S):
        self.note.setText(
            f'Aperçu activé : les {_formater_secondes(fenetre_s)} dernières secondes sont relues '
            f'toutes les {_formater_secondes(intervalle_s)} secondes environ.' if actif else
            'Active « Aperçu pendant la dictée » dans Réglages pour voir le texte avant l’arrêt.')

    def definir_consigne(self, raccourci: str, mode: str, coller: bool) -> None:
        geste = (f'Maintiens {raccourci.upper()}, parle, relâche.' if mode == 'maintenir'
                 else f'Appuie sur {raccourci.upper()}, parle, appuie encore.')
        suite = ('Le texte s’écrit dans la fenêtre où se trouve ton curseur.' if coller
                 else 'Le texte est copié dans le presse-papiers.')
        self.ecran.definir_consigne(geste, suite)

    def _definir_provisoire(self, provisoire: bool) -> None:
        self.texte.setProperty('provisoire', 'true' if provisoire else 'false')
        repolir(self.texte)

    def afficher_etat(self, etat):
        if etat == ECOUTE:
            self._definir_provisoire(True)
        self.ecran.definir_analyse(etat not in (REPOS, ECOUTE))
        self.b_annuler.setVisible(etat != REPOS)
        self.statut.setText({'repos': 'Prêt', 'ecoute': 'Écoute… aperçu provisoire',
                             'transcription': 'Transcription finale en cours…',
                             'relecture': 'Relecture locale (Ollama)…'}[etat])

    def afficher_final(self, texte):
        self._definir_provisoire(False)
        self.texte.setPlainText(texte)
        self.statut.setText('Transcription finale')
