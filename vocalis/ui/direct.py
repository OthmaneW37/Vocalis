"""Aperçu pendant la dictée et résultat final, sans collage de texte provisoire."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from ..direct import DUREE_FENETRE_S, INTERVALLE_DEFAUT_S


def _formater_secondes(valeur: float) -> str:
    texte = f'{valeur:.1f}'.rstrip('0').rstrip('.')
    return texte.replace('.', ',')


class OngletDirect(QWidget):
    demarrer = Signal()
    arreter = Signal()
    annuler = Signal()

    def __init__(self, actif, intervalle_s=INTERVALLE_DEFAUT_S, fenetre_s=DUREE_FENETRE_S):
        super().__init__()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.statut = QLabel('Prêt')
        self.texte = QPlainTextEdit()
        self.texte.setReadOnly(True)
        self.texte.setPlaceholderText('L’aperçu apparaîtra ici pendant que tu parles.')
        self.b_debut = QPushButton('Commencer la dictée')
        self.b_fin = QPushButton('Terminer et transcrire')
        self.b_annuler = QPushButton('Annuler')
        self.b_debut.clicked.connect(self.demarrer.emit)
        self.b_fin.clicked.connect(self.arreter.emit)
        self.b_annuler.clicked.connect(self.annuler.emit)
        boutons = QHBoxLayout()
        for bouton in (self.b_debut, self.b_fin, self.b_annuler):
            boutons.addWidget(bouton)
        disposition = QVBoxLayout(self)
        disposition.addWidget(self.note)
        disposition.addWidget(self.statut)
        disposition.addWidget(self.texte, 1)
        disposition.addLayout(boutons)
        self.regler(actif, intervalle_s, fenetre_s)
        self.afficher_etat('repos')

    def regler(self, actif, intervalle_s=INTERVALLE_DEFAUT_S, fenetre_s=DUREE_FENETRE_S):
        self.note.setText(
            f'Aperçu activé : les {_formater_secondes(fenetre_s)} dernières secondes sont réévaluées '
            f'environ toutes les {_formater_secondes(intervalle_s)} secondes. '
            'Seule la transcription finale est enregistrée et collée.' if actif else
            'Active « Aperçu pendant la dictée » dans Réglages pour voir le texte avant l’arrêt.')

    def afficher_etat(self, etat):
        self.b_debut.setEnabled(etat == 'repos')
        self.b_fin.setEnabled(etat == 'ecoute')
        self.b_annuler.setEnabled(etat != 'repos')
        self.statut.setText({'repos': 'Prêt', 'ecoute': 'Écoute… aperçu provisoire',
                             'transcription': 'Transcription finale en cours…',
                             'relecture': 'Relecture locale (Ollama)…'}[etat])

    def afficher_final(self, texte):
        self.texte.setPlainText(texte)
        self.statut.setText('Transcription finale')
