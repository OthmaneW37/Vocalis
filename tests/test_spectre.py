"""Spectre affiché en direct : calcul des bandes, façade et écran."""

import numpy as np
import pytest

from vocalis.config import Reglages
from vocalis.controleur import ECOUTE, REPOS, TRANSCRIPTION
from vocalis.historique import Historique
from vocalis.spectre import NB_BANDES, colonnes, niveau_voix, spectrogramme


def sinus(hertz, secondes=1.0, amplitude=0.3):
    t = np.arange(int(16000 * secondes)) / 16000
    return (amplitude * np.sin(2 * np.pi * hertz * t)).astype(np.float32)


def test_une_note_allume_sa_bande():
    grave = spectrogramme(sinus(200)).mean(axis=1).argmax()
    aigu = spectrogramme(sinus(4000)).mean(axis=1).argmax()
    assert 0 < grave < 15 and 50 < aigu < NB_BANDES


@pytest.mark.parametrize("n", [0, 1, 79, 500, 16000])
def test_durees_limites(n):
    s = spectrogramme(np.zeros(n, dtype=np.float32))
    assert s.shape[0] == NB_BANDES and s.shape[1] <= 1200
    assert not s.size or s.max() == 0.0
    assert colonnes(np.zeros(n, dtype=np.float32), [n]).shape == (NB_BANDES, 1)


def test_niveau_borne_et_croissant():
    valeurs = [niveau_voix(r) for r in (-1.0, 0.0, 0.01, 0.05, 0.2, 2.0)]
    assert valeurs == sorted(valeurs) and valeurs[0] == 0.0 and valeurs[-1] == 1.0


def test_ecoute_puis_gel_du_dernier_signal(qapp):
    from vocalis.ui.fenetre import DICTEE, HISTORIQUE, FenetrePrincipale
    fenetre = FenetrePrincipale(Reglages(), Historique(), lambda: None)
    fenetre.brancher_micro(lambda s: sinus(440, s))
    fenetre.montrer(HISTORIQUE)
    demandes = []
    fenetre.direct.demarrer.connect(lambda: demandes.append("debut"))
    fenetre.direct.arreter.connect(lambda: demandes.append("fin"))

    fenetre.facade.declencheur.click()
    assert demandes == ["debut"] and fenetre.onglets.currentIndex() == DICTEE
    fenetre.afficher_etat(ECOUTE)
    fenetre.capteur._debut -= 1.0           # une seconde écoulée
    fenetre.capteur._lire()
    assert fenetre.capteur.donnees.shape[1] >= 50
    assert fenetre.facade.regle._cible.max() > 0.5
    fenetre.grab()
    fenetre.facade.declencheur.click()
    assert demandes == ["debut", "fin"]

    fenetre.afficher_etat(TRANSCRIPTION)
    assert not fenetre.facade.declencheur.isEnabled()
    fenetre.grab()
    fenetre.afficher_etat(REPOS)
    assert fenetre.capteur.donnees.shape[1] >= 50 and not fenetre.capteur._timer.isActive()
    fenetre.grab()
    fenetre.hide()


def test_fichier_depose_et_segment_surligne(qapp, tmp_path):
    from stt.resultat import Resultat
    from vocalis.ui.fenetre import OngletFichier
    onglet = OngletFichier(lambda: None, lambda: "fr")
    onglet.ecran.depose.emit(str(tmp_path / "voix.wav"))
    assert "chargement" in onglet.etat.text()
    onglet.chemin = tmp_path / "voix.wav"
    onglet._signal_pret.emit(spectrogramme(sinus(440, 2)), 2.0, "voix.wav")
    onglet._sur_termine(Resultat("un deux", [(0, 1, "un"), (1, 2, "deux")], duree_audio=2), None)
    onglet.editeur.table.setCurrentCell(1, 2)
    assert onglet.ecran._actif == 1 and len(onglet.ecran._segments) == 2
    onglet.resize(800, 600)
    onglet.grab()
