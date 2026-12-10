import threading
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer

from stt.resultat import Resultat
from vocalis.config import Reglages
from vocalis.controleur import Controleur, REPOS, TRANSCRIPTION
from vocalis.historique import Historique


def attendre(condition):
    boucle, sonde = QEventLoop(), QTimer()
    sonde.timeout.connect(lambda: condition() and boucle.quit())
    sonde.start(10)
    QTimer.singleShot(3000, boucle.quit)
    boucle.exec()
    assert condition()


def monter(moteur):
    signal = (.3 * np.sin(np.arange(32000, dtype=np.float32) / 12)).astype(np.float32)
    micro = SimpleNamespace(sur_niveau=None, demarrer=lambda: None,
                            arreter=lambda: signal, instantane=lambda: signal[:16000])
    c = Controleur(moteur, micro, Historique(), Reglages(apercu_direct=True))
    return c


def test_apercu_provisoire_ni_colle_ni_enregistre(qapp):
    moteur = SimpleNamespace(nom='Test', transcrire=lambda *a: Resultat('aperçu', langue='fr'))
    c = monter(moteur)
    apercus, finaux = [], []
    c.apercu.connect(apercus.append)
    c.texte_pret.connect(finaux.append)
    c.debut_dictee()
    c.actualiser_apercu()
    attendre(lambda: 'aperçu' in apercus)
    assert not finaux and not c.historique.lister()
    c.annuler()


def test_final_attend_apercu_et_ignore_retour_tardif(qapp):
    libere = threading.Event()
    appels = []
    def transcrire(audio, langue):
        appels.append(len(audio))
        if len(appels) == 1:
            libere.wait(3)
        return Resultat('aperçu' if len(audio) < 20000 else 'texte final', langue='fr')
    c = monter(SimpleNamespace(nom='Test', transcrire=transcrire))
    apercus, finaux = [], []
    c.apercu.connect(apercus.append)
    c.texte_pret.connect(finaux.append)
    c.debut_dictee()
    c.actualiser_apercu()
    attendre(lambda: appels)
    c.fin_dictee()
    assert c.etat == TRANSCRIPTION and len(appels) == 1
    libere.set()
    attendre(lambda: finaux)
    assert finaux == ['texte final'] and 'aperçu' not in apercus
    assert len(c.historique.lister()) == 1


def test_annulation_invalide_un_resultat_de_la_session_precedente(qapp):
    moteur = SimpleNamespace(nom='Test')
    c = monter(moteur)
    c.debut_dictee()
    ancienne_session = c._session
    c.annuler()
    c._sur_termine((ancienne_session, moteur, Resultat('à ignorer')), None)
    assert c.etat == REPOS and not c.historique.lister()


def test_dictee_depuis_fenetre_copie_sans_collage_dans_vocalis(qapp, monkeypatch):
    import vocalis.app as module
    from vocalis.raccourci import EcouteurClavier
    moteur = SimpleNamespace(nom='Test')
    monkeypatch.setattr(EcouteurClavier, 'demarrer', lambda *a: None)
    monkeypatch.setattr(module, 'creer_moteur', lambda *a: (moteur, None))
    colles = []
    monkeypatch.setattr(module, 'coller_texte', lambda *a: colles.append(a))
    vocalis = module.Vocalis(qapp)
    try:
        attendre(lambda: vocalis.controleur.moteur is not None)
        vocalis._dictee_fenetre = True
        vocalis._sur_texte('texte final')
        assert qapp.clipboard().text() == 'texte final' and not colles
    finally:
        vocalis.tray.hide()


def test_reglages_apercu_intervalle_et_fenetre(qapp):
    from vocalis.ui.direct import OngletDirect
    from vocalis.ui.fenetre import OngletReglages

    Reglages(apercu_direct=True, apercu_intervalle_s=4.5, apercu_fenetre_s=10.0).enregistrer()
    recharge = Reglages.charger()
    assert recharge.apercu_intervalle_s == 4.5 and recharge.apercu_fenetre_s == 10.0

    invalides = Reglages(apercu_intervalle_s=0.1, apercu_fenetre_s=99.0)._valide()
    assert invalides.apercu_intervalle_s == 2.5 and invalides.apercu_fenetre_s == 15.0
    booleens = Reglages(apercu_intervalle_s=True, apercu_fenetre_s=False)._valide()
    assert booleens.apercu_intervalle_s == 2.5 and booleens.apercu_fenetre_s == 15.0

    onglet = OngletReglages(Reglages(apercu_direct=False))
    assert not onglet.apercu_intervalle.isEnabled() and not onglet.apercu_fenetre.isEnabled()
    onglet.apercu_direct.setChecked(True)
    assert onglet.apercu_intervalle.isEnabled() and onglet.apercu_fenetre.isEnabled()
    onglet.apercu_intervalle.setValue(4.0)
    onglet.apercu_fenetre.setValue(20.0)
    lu = onglet.lire()
    assert lu.apercu_intervalle_s == 4.0 and lu.apercu_fenetre_s == 20.0

    direct = OngletDirect(True, lu.apercu_intervalle_s, lu.apercu_fenetre_s)
    assert '20 dernières secondes' in direct.note.text() and '4 secondes' in direct.note.text()


def test_controleur_applique_intervalle_et_fenetre_configures(qapp):
    signal = (.3 * np.sin(np.arange(32000, dtype=np.float32) / 12)).astype(np.float32)
    fenetres = []
    def instantane(secondes=15.0):
        fenetres.append(secondes)
        return signal[:16000]
    micro = SimpleNamespace(sur_niveau=None, demarrer=lambda: None,
                            arreter=lambda: signal, instantane=instantane)
    moteur = SimpleNamespace(nom='Test', transcrire=lambda *a: Resultat('aperçu', langue='fr'))
    reglages = Reglages(apercu_direct=True, apercu_intervalle_s=4.5, apercu_fenetre_s=8.0)
    c = Controleur(moteur, micro, Historique(), reglages)
    apercus = []
    c.apercu.connect(apercus.append)
    c.debut_dictee()
    assert c._direct_timer.interval() == 4500
    c.actualiser_apercu()
    attendre(lambda: 'aperçu' in apercus)
    assert fenetres == [8.0]
    c.annuler()
