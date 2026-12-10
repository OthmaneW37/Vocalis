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
