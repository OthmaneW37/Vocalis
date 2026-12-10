from PySide6.QtCore import QEventLoop, QTimer
from vocalis.ui.modeles import OngletModeles


def test_telechargement_en_arriere_plan_et_erreur(qapp, monkeypatch):
    from vocalis import modeles
    monkeypatch.setattr(modeles, 'chemin_disponible', lambda *a: None)
    onglet = OngletModeles()
    def panne(*args):
        raise RuntimeError('réseau indisponible')
    monkeypatch.setattr(modeles, 'telecharger', panne)
    onglet.demarrer()
    boucle = QEventLoop()
    sonde = QTimer()
    sonde.timeout.connect(lambda: not onglet.occupe and boucle.quit())
    sonde.start(10)
    QTimer.singleShot(3000, boucle.quit)
    boucle.exec()
    assert not onglet.occupe and 'réseau indisponible' in onglet.message.text()
    assert onglet.b_telecharger.isEnabled()
    onglet._sur_avance((3_000_000_000, 4_000_000_000, 'B'))
    assert onglet.progression.value() == 75


def test_annulation_et_suppression_dans_onglet_modeles(qapp, monkeypatch):
    import threading
    from vocalis import modeles
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda *a: None)
    pret = threading.Event()
    def lent(cle, progression, annulation):
        pret.set()
        while not annulation.is_set():
            annulation.wait(0.05)
        raise modeles.TelechargementAnnule('Téléchargement annulé.')
    monkeypatch.setattr(modeles, 'telecharger', lent)

    onglet = OngletModeles()
    assert not onglet.b_annuler.isEnabled()
    assert not onglet.b_supprimer.isEnabled()
    onglet.demarrer()
    assert pret.wait(2)
    assert onglet.b_annuler.isEnabled()
    onglet.annuler()
    boucle = QEventLoop()
    sonde = QTimer()
    sonde.timeout.connect(lambda: not onglet.occupe and boucle.quit())
    sonde.start(10)
    QTimer.singleShot(3000, boucle.quit)
    boucle.exec()
    assert not onglet.occupe and 'annulé' in onglet.message.text().lower()

    # Installe un modèle maison factice dans le dossier de données puis le supprime via l'UI.
    fichier = modeles.dossier_donnees() / 'modele_maison.pt'
    fichier.write_bytes(b'checkpoint')
    onglet.choix.setCurrentIndex(onglet.choix.findData('maison'))
    onglet.rafraichir()
    assert onglet.b_supprimer.isEnabled()
    supprimes = []
    onglet.modele_supprime.connect(supprimes.append)
    onglet.supprimer()
    assert supprimes == ['maison'] and not fichier.exists()
    assert not onglet.b_supprimer.isEnabled()
