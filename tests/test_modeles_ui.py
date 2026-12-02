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
