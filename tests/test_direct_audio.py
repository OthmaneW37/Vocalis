import numpy as np
from vocalis.direct import derniers_echantillons
from vocalis.micro import Enregistreur


def test_fenetre_bornee_et_independante():
    blocs = [np.arange(5, dtype=np.float32), np.arange(5, 10, dtype=np.float32)]
    rendu = derniers_echantillons(blocs, secondes=3, sr=1)
    assert rendu.tolist() == [7, 8, 9]
    rendu[0] = -100
    assert blocs[-1][2] == 7
    assert derniers_echantillons([]).size == 0


def test_apercu_ne_consomme_pas_lenregistrement():
    micro = Enregistreur()
    micro._rappel(np.ones((16000, 1), dtype=np.float32), 16000, None, None)
    assert len(micro.instantane(.5)) == 8000
    assert len(micro.arreter()) == 16000
