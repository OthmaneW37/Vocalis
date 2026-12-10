"""Tests du décodage CTC (glouton et faisceau), exécutables sans PyTorch."""

import numpy as np
import pytest

from modele.decodage import decoder_faisceau, decoder_faisceau_un, decoder_glouton


class _TokenizerSimple:
    def __init__(self, symboles):
        self.symboles = symboles

    def decoder(self, ids):
        return "".join(self.symboles[i] for i in ids)


def _log_probas(probas):
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(probas, dtype=np.float64))


def test_faisceau_regroupe_les_chemins_equivalents_et_bat_le_glouton():
    # Vocab : 0=<blanc>, 1='a', 2='b'
    # Glouton choisit ('a', 'b') de probabilité 0.46 * 0.44 = 0.2024.
    # Le préfixe ('a',) somme (a, blanc) + (blanc, a) + (a, a) = 0.3216.
    lp = _log_probas([
        [0.40, 0.46, 0.14],
        [0.40, 0.16, 0.44],
    ])
    tok = _TokenizerSimple(["<blanc>", "a", "b"])
    assert decoder_glouton(lp[None], [2], tok) == ["ab"]
    assert decoder_faisceau(lp[None], [2], tok, largeur=4) == ["a"]


def test_faisceau_distingue_repetition_avec_et_sans_blanc():
    # (a, a) -> 'a' ; (a, blanc, a) -> 'aa'
    sans_blanc = _log_probas([
        [0.05, 0.90, 0.05],
        [0.05, 0.90, 0.05],
    ])
    avec_blanc = _log_probas([
        [0.05, 0.90, 0.05],
        [0.90, 0.05, 0.05],
        [0.05, 0.90, 0.05],
    ])
    assert decoder_faisceau_un(sans_blanc, largeur=3) == [1]
    assert decoder_faisceau_un(avec_blanc, largeur=3) == [1, 1]


def test_faisceau_longueurs_variables_sequence_vide_et_validation():
    tok = _TokenizerSimple(["<blanc>", "a", "b"])
    lot = _log_probas([
        [[0.05, 0.90, 0.05], [0.05, 0.05, 0.90], [0.05, 0.90, 0.05]],
        [[0.95, 0.03, 0.02], [0.95, 0.03, 0.02], [0.05, 0.90, 0.05]],
    ])
    # Seules les longueurs demandées doivent être décodées.
    assert decoder_faisceau(lot, [2, 2], tok, largeur=3) == ["ab", ""]
    assert decoder_faisceau_un(np.zeros((0, 3)), largeur=3) == []
    with pytest.raises(ValueError):
        decoder_faisceau_un(lot[0], largeur=0)
