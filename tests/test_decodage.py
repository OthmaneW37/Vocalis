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


def test_modele_langue_bpe_departage_les_homophones_acoustiques():
    pytest.importorskip("torch")
    from modele.langue import ModeleLangueBPE
    from modele.tokenizer import TokenizerBPE

    corpus = ["le modèle transforme ma voix"] * 30 + ["elle écoute ma voix"] * 20
    # Vocabulaire caractère/sous-mot court pour que « voix » et « voir » aient la même longueur
    tok = TokenizerBPE.entrainer(corpus, taille_vocab=48)
    lm = ModeleLangueBPE.entrainer(corpus, tok, min_3gram=1, min_4gram=1)
    recharge = ModeleLangueBPE.depuis_dict(lm.vers_dict())

    cible = tok.encoder("ma voix")
    intrus = tok.encoder("ma voir")
    assert len(cible) == len(intrus) and cible != intrus

    # À la dernière position (« x » contre « r »), l'acoustique penche légèrement vers « r »,
    # mais le modèle 4-grammes sait qu'après « ma voi » vient « x ».
    nb_trames = len(cible)
    matrice = np.full((nb_trames, tok.taille), -9.0, dtype=np.float64)
    for t, (id_cible, id_intrus) in enumerate(zip(cible, intrus)):
        if id_cible == id_intrus:
            matrice[t, id_cible] = -0.1
        else:
            matrice[t, id_intrus] = -0.55
            matrice[t, id_cible] = -0.75
    matrice -= np.log(np.exp(matrice).sum(axis=-1, keepdims=True))

    sans_lm = decoder_faisceau(matrice[None], [nb_trames], tok, largeur=6)
    avec_lm = decoder_faisceau(matrice[None], [nb_trames], tok, largeur=6,
                               modele_langue=recharge, poids_lm=0.5)
    assert sans_lm == ["ma voir"]
    assert avec_lm == ["ma voix"]
