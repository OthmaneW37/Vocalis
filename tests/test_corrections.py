from vocalis.config import Reglages
from vocalis.texte import appliquer_corrections, traiter_texte


def test_mots_entiers_phrases_prioritaires_et_pas_de_boucle():
    assert appliquer_corrections('Vocalisse et vocalissement', {'vocalisse': 'Vocalis'}) == 'Vocalis et vocalissement'
    assert appliquer_corrections('chat noir et chat', {'chat': 'chien', 'chat noir': 'panthère'}) == 'panthère et chien'
    assert appliquer_corrections('a b', {'a': 'b', 'b': 'a'}) == 'b a'
    assert traiter_texte('vocalisse virgule merci point', commandes=True,
                         corrections={'vocalisse': 'Vocalis'}) == 'Vocalis, merci.'


def test_persistance_et_dictionnaires_independants():
    a, b = Reglages(), Reglages()
    a.corrections['vocalisse'] = 'Vocalis'
    assert b.corrections == {}
    a.enregistrer()
    assert Reglages.charger().corrections == a.corrections
    Reglages.chemin().write_text('{"corrections": {"": "x", "mot": 5, "bon": "bien"}}', encoding='utf-8')
    assert Reglages.charger().corrections == {'bon': 'bien'}
