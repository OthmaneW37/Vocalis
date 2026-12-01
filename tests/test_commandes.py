import pytest

from vocalis.texte import interpreter_commandes


@pytest.mark.parametrize("dictee,attendu", [
    ("Bonjour virgule je teste Vocalis point", "Bonjour, je teste Vocalis."),
    ("Titre nouvelle ligne contenu nouveau paragraphe suite", "Titre\ncontenu\n\nsuite"),
    ("Bonjour, virgule, nouvelle ligne. merci point.", "Bonjour,\nmerci."),
    ("Tu viens point d’interrogation", "Tu viens?"),
    ("Bravo POINT D'EXCLAMATION", "Bravo!"),
    ("Détails deux points pain point virgule lait", "Détails: pain; lait"),
    ("pain point-virgule lait", "pain; lait"),
    ("pain point - virgule lait", "pain; lait"),
    ("nouvelle ligne", "\n"),
    ("nouveau paragraphe", "\n\n"),
    ("Sa pointure augmente progressivement", "Sa pointure augmente progressivement"),
    ("", ""),
])
def test_commandes_et_frontieres(dictee, attendu):
    assert interpreter_commandes(dictee) == attendu
