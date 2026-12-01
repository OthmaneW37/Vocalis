from types import SimpleNamespace

from stt.resultat import Resultat
from vocalis.config import Reglages
from vocalis.controleur import Controleur
from vocalis.historique import Historique


def test_option_enregistree_et_formulaire(qapp):
    from vocalis.ui.fenetre import OngletReglages

    onglet = OngletReglages(Reglages())
    assert not onglet.commandes.isChecked()
    onglet.commandes.setChecked(True)
    config = onglet.lire()
    config.enregistrer()
    assert Reglages.charger().commandes_vocales


def test_option_invalide_ne_s_active_pas():
    Reglages.chemin().write_text('{"commandes_vocales": "false"}', encoding="utf-8")
    assert not Reglages.charger().commandes_vocales


def test_dictée_traitee_avant_collage_et_historique(qapp):
    moteur = SimpleNamespace(nom="Modèle maison")
    config = Reglages(commandes_vocales=True)
    c = Controleur(moteur, SimpleNamespace(sur_niveau=None), Historique(), config)
    textes = []
    c.texte_pret.connect(textes.append)
    c._sur_termine((moteur, Resultat("Bonjour virgule nouvelle ligne merci point", langue="fr")), None)
    assert textes == ["Bonjour,\nmerci."]
    assert c.historique.lister()[0].texte == textes[0]
    config.commandes_vocales = False
    c._sur_termine((moteur, Resultat("un point important", langue="fr")), None)
    assert textes[-1] == "un point important"


def test_commande_seule_et_langue_etrangere(qapp):
    moteur = SimpleNamespace(nom="Whisper base")
    c = Controleur(moteur, SimpleNamespace(sur_niveau=None), Historique(),
                    Reglages(commandes_vocales=True))
    textes = []
    c.texte_pret.connect(textes.append)
    c._sur_termine((moteur, Resultat("nouvelle ligne", langue="fr")), None)
    assert textes == ["\n"]
    c._sur_termine((moteur, Resultat("a point of view", langue="en")), None)
    assert textes[-1] == "a point of view"
