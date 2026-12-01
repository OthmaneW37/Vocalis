from pathlib import Path
from stt.resultat import Resultat
from vocalis.config import Reglages
from vocalis.historique import Historique
from vocalis.ui.fenetre import FenetrePrincipale


def test_enregistrement_et_correction_fichier(qapp):
    fenetre = FenetrePrincipale(Reglages(), Historique(), lambda: None)
    recus = []
    fenetre.reglages.enregistres.connect(recus.append)
    fenetre.corrections.ajouter('vocalisse', 'Vocalis')
    fenetre.corrections.valider()
    assert recus[0].corrections == {'vocalisse': 'Vocalis'}
    assert fenetre.reglages.lire().corrections == recus[0].corrections
    fenetre.fichier.chemin = Path('voix.wav')
    fenetre.fichier._sur_termine(Resultat('vocalisse', [(0, 2, 'vocalisse')], duree_audio=2), None)
    fenetre.fichier.corriger()
    assert fenetre.fichier.editeur.texte() == 'Vocalis'
    assert fenetre.fichier.editeur.document.segments[0].fin == 2


def test_doublons_refuses(qapp):
    from vocalis.ui.corrections import OngletCorrections
    onglet = OngletCorrections(Reglages())
    recus = []
    onglet.enregistres.connect(lambda *a: recus.append(a))
    onglet.ajouter('mot', 'un')
    onglet.ajouter('MOT', 'deux')
    onglet.valider()
    assert not recus and 'double' in onglet.message.text()
