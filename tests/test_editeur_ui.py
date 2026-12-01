from pathlib import Path

from stt.resultat import Resultat
from vocalis.ui.fenetre import OngletFichier


def test_copie_export_et_retablissement(qapp, tmp_path, monkeypatch):
    onglet = OngletFichier(lambda: None, lambda: 'fr')
    onglet.chemin = tmp_path / 'voix.wav'
    onglet._sur_termine(Resultat('bon jour', [(0.5, 2, 'bon jour')], duree_audio=2), None)
    onglet.editeur.table.item(0, 2).setText('Bonjour !')
    onglet.b_copier.click()
    assert qapp.clipboard().text() == 'Bonjour !'
    destination = tmp_path / 'corrige.srt'
    monkeypatch.setattr('vocalis.ui.fenetre.QFileDialog.getSaveFileName', lambda *a: (str(destination), ''))
    onglet.exporter()
    assert '00:00:00,500 --> 00:00:02,000\nBonjour !' in destination.read_text(encoding='utf-8')
    onglet.editeur.retablir()
    assert onglet.editeur.texte() == 'bon jour'
    onglet.editeur.table.item(0, 2).setText('')
    assert not onglet.b_srt.isEnabled() and not onglet.b_copier.isEnabled()
