from stt.resultat import Resultat
from vocalis.edition import DocumentTranscription


def test_correction_garde_les_horaires_et_le_resultat_original():
    original = Resultat('bon jour monde', [(0.2, 1.5, 'bon jour'), (2, None, 'monde')], duree_audio=3)
    doc = DocumentTranscription(original)
    doc.modifier(0, 'Bonjour')
    assert doc.texte == 'Bonjour monde'
    assert '00:00:00,200 --> 00:00:01,500\nBonjour' in doc.srt()
    assert '00:00:02,000 --> 00:00:03,000\nmonde' in doc.srt()
    assert original.segments[0][2] == 'bon jour'
    doc.reinitialiser()
    assert doc.texte == original.texte


def test_segment_efface_et_texte_sans_segments():
    doc = DocumentTranscription(Resultat('bonjour', duree_audio=2))
    assert '00:00:02,000' in doc.srt()
    doc.modifier(0, '  ')
    assert doc.texte == '' and doc.srt() == ''
    assert DocumentTranscription(Resultat('')).srt() == ''
