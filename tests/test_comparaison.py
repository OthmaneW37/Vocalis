"""Comparaison sans télécharger de poids : audio, erreurs et WER communs."""

import numpy as np
import pytest

from stt import comparaison as c
from stt.resultat import Resultat


def test_meme_audio_et_meme_normalisation(monkeypatch):
    recus = []

    def whisper(audio, modele, langue, tache):
        recus.append((audio, langue))
        return Resultat("Bonjour le monde !", duree_audio=2.0, temps_calcul=0.4)

    def maison(audio, checkpoint):
        recus.append((audio, "fr"))
        return Resultat("bonjour le chat", duree_audio=2.0, temps_calcul=0.1)

    monkeypatch.setattr(c, "_transcrire_whisper", whisper)
    monkeypatch.setattr(c, "_transcrire_maison", maison)
    mesures = c.comparer(np.ones(32000), reference="Bonjour le monde.", langue=None)
    assert recus[0][0] is recus[1][0]
    assert recus[0][0].dtype == np.float32
    assert [langue for _, langue in recus] == ["fr", "fr"]
    assert mesures[0].score["wer"] == 0
    assert mesures[1].score["wer"] == pytest.approx(1 / 3)
    assert mesures[0].resultat.facteur_temps_reel == 0.2


def test_modele_absent_ne_se_fait_pas_passer_pour_whisper(monkeypatch, tmp_path):
    appels = []

    def whisper(*args):
        appels.append(1)
        return Resultat("bonjour", duree_audio=1.0)

    monkeypatch.setattr(c, "_transcrire_whisper", whisper)
    mesures = c.comparer(np.ones(16000), reference="bonjour", checkpoint=tmp_path / "absent.pt")
    assert appels == [1]
    assert mesures[0].score["wer"] == 0
    assert "Modèle maison absent" in mesures[1].erreur
    assert mesures[1].resultat is None and mesures[1].score is None


def test_echec_whisper_ne_bloque_pas_maison(monkeypatch):
    def casse(*args):
        raise RuntimeError("réseau indisponible")

    monkeypatch.setattr(c, "_transcrire_whisper", casse)
    monkeypatch.setattr(c, "_transcrire_maison", lambda *args: Resultat("bonjour"))
    mesures = c.comparer(np.ones(16000))
    assert mesures[0].erreur == "réseau indisponible"
    assert mesures[1].resultat.texte == "bonjour"


@pytest.mark.parametrize("options", [{"langue": "en"}, {"tache": "translate"}])
def test_refuse_comparaison_hors_francais(options):
    with pytest.raises(ValueError, match="uniquement le français"):
        c.comparer(np.ones(16000), **options)


@pytest.mark.parametrize("audio", [np.zeros(0), np.zeros((100, 2))])
def test_audio_invalide(audio):
    with pytest.raises(ValueError, match="vide ou n'est pas en mono"):
        c.comparer(audio)


def test_pas_de_faux_zero_sans_reference(monkeypatch):
    monkeypatch.setattr(c, "_transcrire_maison", lambda *args: Resultat("bonjour"))
    assert c.comparer(np.ones(16000), choix="maison")[0].score is None
    with pytest.raises(ValueError, match="contenir des mots"):
        c.comparer(np.ones(16000), reference="... !")


def test_transcription_vide_compte_comme_suppressions(monkeypatch):
    monkeypatch.setattr(c, "_transcrire_maison", lambda *args: Resultat(""))
    mesure = c.comparer(np.ones(16000), choix="maison", reference="bonjour le monde")[0]
    assert mesure.score["wer"] == 1 and mesure.score["suppressions"] == 3


def test_whisper_seul_garde_la_traduction(monkeypatch):
    recus = []

    def whisper(audio, modele, langue, tache):
        recus.append((langue, tache))
        return Resultat("hello")

    monkeypatch.setattr(c, "_transcrire_whisper", whisper)
    mesures = c.comparer(np.ones(16000), choix="whisper", langue="en", tache="translate")
    assert len(mesures) == 1 and recus == [("en", "translate")]


def test_checkpoint_remplace_recharge_le_modele(monkeypatch, tmp_path):
    from vocalis.moteurs import maison

    fichier = tmp_path / "modele.pt"
    fichier.write_bytes(b"premier")
    charges = []

    class FauxMaison:
        def __init__(self, checkpoint):
            charges.append(checkpoint.read_bytes())

        def transcrire(self, *args):
            return Resultat("bonjour")

    monkeypatch.setattr(maison, "MoteurMaison", FauxMaison)
    c._charger_maison.cache_clear()
    try:
        c._transcrire_maison(np.ones(100), fichier)
        c._transcrire_maison(np.ones(100), fichier)
        import os
        modification = fichier.stat().st_mtime_ns
        fichier.write_bytes(b"second")
        os.utime(fichier, ns=(modification + 1_000_000, modification + 1_000_000))
        c._transcrire_maison(np.ones(100), fichier)
        assert charges == [b"premier", b"second"]
    finally:
        c._charger_maison.cache_clear()
