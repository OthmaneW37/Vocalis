"""Construction Gradio et sortie complète d'une comparaison, sans poids réseau."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gradio")
import app
from stt import comparaison as c
from stt.resultat import Resultat


def test_mode_comparaison_impose_francais_et_deux_colonnes():
    langue, tache, modele, whisper, maison = app.changer_moteur("Comparer les deux")
    assert langue["value"] == "Français" and not langue["interactive"]
    assert tache["value"] == "Transcrire" and not tache["interactive"]
    assert whisper["visible"] and maison["visible"] and modele["interactive"]
    assert app.changer_moteur("Whisper")[0]["interactive"]
    assert not app.changer_moteur("Modèle maison")[2]["interactive"]


def test_sorties_exports_et_fichiers_independants(monkeypatch):
    monkeypatch.setattr(app, "charger_audio", lambda *args: np.ones(16000, dtype=np.float32))
    monkeypatch.setattr(app, "infos_fichier", lambda *args: {"frequence": 16000, "duree": 1})
    monkeypatch.setattr(app, "figure_signal", lambda *args, **kwargs: None)
    monkeypatch.setattr(c, "_transcrire_whisper", lambda *args: Resultat(
        "Bonjour", [(0, None, "Bonjour")], "fr", duree_audio=1, temps_calcul=0.2))
    monkeypatch.setattr(c, "_transcrire_maison", lambda *args: Resultat(
        "bonsoir", [(0, 1, "bonsoir")], "fr", duree_audio=1, temps_calcul=0.1))
    sortie = app.traiter("exemple.wav", "Comparer les deux", "tiny (39 M)",
                         "Français", "Transcrire", "bonjour")
    assert len(sortie) == 13
    assert sortie[0] == "Bonjour" and sortie[5] == "bonsoir"
    assert sortie[10][0][-1] == "0.0%" and sortie[10][1][-1] == "100.0%"
    assert "00:00:01,000" in Path(sortie[4]).read_text(encoding="utf-8")
    rapport = json.loads(Path(sortie[11]).read_text(encoding="utf-8"))
    assert rapport["mesures"][1]["score"]["wer"] == 1
    seconde = app.traiter("exemple.wav", "Whisper", "tiny (39 M)",
                          "Français", "Transcrire", "")
    assert sortie[4] != seconde[4] and sortie[11] != seconde[11]
    assert seconde[5:10] == ("", "", "", [], None)


def test_audio_absent_explique():
    with pytest.raises(app.gr.Error, match="Importe un fichier"):
        app.traiter(None, "Whisper", "tiny (39 M)", "Français", "Transcrire", "")
