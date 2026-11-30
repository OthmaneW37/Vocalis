import csv
import json

import numpy as np
import pytest

from outils import comparer as outil
from stt import comparaison as c
from stt.resultat import Resultat


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    refs = {"court.wav": "été", "long.wav": "le chat dort sur le tapis"}
    (tmp_path / "references.json").write_text(json.dumps(refs), encoding="utf-8")
    for nom in refs:
        (tmp_path / nom).touch()
    modele = tmp_path / "modele.pt"
    modele.touch()
    monkeypatch.setattr(outil, "charger_audio", lambda chemin: np.full(
        16000, 0.1 if chemin.endswith("court.wav") else 0.2, dtype=np.float32))
    monkeypatch.setattr(c, "_transcrire_whisper", lambda audio, *args: Resultat(
        "hiver" if audio[0] < 0.15 else "le chat dort sur le tapis", duree_audio=1.0,
        temps_calcul=0.2))
    monkeypatch.setattr(c, "_transcrire_maison", lambda audio, *args: Resultat(
        "été" if audio[0] < 0.15 else "le chien dort sur le tapis", duree_audio=1.0,
        temps_calcul=0.1))
    return tmp_path, modele


def test_wer_global_pondere_et_exports(corpus):
    dossier, modele = corpus
    rapport = outil.comparer_dossier(dossier, checkpoint=modele, condition="bruit")
    assert rapport["comparaison_complete"]
    for total in rapport["resume"].values():
        assert total["wer"] == pytest.approx(1 / 7)     # pas la moyenne des deux WER
        assert total["enregistrements_reussis"] == 2
    fichiers = outil.exporter(rapport, dossier / "sortie" / "essai")
    assert json.loads(fichiers[0].read_text(encoding="utf-8")) == rapport
    with fichiers[1].open(encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f, delimiter=";"))
    assert len(lignes) == 4 and lignes[0]["reference"] == "été"
    assert all(l["condition"] == "bruit" for l in lignes)


def test_echecs_ne_sont_pas_comptes_comme_reussites(corpus, monkeypatch):
    dossier, modele = corpus

    def casse(*args):
        raise RuntimeError("checkpoint invalide")

    monkeypatch.setattr(c, "_transcrire_maison", casse)
    rapport = outil.comparer_dossier(dossier, checkpoint=modele)
    assert not rapport["comparaison_complete"]
    assert rapport["resume"]["Modèle maison"]["wer"] is None
    assert rapport["resume"]["Modèle maison"]["enregistrements_en_echec"] == 2
    assert rapport["resume"]["Whisper small (244 M)"]["enregistrements_reussis"] == 2
    assert outil.main(["--dossier", str(dossier), "--checkpoint", str(modele),
                       "--sortie", str(dossier / "incomplet")]) == 1


def test_audio_manquant_detecte_avant_transcription(corpus):
    dossier, modele = corpus
    (dossier / "court.wav").unlink()
    with pytest.raises(FileNotFoundError, match="Audio absent"):
        outil.comparer_dossier(dossier, checkpoint=modele)
