"""Tests de la 2e passe phonétique (modele/correcteur.py) et de la relecture locale Ollama."""

import io
import json
import urllib.error

import numpy as np
import pytest

from stt.resultat import Resultat
from vocalis.config import Reglages
from vocalis.controleur import Controleur
from vocalis.historique import Historique
from vocalis.relecture import (
    MODELE_RELECTURE_DEFAUT,
    RelectureIndisponible,
    nettoyer_sortie_llm,
    relire_texte,
)


# --- Correcteur phonétique 100 % maison ------------------------------------

def test_correcteur_phonetique_repare_pseudo_mots_et_homophones():
    torch = pytest.importorskip("torch")
    from modele.correcteur import CorrecteurPhonetique, code_phonetique

    assert code_phonetique("internette") == code_phonetique("internet")
    assert code_phonetique("connection") == code_phonetique("connexion")

    corpus = (
        ["le modèle transforme la voix en texte sans connexion internet"] * 20
        + ["ce projet a été conçu et entraîné sur cent heures"] * 20
        + ["les mollusques marins vivent dans les océans"] * 20
    )
    corr = CorrecteurPhonetique.entrainer(corpus, min_bigramme=2)

    # Sérialisation compatible weights_only=True
    tampon = io.BytesIO()
    torch.save(corr.vers_dict(), tampon)
    tampon.seek(0)
    recharge = CorrecteurPhonetique.depuis_dict(
        torch.load(tampon, map_location="cpu", weights_only=True)
    )

    assert recharge.corriger("sans connexion internette") == "sans connexion internet"
    assert recharge.corriger("transforme la voir en texte") == "transforme la voix en texte"
    assert recharge.corriger("les molusques marins") == "les mollusques marins"
    # Les phrases déjà valides restent strictement inchangées
    assert recharge.corriger("ce projet a été conçu") == "ce projet a été conçu"


# --- Relecture locale Ollama -----------------------------------------------

def test_nettoyer_sortie_llm_et_garde_fou_hallucination():
    orig = "bonjour je teste la dictée vocale de mon application"
    assert nettoyer_sortie_llm(
        '<transcription>Bonjour, je teste la dictée vocale de mon application.</transcription>',
        orig,
    ) == "Bonjour, je teste la dictée vocale de mon application."
    assert nettoyer_sortie_llm('« Bonjour, je teste la dictée vocale de mon application. »', orig) == (
        "Bonjour, je teste la dictée vocale de mon application."
    )
    # Hallucination trop longue rejetée au profit du texte original
    hallucination = "Voici la version corrigée avec explications détaillées : " + "blabla " * 40
    assert nettoyer_sortie_llm(hallucination, orig) == orig
    # Sortie vide rejetée
    assert nettoyer_sortie_llm("   ", orig) == orig


def test_relire_texte_refuse_url_distante_et_gere_erreurs(monkeypatch):
    with pytest.raises(ValueError, match="adresse locale"):
        relire_texte("bonjour", url="https://exemple.com")

    class FausseReponse:
        def __init__(self, charge):
            self._charge = json.dumps(charge).encode("utf-8")

        def read(self):
            return self._charge

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    appels = []

    def faux_urlopen(req, timeout=0):
        appels.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return FausseReponse({"response": "Bonjour, je teste la dictée vocale."})

    monkeypatch.setattr("urllib.request.urlopen", faux_urlopen)
    sortie = relire_texte("bonjour je teste la dictée vocale", modele="qwen2.5:1.5b")
    assert sortie == "Bonjour, je teste la dictée vocale."
    assert appels[0][0] == "http://127.0.0.1:11434/api/generate"
    assert appels[0][1]["model"] == "qwen2.5:1.5b"

    def echec(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", echec)
    with pytest.raises(RelectureIndisponible):
        relire_texte("bonjour")


# --- Intégration dans Controleur & Réglages UI -----------------------------

class _FauxMoteur:
    nom = "Modèle maison"

    def __init__(self, texte):
        self._texte = texte

    def transcrire(self, audio, langue=None):
        return Resultat(self._texte, langue="fr", duree_audio=1.0, temps_calcul=0.05)


class _FauxEnregistreur:
    sur_niveau = None

    def demarrer(self):
        pass

    def arreter(self):
        t = np.arange(16000) / 16000
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_controleur_relecture_locale_et_repli_sans_perte(qapp, tmp_path, monkeypatch):
    reglages = Reglages(
        relecture_ia=True,
        modele_relecture="qwen2.5:1.5b",
        corrections={"vocalis": "Vocalis"},
        corrections_actives=True,
    )
    historique = Historique(tmp_path / "h.db")
    ctrl = Controleur(_FauxMoteur("bonjour je teste vocalis"), _FauxEnregistreur(),
                      historique, reglages)
    recus, infos = [], []
    ctrl.texte_pret.connect(recus.append)
    ctrl.info.connect(infos.append)

    monkeypatch.setattr("vocalis.controleur.relire_texte",
                        lambda texte, modele="": "Bonjour, je teste vocalis.")
    ctrl.debut_dictee()
    ctrl.fin_dictee()
    for _ in range(50):
        qapp.processEvents()
        if recus:
            break
    # Les corrections personnalisées restent prioritaires après la relecture LLM
    assert recus == ["Bonjour, je teste Vocalis."]
    assert infos == []

    # Si Ollama est éteint, le texte brut traité est conservé sans erreur bloquante
    recus.clear()
    monkeypatch.setattr("vocalis.controleur.relire_texte",
                        lambda *a, **k: (_ for _ in ()).throw(RelectureIndisponible("éteint")))
    ctrl.debut_dictee()
    ctrl.fin_dictee()
    for _ in range(50):
        qapp.processEvents()
        if recus:
            break
    assert recus == ["bonjour je teste Vocalis"]
    assert any("Relecture locale indisponible" in m for m in infos)


def test_reglages_et_ui_relecture_locale(qapp):
    from vocalis.ui.fenetre import OngletReglages

    assert Reglages(relecture_ia="oui", modele_relecture="   ")._valide() == Reglages(
        relecture_ia=False, modele_relecture=MODELE_RELECTURE_DEFAUT
    )

    onglet = OngletReglages(Reglages())
    assert not onglet.relecture_ia.isChecked()
    assert not onglet.modele_relecture.isEnabled()
    onglet.relecture_ia.setChecked(True)
    assert onglet.modele_relecture.isEnabled()
    onglet.modele_relecture.setText("llama3.2:1b")
    lu = onglet.lire()
    assert lu.relecture_ia is True and lu.modele_relecture == "llama3.2:1b"
