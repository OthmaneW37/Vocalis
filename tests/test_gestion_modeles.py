from pathlib import Path

import huggingface_hub
import pytest

from vocalis import modeles


def test_installation_complete_et_reutilisation(monkeypatch):
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda *a: None)
    appels = []
    def faux(repo, local_dir, **options):
        appels.append(repo)
        for nom in modeles.FICHIERS_REQUIS:
            (Path(local_dir) / nom).write_bytes(b'modele de test')
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', faux)
    chemin = modeles.telecharger('base')
    assert modeles.chemin_disponible('base') == chemin
    assert modeles.taille_locale(chemin) > 0
    assert modeles.telecharger('base') == chemin and len(appels) == 1


def test_telechargement_incomplet_non_active(monkeypatch):
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda *a: None)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda *a, **k: None)
    with pytest.raises(ValueError, match='incomplet'):
        modeles.telecharger('small')
    assert modeles.chemin_disponible('small') is None


def test_installation_maison_et_echec_reseau(monkeypatch):
    def faux(repo, nom, local_dir, **options):
        chemin = Path(local_dir) / nom
        chemin.write_bytes(b'checkpoint de test')
        return str(chemin)
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', faux)
    chemin = modeles.telecharger('maison')
    assert modeles.chemin_disponible('maison') == chemin


def test_suppression_modele_local_et_protection_cache_externe(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda *a: None)
    def faux(repo, local_dir, **options):
        for nom in modeles.FICHIERS_REQUIS:
            (Path(local_dir) / nom).write_bytes(b'modele de test')
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', faux)
    chemin = modeles.telecharger('base')
    assert modeles.chemin_supprimable('base') == chemin
    assert modeles.supprimer('base') is True
    assert not chemin.exists()
    assert modeles.chemin_disponible('base') is None
    assert modeles.supprimer('base') is False

    # Un modèle issu du cache externe Hugging Face ne doit jamais être supprimé.
    externe = tmp_path / 'cache_externe'
    externe.mkdir()
    for nom in modeles.FICHIERS_REQUIS:
        (externe / nom).write_bytes(b'hf')
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda repo, f: str(externe / f))
    assert modeles.chemin_disponible('base') == externe
    assert modeles.chemin_supprimable('base') is None
    assert modeles.supprimer('base') is False
    assert externe.is_dir()


def test_annulation_telechargement_nettoie_temporaire(monkeypatch):
    import threading
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda *a: None)
    annulation = threading.Event()
    def faux(repo, local_dir, tqdm_class=None, **options):
        barre = tqdm_class(total=100)
        annulation.set()
        barre.update(10)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', faux)
    with pytest.raises(modeles.TelechargementAnnule):
        modeles.telecharger('small', annulation=annulation)
    assert modeles.chemin_disponible('small') is None
    zone = modeles.dossier_donnees() / 'modeles' / 'telechargements'
    assert not any(zone.iterdir())
