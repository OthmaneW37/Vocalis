"""Disponibilité et installation locale des modèles, sans importer PyTorch."""

import json
from pathlib import Path
import shutil
import tempfile

from .chemins import dossier_donnees

CATALOGUE = {
    'base': ('Whisper base', 'Systran/faster-whisper-base'),
    'small': ('Whisper small', 'Systran/faster-whisper-small'),
    'large-v3-turbo': ('Whisper large-v3-turbo', 'mobiuslabsgmbh/faster-whisper-large-v3-turbo'),
    'maison': ('Modèle maison français', 'OthmaneW/vocalis-conformer-ctc-fr'),
}
FICHIERS_REQUIS = ('config.json', 'model.bin', 'tokenizer.json')


class TelechargementAnnule(Exception):
    """Levée lorsqu'un téléchargement de modèle est annulé par l'utilisateur."""


def dossier_pro(taille):
    if taille not in CATALOGUE or taille == 'maison':
        raise ValueError('Modèle Whisper inconnu.')
    return dossier_donnees() / 'modeles' / ('whisper-' + taille)


def chemin_supprimable(cle):
    """Retourne le chemin géré par Vocalis pouvant être supprimé, ou None."""
    if cle not in CATALOGUE:
        raise ValueError('Modèle inconnu.')
    if cle == 'maison':
        fichier = dossier_donnees() / 'modele_maison.pt'
        return fichier if fichier.is_file() else None
    dossier = dossier_pro(cle)
    return dossier if dossier.is_dir() else None


def supprimer(cle) -> bool:
    """Supprime un modèle stocké dans le dossier de données de Vocalis."""
    cible = chemin_supprimable(cle)
    if cible is None:
        return False
    racine = dossier_donnees().resolve()
    if not cible.resolve().is_relative_to(racine):
        raise ValueError('Chemin de modèle inattendu.')
    if cible.is_file():
        cible.unlink()
    else:
        shutil.rmtree(cible)
    return True


def chemin_disponible(cle):
    if cle not in CATALOGUE:
        raise ValueError('Modèle inconnu.')
    if cle == 'maison':
        from .moteurs.maison import chemin_checkpoint
        fichier = chemin_checkpoint()
        return fichier if fichier.is_file() and fichier.stat().st_size else None
    dossier = dossier_pro(cle)
    if (dossier / '.pret.json').is_file() and all((dossier / f).is_file() for f in FICHIERS_REQUIS):
        return dossier
    # Reconnaît aussi les téléchargements de l'ancienne version de l'application.
    from huggingface_hub import try_to_load_from_cache
    chemins = [try_to_load_from_cache(CATALOGUE[cle][1], f) for f in FICHIERS_REQUIS]
    if all(isinstance(c, str) and Path(c).is_file() for c in chemins):
        parents = {Path(c).parent for c in chemins}
        if len(parents) == 1:
            return parents.pop()
    return None


def taille_locale(chemin):
    if chemin is None:
        return 0
    chemin = Path(chemin)
    return chemin.stat().st_size if chemin.is_file() else sum(p.stat().st_size for p in chemin.rglob('*') if p.is_file())


def telecharger(cle, progression=lambda *a: None, annulation=None):
    if cle not in CATALOGUE:
        raise ValueError('Modèle inconnu.')
    present = chemin_disponible(cle)
    if present:
        return present

    def verifier_annulation():
        if annulation is not None and annulation.is_set():
            raise TelechargementAnnule('Téléchargement annulé.')

    verifier_annulation()
    from huggingface_hub import hf_hub_download, snapshot_download
    from tqdm.auto import tqdm

    class Barre(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs['disable'] = True
            super().__init__(*args, **kwargs)
            verifier_annulation()
            progression(self.n, self.total or 0, getattr(self, 'unit', ''))

        def update(self, n=1):
            verifier_annulation()
            self.n += n
            progression(self.n, self.total or 0, getattr(self, 'unit', ''))

    zone = dossier_donnees() / 'modeles' / 'telechargements'
    zone.mkdir(parents=True, exist_ok=True)
    temporaire = Path(tempfile.mkdtemp(prefix='modele-', dir=zone))
    try:
        repo = CATALOGUE[cle][1]
        if cle == 'maison':
            fichier = Path(hf_hub_download(repo, 'modele_maison.pt', local_dir=temporaire, tqdm_class=Barre))
            verifier_annulation()
            if not fichier.is_file() or not fichier.stat().st_size:
                raise ValueError('Le téléchargement du modèle maison est vide.')
            destination = dossier_donnees() / 'modele_maison.pt'
            fichier.replace(destination)
        else:
            snapshot_download(repo, local_dir=temporaire, tqdm_class=Barre,
                              allow_patterns=[*FICHIERS_REQUIS, 'preprocessor_config.json', 'vocabulary.*'])
            verifier_annulation()
            if not all((temporaire / f).is_file() and (temporaire / f).stat().st_size for f in FICHIERS_REQUIS):
                raise ValueError('Le téléchargement est incomplet ; le modèle n’a pas été activé.')
            destination = dossier_pro(cle)
            destination.mkdir(parents=True, exist_ok=True)
            for fichier in temporaire.iterdir():
                if fichier.is_file():
                    fichier.replace(destination / fichier.name)
            (destination / '.pret.json').write_text(json.dumps({'repo': repo}), encoding='utf-8')
        progression(1, 1, 'modèle')
        return destination
    finally:
        if not temporaire.resolve().is_relative_to(zone.resolve()):
            raise ValueError('Dossier temporaire inattendu.')
        shutil.rmtree(temporaire, ignore_errors=True)
