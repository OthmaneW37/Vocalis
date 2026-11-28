"""Adapte le modèle maison à une voix, à partir de quelques minutes d'enregistrements.

    .venv-gpu\\Scripts\\python -m modele.adapter --appareil directml

L'entraînement repart du modèle existant et mélange :
- les phrases enregistrées avec `outils/enregistrer_voix.py --adaptation`, répétées
  pour peser autant que le reste ;
- quelques milliers d'énoncés des livres audio d'origine, pour que le modèle
  n'oublie pas ce qu'il savait.

Dix phrases d'adaptation sont mises de côté pour choisir le meilleur point ; les 8
phrases de test (samples/ma_voix/) ne servent qu'à la mesure finale.
"""

import argparse
import json
import random
from pathlib import Path

import soundfile as sf

from .decodage import taux_erreur
from .donnees import Exemple, ecrire_manifeste, lire_manifeste
from .entrainer import entrainer
from .inference import Transcripteur, normaliser_volume

SR = 16000


def preparer_voix(dossier_voix: Path, sortie: Path) -> list[Exemple]:
    """Coupe les silences, normalise le volume, et écrit des copies prêtes à l'emploi."""
    from vocalis.vad import rogner_silences

    references = json.loads((dossier_voix / "references.json").read_text(encoding="utf-8"))
    sortie.mkdir(parents=True, exist_ok=True)
    exemples = []
    for nom, texte in sorted(references.items()):
        audio, sr = sf.read(dossier_voix / nom, dtype="float32")
        if sr != SR:
            raise ValueError(f"{nom} : {sr} Hz au lieu de {SR}")
        voix = rogner_silences(audio)
        if len(voix) < SR // 2:
            print(f"   ignoré (presque vide) : {nom}")
            continue
        copie = sortie / nom
        sf.write(copie, normaliser_volume(voix), SR)
        exemples.append(Exemple(copie.resolve(), len(voix) / SR, texte))
    return exemples


def mesurer(checkpoint: Path, exemples: list[Exemple]) -> tuple[float, float, list[str]]:
    from .donnees import charger_signal

    modele = Transcripteur(checkpoint)
    hypotheses = [" ".join(t for _, _, t in modele.transcrire(charger_signal(e.chemin)))
                  for e in exemples]
    references = [e.texte for e in exemples]
    return (taux_erreur(references, hypotheses),
            taux_erreur(references, hypotheses, "caractere"), hypotheses)


def main(arguments=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, default=Path("modeles/modele_maison.pt"))
    p.add_argument("--voix", type=Path, default=Path("samples/ma_voix/adaptation"))
    p.add_argument("--test", type=Path, default=Path("samples/ma_voix"))
    p.add_argument("--donnees", type=Path, default=Path("donnees"))
    p.add_argument("--sortie", type=Path, default=Path("entrainements/adaptation"))
    p.add_argument("--pas", type=int, default=800)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--livres", type=int, default=3000,
                   help="énoncés des livres audio mélangés pour ne pas oublier")
    p.add_argument("--controle", type=int, default=10,
                   help="phrases de ta voix mises de côté pour choisir le meilleur point")
    p.add_argument("--appareil", default="auto")
    p.add_argument("--travailleurs", type=int, default=2)
    p.add_argument("--secondes-par-lot", type=float, default=160.0)
    a = p.parse_args(arguments)

    a.sortie.mkdir(parents=True, exist_ok=True)
    voix = preparer_voix(a.voix, a.sortie / "voix")
    test = preparer_voix(a.test, a.sortie / "test")
    random.Random(0).shuffle(voix)
    dev, entrainement = voix[: a.controle], voix[a.controle:]
    if len(entrainement) < 4:
        raise SystemExit(f"Seulement {len(entrainement)} phrases d'entraînement : enregistre-"
                         "en davantage avec outils/enregistrer_voix.py --adaptation")

    livres = lire_manifeste(a.donnees / "train.tsv")
    random.Random(0).shuffle(livres)
    livres = livres[: a.livres]
    duree_voix = sum(e.duree for e in entrainement)
    repetitions = max(1, round(sum(e.duree for e in livres) / max(duree_voix, 1e-9)))
    donnees = a.sortie / "donnees"
    donnees.mkdir(exist_ok=True)
    ecrire_manifeste(donnees / "train.tsv", entrainement * repetitions + livres)
    ecrire_manifeste(donnees / "dev.tsv", dev)
    print(f"{len(entrainement)} phrases de ta voix ({duree_voix / 60:.1f} min, répétées "
          f"{repetitions} fois) + {len(livres)} énoncés de livres audio · "
          f"{len(dev)} phrases de contrôle · {len(test)} phrases de test", flush=True)

    avant = mesurer(a.checkpoint, test)
    entrainer(donnees=donnees, sortie=a.sortie / "run", depart=a.checkpoint,
              epoques=1000, pas_max=a.pas, lr=a.lr, montee=100,
              eval_tous_les=max(1, min(100, a.pas)), sauver_tous_les=10**9,
              debut_augmentation=0, appareil=a.appareil, travailleurs=a.travailleurs,
              secondes_par_lot=a.secondes_par_lot)
    meilleur = a.sortie / "run" / "meilleur.pt"
    apres = mesurer(meilleur, test)

    print()
    print(f"Sur tes {len(test)} phrases de test : WER {avant[0]:.1%} → {apres[0]:.1%} · "
          f"CER {avant[1]:.1%} → {apres[1]:.1%}")
    for e, h0, h1 in zip(test, avant[2], apres[2]):
        print(f"   réf   : {e.texte}\n   avant : {h0}\n   après : {h1}")
    resultats = {"phrases_entrainement": len(entrainement), "minutes_voix": duree_voix / 60,
                 "wer_avant": avant[0], "cer_avant": avant[1],
                 "wer_apres": apres[0], "cer_apres": apres[1], "modele": str(meilleur)}
    (a.sortie / "resultats.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"Modèle adapté : {meilleur}")
    return resultats


if __name__ == "__main__":
    main()
