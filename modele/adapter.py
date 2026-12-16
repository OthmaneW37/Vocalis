"""Adapte le modèle maison à une voix et au bruit ambiant, à partir de quelques minutes d'audio.

    .venv-gpu\\Scripts\\python -m modele.adapter --appareil directml

L'entraînement repart du modèle de base (ou de la moyenne des checkpoints v2) et mélange :
- les phrases enregistrées avec `outils/enregistrer_voix.py --adaptation`, nettoyées
  et enrichies par perturbation de débit/couleur/bruit léger ;
- quelques milliers d'énoncés des livres audio d'origine (propres et bruités), pour
  préserver le vocabulaire général et renforcer la tenue au bruit ;
- un modèle de langue BPE 4-grammes appris uniquement sur `donnees/train.tsv`,
  embarqué dans le checkpoint final pour le décodage par faisceau.

Dix phrases d'adaptation sont mises de côté pour le contrôle ; les 8 phrases de test
(`samples/ma_voix/`) et `donnees/test.tsv` ne servent qu'à la mesure finale.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from .correcteur import CorrecteurPhonetique
from .decodage import taux_erreur
from .donnees import Exemple, charger_signal, ecrire_manifeste, lire_manifeste
from .entrainer import entrainer, moyenner_etats
from .evaluer import evaluer_modele
from .inference import Transcripteur, charger_checkpoint, preparer_tranche, sauver_checkpoint
from .langue import ModeleLangueBPE
from .tokenizer import TokenizerBPE

SR = 16000


def preparer_voix(dossier_voix: Path, sortie: Path) -> list[Exemple]:
    """Coupe les silences sans tronquer les mots, filtre le grondement et normalise."""
    from vocalis.vad import rogner_silences

    references = json.loads((dossier_voix / "references.json").read_text(encoding="utf-8"))
    sortie.mkdir(parents=True, exist_ok=True)
    exemples = []
    for nom, texte in sorted(references.items()):
        audio, sr = sf.read(dossier_voix / nom, dtype="float32")
        if sr != SR:
            raise ValueError(f"{nom} : {sr} Hz au lieu de {SR}")
        voix = rogner_silences(audio, sr=SR, marge_s=0.25)
        if len(voix) < SR // 2:
            print(f"   ignoré (presque vide) : {nom}")
            continue
        propre = preparer_tranche(voix, sr=SR, forcer_normalisation=True)
        copie = sortie / nom
        sf.write(copie, propre, SR)
        exemples.append(Exemple(copie.resolve(), len(propre) / SR, texte))
    return exemples


def _bruit_colore(n: int, rng: np.random.Generator) -> np.ndarray:
    """Génère un bruit rose/ambiant réaliste (spectre en 1/f^alpha) de variance unité."""
    blanc = rng.standard_normal(n).astype(np.float32)
    spectre = np.fft.rfft(blanc)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    alpha = rng.uniform(0.5, 1.2)
    pente = 1.0 / np.maximum(freqs, 60.0) ** (alpha * 0.5)
    colore = np.fft.irfft(spectre * pente, n=n).astype(np.float32)
    ecart = float(np.sqrt(np.mean(colore ** 2))) + 1e-8
    return colore / ecart


def _ajouter_bruit(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    rms_signal = float(np.sqrt(np.mean(signal ** 2)))
    if rms_signal < 1e-5:
        return signal
    bruit = _bruit_colore(len(signal), rng)
    rms_bruit = rms_signal / (10.0 ** (snr_db / 20.0))
    return np.clip(signal + bruit * rms_bruit, -0.99, 0.99).astype(np.float32)


def augmenter_voix(exemples: list[Exemple], sortie: Path, graine: int = 0) -> list[Exemple]:
    """Crée 4 variantes acoustiques par phrase (débit ±5 %, bruit ambiant, timbre micro)."""
    sortie.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(graine)
    enrichis = list(exemples)
    for ex in exemples:
        sig = charger_signal(ex.chemin)
        racine = ex.chemin.stem

        # 1. Débit 0.95x (plus lent) et 1.05x (plus rapide)
        for suffixe, haut, bas, gain in (("lent", 20, 19, 0.92), ("rapide", 20, 21, 1.08)):
            etire = resample_poly(sig, haut, bas).astype(np.float32)
            etire = np.clip(etire * gain, -0.99, 0.99)
            cible = sortie / f"{racine}_{suffixe}.wav"
            sf.write(cible, etire, SR)
            enrichis.append(Exemple(cible.resolve(), len(etire) / SR, ex.texte))

        # 2. Bruit ambiant modéré (SNR 18 à 25 dB)
        bruite = _ajouter_bruit(sig, float(rng.uniform(18.0, 25.0)), rng)
        cible_b = sortie / f"{racine}_bruit.wav"
        sf.write(cible_b, bruite, SR)
        enrichis.append(Exemple(cible_b.resolve(), len(bruite) / SR, ex.texte))

        # 3. Légère variation de réponse fréquentielle (distance au micro)
        coef = float(rng.uniform(-0.15, 0.15))
        filtre = np.empty_like(sig)
        filtre[0] = sig[0]
        filtre[1:] = sig[1:] - coef * sig[:-1]
        filtre = preparer_tranche(filtre, sr=SR, forcer_normalisation=True)
        cible_c = sortie / f"{racine}_timbre.wav"
        sf.write(cible_c, filtre, SR)
        enrichis.append(Exemple(cible_c.resolve(), len(filtre) / SR, ex.texte))

    return enrichis


def augmenter_livres_bruit(livres: list[Exemple], sortie: Path,
                           nb_bruites: int = 800, graine: int = 1) -> list[Exemple]:
    """Ajoute une copie bruitée (SNR 10–24 dB) d'une fraction des livres audio."""
    if nb_bruites <= 0 or not livres:
        return []
    sortie.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(graine)
    choisis = livres[: min(nb_bruites, len(livres))]
    bruites = []
    for i, ex in enumerate(choisis):
        sig = charger_signal(ex.chemin)
        snr = float(rng.uniform(10.0, 24.0))
        melange = _ajouter_bruit(sig, snr, rng)
        cible = sortie / f"mls_bruit_{i:04d}.wav"
        sf.write(cible, melange, SR)
        bruites.append(Exemple(cible.resolve(), len(melange) / SR, ex.texte))
    return bruites


def mesurer(checkpoint: Path, exemples: list[Exemple],
            largeur_faisceau: int | None = None) -> tuple[float, float, list[str]]:
    modele = Transcripteur(checkpoint, largeur_faisceau=largeur_faisceau)
    hypotheses = [" ".join(t for _, _, t in modele.transcrire(charger_signal(e.chemin)))
                  for e in exemples]
    references = [e.texte for e in exemples]
    return (taux_erreur(references, hypotheses),
            taux_erreur(references, hypotheses, "caractere"), hypotheses)


def _checkpoint_depart_par_defaut() -> Path:
    original = Path("modeles/modele_maison_original.pt")
    return original if original.is_file() else Path("modeles/modele_maison.pt")


def _preparer_depart(principal: Path, secondaire: Path | None) -> dict:
    d1 = torch.load(str(principal), map_location="cpu", weights_only=True)
    if secondaire is not None and secondaire.is_file():
        d2 = torch.load(str(secondaire), map_location="cpu", weights_only=True)
        d1 = {**d1, "poids": moyenner_etats([d1["poids"], d2["poids"]])}
    return d1


def main(arguments=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, default=_checkpoint_depart_par_defaut())
    p.add_argument("--checkpoint-secondaire", type=Path,
                   default=Path("entrainements/v2/dernier.pt"),
                   help="second checkpoint à moyenner au départ s'il existe")
    p.add_argument("--voix", type=Path, default=Path("samples/ma_voix/adaptation"))
    p.add_argument("--test", type=Path, default=Path("samples/ma_voix"))
    p.add_argument("--donnees", type=Path, default=Path("donnees"))
    p.add_argument("--sortie", type=Path, default=Path("entrainements/adaptation"))
    p.add_argument("--pas", type=int, default=1200)
    p.add_argument("--lr", type=float, default=1.1e-4)
    p.add_argument("--livres", type=int, default=3500,
                   help="énoncés des livres audio mélangés pour ne pas oublier")
    p.add_argument("--livres-bruit", type=int, default=800,
                   help="énoncés des livres audio enrichis de bruit ambiant")
    p.add_argument("--part-voix", type=float, default=0.42,
                   help="poids cible de la voix adaptée dans le mélange d'entraînement")
    p.add_argument("--controle", type=int, default=10,
                   help="phrases de ta voix mises de côté pour choisir le meilleur point")
    p.add_argument("--appareil", default="auto")
    p.add_argument("--travailleurs", type=int, default=2)
    p.add_argument("--secondes-par-lot", type=float, default=160.0)
    a = p.parse_args(arguments)

    a.sortie.mkdir(parents=True, exist_ok=True)
    voix = preparer_voix(a.voix, a.sortie / "voix")
    # Mesure finale sur les fichiers originaux du dossier test (conditions réelles)
    refs_test = json.loads((a.test / "references.json").read_text(encoding="utf-8"))
    test_brut = [Exemple((a.test / nom).resolve(), 0.0, txt)
                 for nom, txt in sorted(refs_test.items())]
    test_rogne = preparer_voix(a.test, a.sortie / "test")

    random.Random(0).shuffle(voix)
    dev_voix, entrainement_base = voix[: a.controle], voix[a.controle:]
    if len(entrainement_base) < 4:
        raise SystemExit(f"Seulement {len(entrainement_base)} phrases d'entraînement : enregistre-"
                         "en davantage avec outils/enregistrer_voix.py --adaptation")

    tous_livres = lire_manifeste(a.donnees / "train.tsv")
    depart = _preparer_depart(
        a.checkpoint,
        a.checkpoint_secondaire if a.checkpoint_secondaire != a.checkpoint else None,
    )
    tokenizer = TokenizerBPE(depart["fusions"])
    print("Construction du modèle de langue BPE 4-grammes et du correcteur phonétique…", flush=True)
    textes_lm = [e.texte for e in tous_livres] + [e.texte for e in entrainement_base] * 15
    lm = ModeleLangueBPE.entrainer(textes_lm, tokenizer)
    correcteur = CorrecteurPhonetique.entrainer(textes_lm)

    entrainement_voix = augmenter_voix(entrainement_base, a.sortie / "voix_aug", graine=0)
    livres = list(tous_livres)
    random.Random(0).shuffle(livres)
    livres_propres = livres[: a.livres]
    livres_bruites = augmenter_livres_bruit(
        livres[a.livres : a.livres + a.livres_bruit],
        a.sortie / "livres_bruit", nb_bruites=a.livres_bruit, graine=1,
    )
    corpus_livres = livres_propres + livres_bruites

    duree_voix_base = sum(e.duree for e in entrainement_base)
    duree_voix_aug = sum(e.duree for e in entrainement_voix)
    duree_livres = sum(e.duree for e in corpus_livres)
    ratio = a.part_voix / max(1.0 - a.part_voix, 1e-3)
    repetitions = max(1, round((duree_livres * ratio) / max(duree_voix_aug, 1e-9)))

    # Jeu de validation combiné : majorité sur la voix cible + contrôle de rétention MLS
    dev_mls = lire_manifeste(a.donnees / "dev.tsv")[:15] if (a.donnees / "dev.tsv").is_file() else []
    dev_combine = dev_voix * 10 + dev_mls

    donnees = a.sortie / "donnees"
    donnees.mkdir(exist_ok=True)
    ecrire_manifeste(donnees / "train.tsv", entrainement_voix * repetitions + corpus_livres)
    ecrire_manifeste(donnees / "dev.tsv", dev_combine)
    print(f"{len(entrainement_base)} phrases de ta voix ({duree_voix_base / 60:.1f} min, "
          f"{len(entrainement_voix)} variantes × {repetitions}) + {len(livres_propres)} livres "
          f"propres + {len(livres_bruites)} livres bruités · {len(dev_voix)} phrases de contrôle "
          f"· {len(test_brut)} phrases de test", flush=True)

    avant = mesurer(a.checkpoint, test_rogne, largeur_faisceau=1)
    dossier_run = a.sortie / "run"
    for ancien in ("journal.csv", "meilleur.pt", "dernier.pt", "moyenne.pt"):
        if (dossier_run / ancien).is_file():
            (dossier_run / ancien).unlink()

    entrainer(
        donnees=donnees, sortie=dossier_run, depart=depart,
        epoques=1000, pas_max=a.pas, lr=a.lr, montee=120,
        eval_tous_les=max(1, min(100, a.pas)), sauver_tous_les=10**9,
        debut_augmentation=100,
        options_augmentation={"masques_freq": 2, "largeur_freq": 14,
                              "masques_temps": 3, "part_temps": 0.04},
        geler_norme_lot=True, decroissance_cosinus=True, facteur_lr_haut=0.25,
        garder_meilleurs=3,
        infos_supplementaires={
            "modele_langue": lm.vers_dict(),
            "correcteur": correcteur.vers_dict(),
        },
        appareil=a.appareil, travailleurs=a.travailleurs,
        secondes_par_lot=a.secondes_par_lot,
    )

    # Choisit le meilleur checkpoint et facteur WiSE-FT sur le seul jeu de contrôle !
    candidats = [p for p in (dossier_run / "moyenne.pt", dossier_run / "meilleur.pt",
                             dossier_run / "dernier.pt") if p.is_file()]
    poids_depart_base = depart["poids"]
    meilleur_score_dev = (float("inf"), float("inf"))
    meilleur_choix = (candidats[0], 1.0, None)
    for chemin_cand in candidats:
        m_c, t_c, inf_c = charger_checkpoint(chemin_cand)
        poids_cand = {k: v.clone() for k, v in m_c.state_dict().items()}
        for alpha in (1.0, 0.85, 0.75):
            melange = {}
            for cle, val in poids_cand.items():
                if val.is_floating_point():
                    melange[cle] = (alpha * val.float() + (1.0 - alpha) * poids_depart_base[cle].float()).to(val.dtype)
                else:
                    melange[cle] = poids_depart_base[cle]
            m_c.load_state_dict(melange)
            res_c = evaluer_modele(m_c, t_c, dev_voix, largeur_faisceau=10, modele_langue=lm)
            cle_score = (res_c["wer"], res_c["cer"])
            if cle_score < meilleur_score_dev:
                meilleur_score_dev = cle_score
                meilleur_choix = (chemin_cand, alpha, melange)

    retenu, alpha_retenu, poids_retenus = meilleur_choix
    print(f"Sélection sur contrôle : {retenu.name} (WiSE-FT alpha={alpha_retenu:.2f}, "
          f"WER dev_voix {meilleur_score_dev[0]:.1%}, CER {meilleur_score_dev[1]:.1%})", flush=True)

    # Sauvegarde un checkpoint allégé (sans l'état de l'optimiseur AdamW) prêt pour l'application
    mod_fin, tok_fin, infos_fin = charger_checkpoint(retenu)
    if poids_retenus is not None:
        mod_fin.load_state_dict(poids_retenus)
    export = a.sortie / "modele_adapte.pt"
    cles_meta = {k: v for k, v in infos_fin.items() if k not in {"config", "fusions", "poids", "optimiseur"}}
    cles_meta["wise_ft_alpha"] = alpha_retenu
    sauver_checkpoint(export, mod_fin, tok_fin, **cles_meta)

    apres_glouton = mesurer(export, test_rogne, largeur_faisceau=1)
    apres_lm = mesurer(export, test_rogne)
    apres_brut = mesurer(export, test_brut)

    print()
    print(f"Sur tes {len(test_rogne)} phrases de test (rognées) :")
    print(f"   Avant              : WER {avant[0]:.1%} (précision {1 - avant[0]:.1%}) · CER {avant[1]:.1%}")
    print(f"   Après (glouton)    : WER {apres_glouton[0]:.1%} (précision {1 - apres_glouton[0]:.1%}) · CER {apres_glouton[1]:.1%}")
    print(f"   Après (faisceau+LM): WER {apres_lm[0]:.1%} (précision {1 - apres_lm[0]:.1%}) · CER {apres_lm[1]:.1%}")
    print(f"Sur les fichiers bruts : WER {apres_brut[0]:.1%} (précision {1 - apres_brut[0]:.1%}) · CER {apres_brut[1]:.1%}")
    for e, h0, h1 in zip(test_rogne, avant[2], apres_lm[2]):
        print(f"   réf   : {e.texte}\n   avant : {h0}\n   après : {h1}")

    resultats = {
        "phrases_entrainement": len(entrainement_base),
        "minutes_voix": duree_voix_base / 60,
        "wer_avant": avant[0],
        "cer_avant": avant[1],
        "wer_apres_glouton": apres_glouton[0],
        "cer_apres_glouton": apres_glouton[1],
        "wer_apres": apres_lm[0],
        "cer_apres": apres_lm[1],
        "wer_apres_brut": apres_brut[0],
        "cer_apres_brut": apres_brut[1],
        "precision_mots_apres": 1.0 - apres_lm[0],
        "source_retenue": retenu.name,
        "modele": str(export),
    }
    (a.sortie / "resultats.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"Modèle adapté exporté : {export}")
    return resultats


if __name__ == "__main__":
    main()
