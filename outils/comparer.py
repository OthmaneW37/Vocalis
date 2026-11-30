"""Comparer les moteurs sur un dossier de voix françaises, avec export JSON/CSV.

    python -m outils.comparer --dossier samples/ma_voix --condition calme

Le dossier contient les audios et references.json : {"phrase.wav": "texte attendu"}.
Le WER global est pondéré par le nombre de mots, et non moyenné par phrase.
"""

import argparse
import csv
import json
from pathlib import Path

from stt.audio import charger_audio
from stt.comparaison import Mesure, checkpoint_maison, comparer
from stt.evaluate import normaliser
from stt.parametres import MODELE_DEFAUT, MODELES


def lire_references(dossier: Path) -> dict[str, str]:
    fichier = dossier / "references.json"
    references = json.loads(fichier.read_text(encoding="utf-8-sig"))
    if not isinstance(references, dict) or not references:
        raise ValueError("references.json doit associer des fichiers audio à leurs textes attendus.")
    for nom, texte in references.items():
        if not isinstance(nom, str) or not isinstance(texte, str) or not normaliser(texte):
            raise ValueError("Chaque référence doit contenir un nom de fichier et un texte non vide.")
        audio = (dossier / nom).resolve()
        if not audio.is_relative_to(dossier.resolve()):
            raise ValueError(f"Le fichier sort du dossier d'enregistrements : {nom}")
        if not audio.is_file():
            raise FileNotFoundError(f"Audio absent : {audio}")
    return references


def comparer_dossier(dossier: Path, nom_modele=MODELE_DEFAUT,
                    checkpoint=None, condition="calme") -> dict:
    references = lire_references(dossier)
    checkpoint = checkpoint_maison(checkpoint)     # pas de comparaison sans modèle maison
    enregistrements, resume = [], {}
    noms = [f"Whisper {nom_modele}", "Modèle maison"]
    for nom, reference in references.items():
        try:
            audio = charger_audio(str(dossier / nom))
            mesures = comparer(audio, nom_modele=nom_modele, langue="fr",
                               reference=reference, checkpoint=checkpoint)
        except Exception as e:
            mesures = [Mesure(moteur, erreur=str(e) or type(e).__name__) for moteur in noms]
        enregistrements.append({"fichier": nom, "reference": reference,
                                 "mesures": [m.vers_dict() for m in mesures]})
        for m in mesures:
            total = resume.setdefault(m.moteur, {
                "enregistrements_reussis": 0, "enregistrements_en_echec": 0,
                "substitutions": 0, "suppressions": 0, "insertions": 0,
                "mots_reference": 0, "duree_audio": 0.0, "temps_calcul": 0.0,
            })
            if m.erreur:
                total["enregistrements_en_echec"] += 1
                continue
            total["enregistrements_reussis"] += 1
            for cle in ("substitutions", "suppressions", "insertions", "mots_reference"):
                total[cle] += m.score[cle]
            total["duree_audio"] += m.resultat.duree_audio
            total["temps_calcul"] += m.resultat.temps_calcul
    for total in resume.values():
        n = total["mots_reference"]
        total["wer"] = ((total["substitutions"] + total["suppressions"] + total["insertions"]) / n
                        if n else None)
        total["facteur_temps_reel"] = (total["temps_calcul"] / total["duree_audio"]
                                      if total["duree_audio"] else None)
    complet = all(t["enregistrements_en_echec"] == 0 for t in resume.values())
    return {"langue": "fr", "condition": condition, "modele_whisper": nom_modele,
            "checkpoint_maison": str(checkpoint), "temps_exclut_chargement": True,
            "comparaison_complete": complet, "nombre_enregistrements": len(references),
            "resume": resume, "enregistrements": enregistrements}


def exporter(rapport: dict, sortie: Path) -> tuple[Path, Path]:
    sortie.parent.mkdir(parents=True, exist_ok=True)
    chemin_json = Path(str(sortie) + ".json")
    chemin_csv = Path(str(sortie) + ".csv")
    chemin_json.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    colonnes = ["fichier", "condition", "moteur", "reference", "transcription",
                "duree_audio", "temps_calcul", "facteur_temps_reel", "wer",
                "substitutions", "suppressions", "insertions", "mots_reference", "erreur"]
    with chemin_csv.open("w", encoding="utf-8-sig", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        csv_writer.writeheader()
        for entree in rapport["enregistrements"]:
            for m in entree["mesures"]:
                resultat = m["resultat"] or {}
                duree, temps = resultat.get("duree_audio"), resultat.get("temps_calcul")
                ligne = {"fichier": entree["fichier"], "condition": rapport["condition"],
                         "moteur": m["moteur"], "reference": entree["reference"],
                         "transcription": resultat.get("texte", ""),
                         "duree_audio": duree, "temps_calcul": temps,
                         "facteur_temps_reel": temps / duree if duree else None,
                         "erreur": m["erreur"]}
                ligne.update(m["score"] or {})
                csv_writer.writerow(ligne)
    return chemin_json, chemin_csv


def main(arguments=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dossier", type=Path, default=Path("samples/ma_voix"))
    p.add_argument("--modele", choices=list(MODELES), default=MODELE_DEFAUT)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--condition", default="calme", help="ex. calme, bruit, autre_micro")
    p.add_argument("--sortie", type=Path, default=Path("docs/resultats/comparaison_voix"),
                   help="préfixe des fichiers .json et .csv")
    a = p.parse_args(arguments)
    try:
        rapport = comparer_dossier(a.dossier, a.modele, a.checkpoint, a.condition)
        fichiers = exporter(rapport, a.sortie)
    except (OSError, ValueError) as e:
        p.exit(2, f"Impossible de comparer : {e}\n")
    for nom, total in rapport["resume"].items():
        score = f"{total['wer']:.1%}" if total["wer"] is not None else "non mesuré"
        print(f"{nom} : WER {score} · {total['enregistrements_reussis']} réussi(s), "
              f"{total['enregistrements_en_echec']} échec(s)")
    print("Résultats : " + " et ".join(str(f) for f in fichiers))
    if not rapport["comparaison_complete"]:
        print("Comparaison incomplète : consulte les erreurs avant de comparer les scores.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
