"""Enregistre ta voix sur des phrases connues.

    .venv\\Scripts\\python outils\\enregistrer_voix.py               (8 phrases de test)
    .venv\\Scripts\\python outils\\enregistrer_voix.py --adaptation  (100 phrases pour adapter le modèle)

Pour chaque phrase : Entrée pour commencer à parler, Entrée pour arrêter.
« r » puis Entrée refait la phrase précédente ; « q » puis Entrée arrête. On peut
reprendre plus tard : les phrases déjà enregistrées sont sautées.

Les 8 phrases de test (samples/ma_voix/) ne servent jamais à l'entraînement : elles
mesurent le modèle. Les phrases d'adaptation vont dans samples/ma_voix/adaptation/.
"""

import argparse
import json
import sys
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from vocalis.micro import Enregistreur  # noqa: E402  (même capture que l'app)

SR = 16000
PHRASES_TEST = [
    "Bonjour, je teste la dictée vocale de mon application.",
    "Le modèle transforme ma voix en texte sans connexion internet.",
    "Demain matin, je dois envoyer le rapport à mon professeur.",
    "Il fait beau aujourd'hui, nous irons nous promener au parc.",
    "La reconnaissance vocale utilise un réseau de neurones entraîné sur cent heures d'audio.",
    "Peux-tu m'appeler ce soir après le travail ?",
    "J'ai acheté du pain, du lait et des pommes au marché.",
    "Ce projet a été entièrement conçu et entraîné par moi-même.",
]


def volume(audio: np.ndarray) -> float:
    return float(np.sqrt((audio ** 2).mean())) if len(audio) else 0.0


def main() -> None:
    options = argparse.ArgumentParser(description="Enregistre ta voix sur des phrases connues.")
    options.add_argument("--adaptation", action="store_true",
                         help="enregistrer les 100 phrases qui servent à adapter le modèle")
    adaptation = options.parse_args().adaptation

    dossier = RACINE / "samples" / "ma_voix"
    if adaptation:
        dossier = dossier / "adaptation"
        fichier_phrases = RACINE / "outils" / "phrases_adaptation.txt"
        phrases = [ligne.strip() for ligne in fichier_phrases.read_text(encoding="utf-8")
                   .splitlines() if ligne.strip()]
    else:
        phrases = PHRASES_TEST
    dossier.mkdir(parents=True, exist_ok=True)
    fichier_refs = dossier / "references.json"
    references = (json.loads(fichier_refs.read_text(encoding="utf-8"))
                  if fichier_refs.exists() else {})

    def nom_fichier(i: int) -> str:
        return f"phrase_{i + 1:03d}.wav" if adaptation else f"phrase_{i + 1:02d}.wav"

    enregistreur = Enregistreur()
    print()
    print("Lis chaque phrase à voix normale, comme pour une vraie dictée.")
    print("r + Entrée : refaire la phrase précédente · q + Entrée : arrêter et reprendre plus tard")
    print()

    if not adaptation and not (dossier / "silence.wav").exists():
        # 3 secondes de silence : elles mesurent le bruit de fond de la pièce.
        input("Silence d'abord : appuie sur Entrée puis ne dis rien pendant 3 secondes…")
        enregistreur.demarrer()
        threading.Event().wait(3)
        silence = enregistreur.arreter()
        sf.write(dossier / "silence.wav", silence, SR)
        print(f"   bruit de fond : {volume(silence):.5f}")
        print()

    i = 0
    while i < len(phrases):
        nom = nom_fichier(i)
        if nom in references:
            i += 1
            continue
        print(f"[{i + 1}/{len(phrases)}]  « {phrases[i]} »")
        choix = input("   Entrée pour commencer à parler (r = refaire la précédente, q = arrêter)… ")
        choix = choix.strip().lower()
        if choix == "q":
            break
        if choix == "r" and i > 0:
            references.pop(nom_fichier(i - 1), None)
            i -= 1
            continue
        enregistreur.demarrer()
        input("   … parle, puis Entrée pour arrêter.")
        audio = enregistreur.arreter()
        sf.write(dossier / nom, audio, SR)
        references[nom] = phrases[i]
        fichier_refs.write_text(json.dumps(references, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"   enregistré : {len(audio) / SR:.1f} s, volume {volume(audio):.4f}")
        print()
        i += 1

    print(f"{len(references)} phrase(s) enregistrée(s) sur {len(phrases)} dans {dossier}")


if __name__ == "__main__":
    main()
