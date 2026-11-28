"""Enregistre ta voix sur des phrases connues, pour mesurer les moteurs sur ta voix.

    .venv\\Scripts\\python outils\\enregistrer_voix.py

Pour chaque phrase : Entrée pour commencer à parler, Entrée pour arrêter.
Les fichiers vont dans samples/ma_voix/ avec leurs textes dans references.json.
"""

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
PHRASES = [
    "Bonjour, je teste la dictée vocale de mon application.",
    "Le modèle transforme ma voix en texte sans connexion internet.",
    "Demain matin, je dois envoyer le rapport à mon professeur.",
    "Il fait beau aujourd'hui, nous irons nous promener au parc.",
    "La reconnaissance vocale utilise un réseau de neurones entraîné sur cent heures d'audio.",
    "Peux-tu m'appeler ce soir après le travail ?",
    "J'ai acheté du pain, du lait et des pommes au marché.",
    "Ce projet a été entièrement conçu et entraîné par moi-même.",
]


def main() -> None:
    dossier = RACINE / "samples" / "ma_voix"
    dossier.mkdir(parents=True, exist_ok=True)
    references = {}
    print("\nLis chaque phrase à voix normale, comme pour une vraie dictée.\n")

    # 3 secondes de silence d'abord : elles mesurent le bruit de fond de ta pièce.
    input("Silence d'abord : appuie sur Entrée puis ne dis rien pendant 3 secondes…")
    enregistreur = Enregistreur()
    enregistreur.demarrer()
    threading.Event().wait(3)
    silence = enregistreur.arreter()
    sf.write(dossier / "silence.wav", silence, SR)
    bruit = float(np.sqrt((silence ** 2).mean())) if len(silence) else 0.0
    print(f"   bruit de fond : {bruit:.5f}\n")

    for i, phrase in enumerate(PHRASES, 1):
        print(f"[{i}/{len(PHRASES)}]  « {phrase} »")
        input("   Entrée pour commencer à parler…")
        enregistreur.demarrer()
        input("   … parle, puis Entrée pour arrêter.")
        audio = enregistreur.arreter()
        nom = f"phrase_{i:02d}.wav"
        sf.write(dossier / nom, audio, SR)
        references[nom] = phrase
        voix = float(np.sqrt((audio ** 2).mean())) if len(audio) else 0.0
        print(f"   enregistré : {len(audio) / SR:.1f} s, volume {voix:.4f}\n")

    (dossier / "references.json").write_text(
        json.dumps(references, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Terminé : {len(references)} phrases dans {dossier}")


if __name__ == "__main__":
    main()
