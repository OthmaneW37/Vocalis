# Post-correction après reconnaissance vocale

Vocalis propose deux niveaux complémentaires de post-correction après le décodage
acoustique, tout en restant 100 % local et hors ligne.

## 1. Seconde passe phonétique & Viterbi (100 % maison)

Implémentée dans `modele/correcteur.py` et embarquée directement dans
`modeles/modele_maison.pt`, cette seconde passe est entraînée uniquement sur les
textes d'apprentissage (sans aucun modèle externe pré-entraîné) :

- **Signature phonétique française** écrite à la main (nasales, digrammes, finales
  muettes, homophones grammaticaux courants comme *« la voir en texte » → « la voix en texte »*).
- **Treillis de Viterbi bigrammes** : répare uniquement les pseudo-mots hors lexique
  produits par la CTC (ex. *« internette » → « internet »*, *« molusques » → « mollusques »*)
  sans altérer les mots français déjà valides.
- **Transparence scientifique** : dans `modele/evaluer.py`, l'option `--sans-correcteur`
  permet de mesurer le score acoustique brut séparément.

## 2. Relecture optionnelle par LLM local hors-ligne (Ollama)

Dans l'application Windows (`python -m vocalis`), l'onglet **Réglages** propose une
case **Relecture après dictée par LLM local (Ollama)** :

1. Après la transcription acoustique finale, le texte est relu localement via le serveur
   [Ollama](https://ollama.com) sur `http://127.0.0.1:11434` (par défaut avec
   `qwen2.5:1.5b`, ou tout autre modèle léger installé localement comme `llama3.2:1b`).
2. La consigne système restaure la ponctuation, les majuscules, les accords et les
   homophones selon le sens de la phrase, sans jamais répondre au texte dicté.
3. **Sécurité et fiabilité** :
   - seuls les appels vers `127.0.0.1` / `localhost` sont autorisés (aucune donnée n'est envoyée sur Internet) ;
   - un garde-fou rejette automatiquement toute sortie vide ou aberrante ;
   - les corrections personnalisées de l'utilisateur restent prioritaires après la relecture ;
   - si Ollama n'est pas lancé, la dictée brute est conservée sans blocage.

Pour installer un modèle léger localement avec Ollama :

```powershell
ollama pull qwen2.5:1.5b
```

Les mesures comparatives de Gradio (`app.py`) et de `outils/comparer.py` n'activent
jamais cette relecture LLM afin de comparer équitablement les moteurs bruts.
