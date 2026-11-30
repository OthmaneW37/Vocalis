# Comparer les moteurs avec vos voix

L'objectif est de mesurer les erreurs et la vitesse de Whisper et du modèle maison
sur exactement les mêmes enregistrements français.

## Préparer les moteurs

Installe les dépendances de la démo (`requirements.txt`). Pour l'outil
d'enregistrement, installe aussi `sounddevice` :

```powershell
.venv\Scripts\python -m pip install sounddevice
```

Télécharge le modèle maison, si ce n'est pas déjà fait :

```powershell
.venv\Scripts\python -c "from huggingface_hub import hf_hub_download; hf_hub_download('OthmaneW/vocalis-conformer-ctc-fr', 'modele_maison.pt', local_dir='modeles')"
```

Whisper est téléchargé à sa première utilisation. Les deux moteurs fonctionnent
ensuite localement. Aucun entraînement de zéro n'est nécessaire.

## Enregistrer les phrases

Depuis la racine de Vocalis :

```powershell
.venv\Scripts\python -m outils.enregistrer_voix
```

Lis les huit phrases proposées. L'outil sauvegarde les audios et leur texte de
référence dans `samples/ma_voix/`. Une mesure sur huit phrases sert de première
vérification ; pour tirer des conclusions plus solides, ajoute des phrases variées
et plusieurs locuteurs. Les enregistrements personnels sont ignorés par Git.

Pour séparer les conditions, renomme ce dossier après chaque séance, par exemple
`samples/ma_voix_othmane_calme`, puis relance l'outil pour la séance suivante.
Les dossiers personnels supplémentaires doivent aussi rester hors de Git ; la règle
`samples/ma_voix*/` couvre ces noms.

Prépare au minimum :

| Séance | Locuteur | Conditions |
|---|---|---|
| 1 | Premier membre du binôme | Pièce calme |
| 2 | Premier membre du binôme | Bruit de fond |
| 3 | Second membre du binôme | Pièce calme |
| 4 | Second membre du binôme | Bruit de fond |

Utilise les mêmes phrases, le même micro et une distance comparable. Conserve un
texte de référence qui correspond aux mots réellement prononcés. Ne fais pas
apprendre au modèle les phrases réservées au test : `--adaptation` utilise un
autre ensemble de phrases, séparé de celui de l'évaluation.

## Lancer une comparaison

```powershell
.venv\Scripts\python -m outils.comparer --dossier samples/ma_voix_othmane_calme --condition calme --sortie docs/resultats/othmane_calme
.venv\Scripts\python -m outils.comparer --dossier samples/ma_voix_othmane_bruit --condition bruit --sortie docs/resultats/othmane_bruit
```

Le dossier doit contenir `references.json`, par exemple :

```json
{
  "phrase_01.wav": "Bonjour je teste la reconnaissance vocale",
  "phrase_02.wav": "Demain nous présenterons notre projet"
}
```

Pour utiliser un modèle adapté ou une autre taille de Whisper :

```powershell
.venv\Scripts\python -m outils.comparer --dossier samples/ma_voix --modele "base (74 M)" --checkpoint entrainements/adaptation/run/meilleur.pt --sortie docs/resultats/voix_adaptee
```

Le script exporte les transcriptions et les erreurs par enregistrement dans un
CSV, et leur résumé dans un JSON. Si un moteur échoue, le rapport l'indique et la
commande renvoie un code non nul. Ne compare pas directement les scores globaux
d'un rapport incomplet : les deux moteurs peuvent avoir réussi sur des fichiers
différents.

## Interpréter les mesures

- **WER** = (substitutions + suppressions + insertions) / nombre de mots attendus.
  Le WER global additionne les erreurs et les mots de tout le corpus ; il ne fait
  pas la moyenne des pourcentages des phrases. Plus il est bas, mieux c'est.
- **Temps de calcul** : transcription uniquement, chargement du modèle exclu.
  Whisper inclut sa détection de langue. Les moteurs passent l'un après l'autre
  sur CPU, via Transformers pour Whisper et PyTorch pour le modèle maison.
- **Facteur temps réel** = temps de calcul / durée audio. Une valeur inférieure
  à 1 signifie que le traitement prend moins de temps que l'enregistrement.
- Compare les temps sur le même ordinateur, avec la même taille de Whisper et
  peu d'autres applications actives. Répète les mesures avant d'annoncer une vitesse.

Pour la présentation, prépare un tableau : locuteur, condition, nombre de phrases,
WER Whisper, WER maison et facteur temps réel des deux moteurs. Ne reporte aucun
chiffre tant que les mesures correspondantes n'ont pas été exécutées.
