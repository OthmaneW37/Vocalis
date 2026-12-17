# Vocalis — dictée vocale pour Windows

Maintiens un raccourci, parle, relâche : le texte s'écrit dans la fenêtre active.
Tout tourne en local, hors ligne.

Vocalis embarque deux moteurs de reconnaissance vocale :

| Moteur | Ce que c'est | Usage |
|---|---|---|
| **Pro** | Whisper (OpenAI) via faster-whisper, sur CPU | dictée de tous les jours |
| **Maison** | un Conformer + CTC écrit et entraîné de zéro dans ce repo (`modele/`) | projet pédagogique, sélectionnable dans l'app une fois entraîné |

Le projet est né comme démonstration « Projet 25 – Reconnaissance vocale » ; la démo
Gradio et le notebook des 7 étapes sont toujours là (voir plus bas).

## Installation

```bash
py -3.12 -m venv .venv
```
```bash
.venv\Scripts\python -m pip install -r requirements-app.txt
```

Au premier lancement, le modèle Whisper choisi est téléchargé depuis Hugging Face
(`small` ≈ 500 Mo), puis tout fonctionne hors ligne.

## Lancer l'app

```bash
.venv\Scripts\python -m vocalis
```

Ou double-clic sur `lancer.pyw` (sans console). L'icône apparaît dans la zone de
notification ; un clic ouvre la fenêtre.

- **Dicter** : maintiens `Ctrl+Espace`, parle, relâche. Une pastille en bas de l'écran
  montre l'écoute puis la transcription ; le texte est collé là où se trouve le curseur.
- **Dictée** : le spectrogramme de ta voix en direct (80 bandes Mel), puis le texte reconnu.
  Le disque orange démarre et termine une dictée sans le raccourci.
- **Historique** : toutes les dictées, avec recherche par mot-clé, copie en un clic et export texte ou CSV.
- **Fichier audio** : transcrit un fichier déposé ou choisi (wav, mp3, flac, ogg) et l'exporte en `.srt`.
- **Réglages** : raccourci, mode (maintenir / appuyer pour démarrer-arrêter), moteur,
  taille du modèle Whisper, largeur de faisceau CTC du modèle maison, langue, micro,
  collage automatique, démarrage avec Windows.

Les réglages et l'historique sont dans `%APPDATA%\Vocalis`. Le presse-papiers est
restauré après chaque collage.

### Fonctions de dictée et de correction

- [Commandes vocales](docs/commandes_vocales.md) : ponctuation, nouvelle ligne et paragraphe, protection des tournures courantes (*« un point »*, *« une virgule »*) et échappement par *« mot … »* ou *« littéralement … »*.
- [Éditeur de correction](docs/editeur_correction.md) : modifier les segments avant copie ou export SRT, en conservant les horaires.
- [Corrections personnalisées](docs/corrections_personnalisees.md) : dictionnaire local de remplacements pour la dictée et les fichiers.
- [Gestion des modèles](docs/gestion_modeles.md) : état, taille locale, téléchargement en arrière-plan, annulation et suppression des modèles locaux depuis l'application.
- [Aperçu pendant la dictée](docs/dictee_directe.md) : texte provisoire actualisé périodiquement (intervalle et fenêtre configurables), transcription finale à l'arrêt et annulation.
- [Post-correction](docs/post_correction.md) : seconde passe phonétique/Viterbi 100 % maison embarquée dans le modèle, plus option de relecture par LLM local hors-ligne (Ollama) dans l'application.

Ces fonctions sont disponibles dans l'application Windows (`python -m vocalis`), aussi accessibles depuis le menu de la zone de notification.
Par défaut, l'aperçu est réévalué toutes les 2,5 secondes sur les 15 dernières secondes d'audio (réglable dans **Réglages**) ;
il demande davantage de CPU et peut attendre plus longtemps sur une machine lente.
Les résultats de comparaison Gradio restent les transcriptions brutes des moteurs.

## Le modèle maison

Tout est écrit à la main avec les briques de base de PyTorch, sans poids pré-entraînés :

| Fichier | Rôle |
|---|---|
| `modele/tokenizer.py` | tokenizer BPE (sous-mots) |
| `modele/features.py` | spectrogramme log-Mel, banc de filtres Mel recalculé à la main |
| `modele/conformer.py` | encodeur Conformer (attention à positions relatives + convolutions) et tête CTC |
| `modele/langue.py` | modèle de langue 4-grammes sur sous-mots BPE, entraîné sur le corpus |
| `modele/correcteur.py` | seconde passe phonétique et contextuelle (Viterbi) sur les pseudo-mots CTC |
| `modele/decodage.py` | décodage CTC (glouton et recherche en faisceau + fusion LM), WER et CER |
| `modele/donnees.py` | jeu de données, lots par durée, SpecAugment |
| `modele/preparer.py` | téléchargement des données d'entraînement |
| `modele/entrainer.py` | boucle d'entraînement avec reprise et taux différencié par profondeur |
| `modele/adapter.py` | adaptation vocale et tenue au bruit ambiant à partir de quelques minutes d'audio |
| `modele/evaluer.py` | évaluation, comparaison avec Whisper |
| `modele/inference.py` | filtrage basse fréquence, chargement d'un checkpoint et transcription |

```bash
.venv\Scripts\python -m pip install -r requirements-entrainement.txt
```
```bash
.venv\Scripts\python -m modele.preparer --source mls --heures 100 --sortie donnees
```
```bash
.venv\Scripts\python -m modele.entrainer --donnees donnees --sortie entrainements/v1 --taille petit
```
```bash
.venv\Scripts\python -m modele.evaluer --checkpoint entrainements/v1/meilleur.pt --manifeste donnees/test.tsv --comparer-whisper small
```

Pour comparer avec un décodage CTC par faisceau (sans réentraîner le modèle), ajoute `--faisceau 5`.

Les données sont Multilingual LibriSpeech français (livres audio lus, licence CC BY 4.0),
téléchargées en flux : 100 h occupent environ 1,7 Go. Un entraînement interrompu se
reprend avec `--reprendre`.

### Utiliser le modèle entraîné dans l'app

Le modèle entraîné est publié sur Hugging Face :
[OthmaneW/vocalis-conformer-ctc-fr](https://huggingface.co/OthmaneW/vocalis-conformer-ctc-fr).
Pour l'installer, télécharge `modele_maison.pt` dans le dossier `modeles/` du projet :

```bash
.venv\Scripts\python -c "from huggingface_hub import hf_hub_download; hf_hub_download('OthmaneW/vocalis-conformer-ctc-fr', 'modele_maison.pt', local_dir='modeles')"
```

Puis choisis « Modèle maison » dans les réglages. L'app cherche le fichier dans
`%APPDATA%\Vocalis\` puis dans `modeles/` ; s'il est absent, elle se replie sur Whisper
et le dit. Le journal `%APPDATA%\Vocalis\vocalis.log` indique quel moteur est chargé.

### Résultats mesurés

Modèle `petit` (8,4 M de paramètres), entraîné de zéro sur 100 h pendant 40 passages
(99 336 pas, environ 19 h sur une Radeon RX 9060 XT via DirectML). Mesure sur 2 h du jeu
de test de Multilingual LibriSpeech français (485 énoncés jamais vus) :

| Moteur | Erreur sur les mots (WER) | Précision mots (`1 - WER`) | Erreur sur les caractères (CER) |
|---|---|---|---|
| Modèle maison (`petit`, glouton sans LM) | 26,5 % | 73,5 % | 11,2 % |
| Modèle maison (`petit`, moyenne v2 + faisceau LM BPE 4-grammes) | 21,3 % | 78,8 % | 10,0 % |
| Modèle maison adapté (`modele_maison.pt`, faisceau LM BPE 4-grammes) | 22,5 % | 77,6 % | 10,6 % |
| Whisper small | 13,7 % | 86,3 % | 5,7 % |

Le modèle maison transcrit 2 h d'audio en ~2 min sur CPU (`facteur temps réel ≈ 0,017` avec
recherche en faisceau + modèle de langue BPE 4-grammes, `0,006` en glouton), pour un modèle
29 fois plus petit que Whisper small et 6 800 fois moins de données. Sur `samples/exemple_fr.wav`
(voix hors domaine d'entraînement) : **4,8 % de WER** (95,2 % de précision, 0,8 % de CER) ;
sur la version bruitée `samples/exemple_fr_bruit.wav` : **19,0 % de WER** (81,0 % de précision,
contre 54,5 % avant adaptation au bruit). Sur voix réelle au microphone (`samples/ma_voix/`) :
le WER descend de 71,2 % (base) et 55,0 % (1re adaptation) à **38,8 %** (**61,3 % de précision
mots**, **77,8 % de précision caractères**, et **69,5 % de précision mots** sur le jeu de contrôle).
Il ne produit ni majuscules ni ponctuation.

La recette qui a marché (`entrainer_gpu.ps1`) : 3 500 pas d'amorçage sur 400 énoncés vus
en boucle, perte CTC auxiliaire à mi-profondeur, taux d'apprentissage de crête 6e-4,
SpecAugment à partir du pas 8 000. Sans l'amorçage, l'entraînement restait bloqué à
100 % d'erreur. Un entraînement DirectML occupe environ 11,6 Go de mémoire vive : n'en
lancer qu'un à la fois. La taille `moyen` (26,3 M de paramètres) n'a pas été entraînée.
Le journal complet et les résultats bruts sont dans `docs/resultats/`.

## Tests

```bash
.venv\Scripts\python -m pytest tests -q
```

## La démo d'origine (Gradio + notebook)

| Fichier | Rôle |
|---|---|
| `app.py` | application Gradio : Whisper, modèle maison ou comparaison des deux sur le même audio |
| `demo_etapes.ipynb` | notebook qui déroule les 7 étapes signal → texte, avec figures et WER |
| `stt/` | lecture audio, log-Mel, Whisper via Transformers, WER, SRT |
| `samples/` | enregistrements de test + `references.json` |
| `RECHERCHE_Speech_Recognition.md` | dossier de recherche |

```bash
.venv\Scripts\python -m pip install -r requirements.txt
```
```bash
.venv\Scripts\python app.py
```

Puis ouvrir http://127.0.0.1:7860.

### Comparer Whisper et le modèle maison dans Gradio

1. Installe les dépendances de la démo avec `requirements.txt` et télécharge
   `modeles/modele_maison.pt` comme indiqué plus haut. Le moteur maison utilise
   PyTorch, déjà inclus dans les dépendances de cette démo.
2. Lance `python app.py`, puis importe un audio français ou enregistre-toi au micro.
3. Choisis **Comparer les deux**. Le français et la transcription sont imposés,
   car le modèle maison ne reconnaît pas d'autres langues et ne traduit pas.
4. Saisis les mots réellement prononcés dans **Texte attendu** pour calculer le WER.
5. Clique sur **Transcrire / comparer** : les deux transcriptions apparaissent côte
   à côte, avec les erreurs, le temps de calcul, les segments et les sous-titres.
   Le bilan s'affiche sous les résultats et un rapport JSON est téléchargeable.

Les modèles sont chargés à la première demande, puis réutilisés. Le lancement
de l'interface seul ne télécharge aucun modèle. Les temps affichés excluent le
chargement, mais incluent la détection de langue de Whisper. La démo conserve
Whisper via **Transformers**, comme le notebook ; ses temps ne sont pas ceux du
moteur Pro **faster-whisper** de l'application Windows. Les mêmes mots de référence
et la même normalisation sont utilisés pour les deux WER. Le WER peut dépasser
100 % s'il y a beaucoup de mots ajoutés.

Si un moteur échoue, son erreur reste visible et le résultat de l'autre est
conservé. Un modèle maison absent n'est jamais remplacé par Whisper dans cette
comparaison. Sans référence, le WER est laissé vide.

### Mesurer les résultats sur vos voix

Le guide [docs/comparer_les_voix.md](docs/comparer_les_voix.md) décrit un protocole
calme/bruit et les commandes d'enregistrement. Pour comparer un dossier contenant
des audios français et son fichier `references.json` :

```powershell
.venv\Scripts\python -m outils.comparer --dossier samples/ma_voix --condition calme --sortie docs/resultats/voix_calme
```

Deux fichiers sont créés : `voix_calme.json` (détails et résumé) et `voix_calme.csv`
(une ligne par fichier et par moteur, séparateur `;`, encodage UTF-8 avec BOM pour
Excel). Le WER global est calculé en divisant la somme des erreurs par la somme des
mots de référence. Les échecs sont comptés séparément ; un rapport incomplet est
signalé et la commande renvoie un code d'échec. Aucune mesure réelle sur vos voix
n'est fournie tant que vous n'avez pas enregistré et évalué vos propres audios.
