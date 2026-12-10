# Commandes vocales pendant la dictée

Dans l'application Windows (`python -m vocalis`), ouvre **Réglages** et active
**Interpréter les commandes vocales en français**, puis enregistre.

| Expression prononcée | Texte inséré |
|---|---|
| point | `.` |
| virgule | `,` |
| deux points | `:` |
| point virgule | `;` |
| point d'interrogation | `?` |
| point d'exclamation | `!` |
| nouvelle ligne | Un retour à la ligne |
| nouveau paragraphe | Deux retours à la ligne |

Exemple : « Bonjour virgule nouvelle ligne merci point » donne :

```text
Bonjour,
merci.
```

Le traitement est appliqué au texte reconnu en français, avec Whisper comme avec
le modèle maison, avant son ajout à l'historique et son collage. Une commande peut
être dictée seule. Aucun poids de modèle supplémentaire n'est nécessaire.

L'option est désactivée par défaut. Les tournures nominales courantes comme
« un point important », « au point de départ » ou « une virgule » sont conservées
telles quelles au lieu d'être transformées en ponctuation. Pour forcer n'importe
quelle commande à être écrite comme texte, fais-la précéder de **mot** ou
**littéralement** (par exemple « mot point » → `point`, « littéralement nouvelle
ligne » → `nouvelle ligne`). Les commandes sont reconnues comme des mots entiers :
« pointure » reste inchangé. La casse et les apostrophes droites ou courbes sont
acceptées.

Les transcriptions utilisées pour comparer les moteurs dans Gradio ou dans
`outils.comparer` restent brutes afin de conserver des WER comparables.
