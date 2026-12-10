# Aperçu pendant la dictée

Dans **Réglages**, active **Aperçu pendant la dictée**, puis enregistre. Ouvre
**Dictée en direct** et utilise le raccourci habituel, ou **Commencer la dictée**.

Le texte provisoire est actualisé environ toutes les 2,5 secondes, en réévaluant
les 15 dernières secondes d’audio. Il peut donc être corrigé à chaque passage.
C’est un aperçu périodique avec les moteurs existants, pas un moteur qui émet
chaque mot immédiatement. La vitesse dépend du modèle et du CPU.

À l’arrêt, l’intégralité de l’enregistrement est transcrite. Seul ce résultat
final est ajouté à l’historique et collé. Pour une dictée lancée depuis les boutons
de la fenêtre, le résultat est copié dans le presse-papiers afin de pouvoir le
coller dans l’application souhaitée.

Le modèle ne lance qu’un aperçu à la fois. La transcription finale attend la fin
d’un éventuel aperçu en cours. Les fichiers audio et la dictée partagent un verrou
par moteur pour éviter des accès simultanés au même modèle.

**Annuler** empêche tout collage et ignore les résultats tardifs de cette dictée.
Un calcul déjà lancé peut encore se terminer en arrière-plan. L’aperçu ne consomme
pas les blocs audio et ne crée aucune entrée provisoire dans l’historique.

L’option est désactivée par défaut, car elle utilise davantage le CPU. Une erreur
d’aperçu est affichée sans empêcher la transcription finale à l’arrêt.
