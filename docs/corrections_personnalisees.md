# Corrections personnalisées

Dans l’onglet **Corrections**, ajoute une expression reconnue et son remplacement,
par exemple « vocalisse » → « Vocalis », puis enregistre.

Les corrections sont stockées localement avec les réglages. Elles s’appliquent
pendant la dictée, après les commandes vocales. La casse de la source est ignorée,
les mots entiers sont reconnus et le remplacement conserve les majuscules saisies.
Les expressions longues sont prioritaires. Les remplacements ne sont pas récursifs.

Dans **Fichier audio**, clique sur **Appliquer mes corrections** après transcription.
Les horaires des segments sont conservés. La case d’activation permet de désactiver
le dictionnaire sans le supprimer. Une valeur de remplacement vide supprime le mot.

Ces corrections sont un post-traitement ; elles ne réentraînent pas les modèles.
Les comparaisons de WER dans Gradio et l’outil d’évaluation utilisent le texte brut.
