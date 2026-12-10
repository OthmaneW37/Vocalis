# Télécharger les modèles depuis Vocalis

L’onglet **Modèles** affiche Whisper base, small, large-v3-turbo et le modèle maison,
leur disponibilité et leur taille locale. Sélectionne un modèle absent et clique
sur **Télécharger le modèle sélectionné**. Une connexion est nécessaire pour ce
premier téléchargement. L’application reste utilisable pendant le transfert.

La barre indique la progression du fichier courant. Tu peux cliquer sur **Annuler**
pendant un transfert : le dossier temporaire est nettoyé et aucun modèle partiel n’est
activé. L’installation est validée après réception des fichiers requis. Une erreur de
réseau ou un téléchargement incomplet est affiché ; le bouton redevient disponible pour
réessayer.

Les modèles sont stockés dans le dossier de données de Vocalis. Le bouton **Supprimer
le modèle local** permet de libérer de l’espace disque pour un modèle installé par
l’application. Les anciens modèles du cache Hugging Face et le checkpoint maison dans
`modeles/` restent reconnus, mais ne sont pas supprimés par ce bouton. Le modèle
sélectionné est rechargé après installation, au repos. Les autres modèles deviennent
sélectionnables dans **Réglages**.

Cet onglet gère les modèles de l’application Windows, via faster-whisper.
La démo Gradio utilise son propre cache Whisper via Transformers.

Le moteur maison nécessite aussi PyTorch : si l’environnement de l’application
ne le contient pas, installe-le avec `.venv\Scripts\python -m pip install torch`.
