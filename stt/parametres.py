"""Choix Whisper partagés, sans charger PyTorch ou Transformers."""

MODELES = {
    "tiny (39 M)": "openai/whisper-tiny",
    "base (74 M)": "openai/whisper-base",
    "small (244 M)": "openai/whisper-small",
}
MODELE_DEFAUT = "small (244 M)"

NOMS_LANGUES = {"fr": "français", "en": "anglais", "ar": "arabe", "es": "espagnol",
                "de": "allemand", "it": "italien", "pt": "portugais", "nl": "néerlandais",
                "ja": "japonais", "zh": "chinois", "ru": "russe", "la": "latin",
                "br": "breton", "cy": "gallois", "ca": "catalan", "tr": "turc"}
