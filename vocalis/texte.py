"""Mise en forme locale de la dictée, indépendante des moteurs de reconnaissance."""

import re

COMMANDES = {
    "nouveau paragraphe": "\n\n",
    "nouvelle ligne": "\n",
    "point d'interrogation": "?",
    "point d'exclamation": "!",
    "point virgule": ";",
    "deux points": ":",
    "virgule": ",",
    "point": ".",
}


def _motif_commande(commande: str) -> str:
    if commande == "point virgule":
        return r"point[- \t]+virgule"
    mots = re.escape(commande).replace(r"\ ", r"[ \t]+")
    return mots.replace("'", "['’]")


_COMMANDES_RE = re.compile(
    r"(?P<avant>[.,;:!?][ \t]*)?(?<!\w)(?P<commande>"
    + "|".join(_motif_commande(c) for c in COMMANDES) + r")(?!\w)[.,;:!?]?",
    re.IGNORECASE,
)


def interpreter_commandes(texte: str) -> str:
    """Interprète des mots entiers, y compris les signes ajoutés par Whisper.

    Ce traitement est volontairement activable : lorsque le mode est actif,
    les mots « point » et « virgule » sont considérés comme des commandes.
    Une commande seule peut produire un retour à la ligne sans aucun autre texte.
    """
    def remplacer(correspondance):
        commande = correspondance.group("commande").lower().replace("’", "'").replace("-", " ")
        commande = re.sub(r"[ \t]+", " ", commande)
        signe = COMMANDES[commande]
        avant = correspondance.group("avant") or ""
        return signe if avant.strip() == signe else avant + signe

    texte = _COMMANDES_RE.sub(remplacer, texte)
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"[ \t]+([,.;:!?])", r"\1", texte)
    texte = re.sub(r"[ \t]*\n[ \t]*", "\n", texte)
    return texte.strip(" \t")
