"""Mise en forme locale de la dictée, indépendante des moteurs de reconnaissance."""

import re
import unicodedata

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


def appliquer_corrections(texte: str, corrections: dict[str, str]) -> str:
    """Mots entiers, phrases les plus longues en premier, un seul remplacement.

    Les valeurs ne sont jamais réinterprétées : A→B et B→C ne transforment pas A
    en C et les cycles ne bouclent pas. Les majuscules de la valeur sont conservées.
    """
    if not corrections:
        return texte
    correspondances = {unicodedata.normalize('NFC', k).strip().casefold(): v
                       for k, v in corrections.items() if k.strip()}
    if not correspondances:
        return texte
    choix = sorted(correspondances, key=len, reverse=True)
    motif = re.compile(r'(?<!\w)(' + '|'.join(re.escape(k) for k in choix) + r')(?!\w)', re.IGNORECASE)
    return motif.sub(lambda m: correspondances.get(m.group().casefold(), m.group()), unicodedata.normalize('NFC', texte))


def traiter_texte(texte: str, *, commandes=False, corrections=None) -> str:
    if commandes:
        texte = interpreter_commandes(texte)
    return appliquer_corrections(texte, corrections or {})
