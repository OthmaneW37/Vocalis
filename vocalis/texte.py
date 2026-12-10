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

_CONTEXTE_NOMINAL = {
    "point": frozenset({
        "un", "le", "ce", "du", "au", "mon", "ton", "son", "notre", "votre", "leur",
        "chaque", "quel", "aucun", "premier", "dernier", "bon", "mauvais", "gros",
        "petit", "grand",
    }),
    "virgule": frozenset({
        "une", "la", "cette", "ma", "ta", "sa", "chaque", "quelle", "aucune",
    }),
}

AIDE_COMMANDES = (
    "point, virgule, nouvelle ligne, nouveau paragraphe, deux points, "
    "point virgule, point d'interrogation, point d'exclamation. "
    "Les tournures courantes comme « un point » ou « une virgule » restent "
    "inchangées ; dis « mot … » ou « littéralement … » pour forcer un mot."
)


def _motif_commande(commande: str) -> str:
    if commande == "point virgule":
        return r"point[- \t]+virgule"
    mots = re.escape(commande).replace(r"\ ", r"[ \t]+")
    return mots.replace("'", "['’]")


_COMMANDES_RE = re.compile(
    r"(?P<avant>[.,;:!?][ \t]*)?"
    r"(?:(?<!\w)(?P<echappe>mot|littéralement)[ \t]+)?"
    r"(?<!\w)(?P<commande>"
    + "|".join(_motif_commande(c) for c in COMMANDES) + r")(?!\w)"
    r"(?P<apres>[.,;:!?])?",
    re.IGNORECASE,
)


def _mot_precedent(texte: str, debut: int) -> str:
    m = re.search(r"(\w+)[ \t]+$", texte[:debut])
    return m.group(1).casefold() if m else ""


def interpreter_commandes(texte: str) -> str:
    """Interprète des mots entiers, y compris les signes ajoutés par Whisper.

    Évite les faux déclenchements courants (« un point », « une virgule »…) et
    permet de dicter une commande littéralement avec « mot <commande> » ou
    « littéralement <commande> ».
    """
    def remplacer(correspondance):
        avant = correspondance.group("avant") or ""
        apres = correspondance.group("apres") or ""
        brut = correspondance.group("commande")
        if correspondance.group("echappe"):
            return avant + brut + apres
        commande = brut.lower().replace("’", "'").replace("-", " ")
        commande = re.sub(r"[ \t]+", " ", commande)
        if not avant and commande in _CONTEXTE_NOMINAL:
            if _mot_precedent(texte, correspondance.start()) in _CONTEXTE_NOMINAL[commande]:
                return brut + apres
        signe = COMMANDES[commande]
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
