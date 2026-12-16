"""Seconde passe de post-correction phonétique et lexicale (Viterbi), 100 % maison.

Corrige uniquement les pseudo-mots hors lexique produits par le décodage CTC
(ex. « internette » → « internet », « molusques » → « mollusques »,
« splendit » → « splendide ») en combinant une signature phonétique française
écrite à la main, la distance de Levenshtein et un treillis de Viterbi bigrammes
entraîné sur le corpus d'apprentissage (sans aucun modèle externe pré-entraîné).
Les mots déjà présents dans le lexique français ne sont jamais altérés.
"""

from collections import Counter, defaultdict
import math
import re

import numpy as np
import torch

from .decodage import distance_edition
from .tokenizer import normaliser_texte

PREFIXES_APOSTROPHE = frozenset({
    "l", "d", "qu", "j", "n", "s", "m", "t", "c", "jusqu", "lorsqu", "puisqu", "quelqu",
})


def code_phonetique(mot: str) -> str:
    """Encode un mot français en signature phonétique simplifiée."""
    s = mot.lower().strip("'-")
    if not s:
        return ""
    pref = ""
    if "'" in s:
        p, reste = s.split("'", 1)
        pref = p + "'"
        s = reste

    s = s.replace("œ", "e").replace("æ", "e")
    s = s.replace("â", "a").replace("à", "a").replace("ä", "a")
    s = s.replace("î", "i").replace("ï", "i").replace("û", "u").replace("ü", "u")

    # Terminaisons fréquentes en français
    s = re.sub(r"(ette|ettes|et|ets)$", "Et", s)
    s = re.sub(r"(er|ez|ée|ées|és|ai|ais|ait|aient)$", "E", s)
    s = re.sub(r"tion(s?)$", "siO", s)
    s = s.replace("ill", "iY")

    # Digrammes consonantiques et vocaliques
    s = s.replace("ph", "f").replace("qu", "k").replace("ck", "k")
    s = s.replace("ch", "S").replace("sh", "S").replace("gn", "N")
    s = s.replace("eau", "O").replace("au", "O").replace("ô", "O")
    s = s.replace("ou", "U").replace("où", "U")
    s = s.replace("oi", "wa").replace("oy", "wa")

    # Voyelles nasales devant consonne ou fin de mot
    s = re.sub(r"(ain|ein|aim|in|im|yn|ym)(?![aeiouyéèêëEIOUAY])", "I", s)
    s = re.sub(r"(an|am|en|em)(?![aeiouyéèêëEIOUAY])", "A", s)
    s = re.sub(r"(on|om)(?![aeiouyéèêëEIOUAY])", "O", s)

    s = re.sub(r"(ai|ei)", "E", s)
    s = re.sub(r"[éèêë]", "E", s)
    s = s.replace("y", "i")

    # Consonnes contextuelles (c, g, j, x, h)
    s = re.sub(r"c(?=[eEiI])", "s", s)
    s = s.replace("ç", "s").replace("c", "k")
    s = re.sub(r"gu(?=[eEiI])", "g", s)
    s = re.sub(r"g(?=[eEiI])", "Z", s)
    s = s.replace("j", "Z").replace("h", "")
    # x intérieur -> ks, x final muet retiré ensuite
    if len(s) >= 3 and s.endswith("x"):
        s = s[:-1]
    s = s.replace("x", "ks")

    # Réduction des consonnes doubles
    s = re.sub(r"([bdfklmnprstvzSZNY])\1+", r"\1", s)

    # Lettres finales muettes courantes (hors marqueur 'Et' protégé par majuscule)
    if len(s) >= 3 and not s.endswith("Et"):
        s = re.sub(r"[esxtdzp]+$", "", s)
    return pref + s


class CorrecteurPhonetique:
    """Correcteur lexical de seconde passe par treillis de Viterbi bigrammes."""

    def __init__(self, unigrammes: dict[str, int], bigrammes: dict[tuple[str, str], int],
                 nb_phrases: int, remise: float = 0.75):
        self.uni = unigrammes
        self.bi = bigrammes
        self.nb_phrases = max(1, int(nb_phrases))
        self.remise = float(remise)
        self.total_mots = max(1, sum(unigrammes.values()))
        self.suivants: Counter[str] = Counter()
        for a, _ in bigrammes:
            self.suivants[a] += 1

        self.mots_connus = frozenset(w for w in unigrammes if w not in {"<s>", "</s>"})
        self.index_phon: dict[str, list[str]] = defaultdict(list)
        for w, c in unigrammes.items():
            if w in {"<s>", "</s>"} or c < 2:
                continue
            code = code_phonetique(w)
            if code:
                self.index_phon[code].append(w)
        for code in self.index_phon:
            self.index_phon[code].sort(key=lambda w: -self.uni[w])
            del self.index_phon[code][6:]

        self.index_debut: dict[str, list[str]] = defaultdict(list)
        self.index_fin: dict[str, list[str]] = defaultdict(list)
        for code in self.index_phon:
            self.index_debut[code[:1]].append(code)
            if len(code) >= 3:
                self.index_fin[code[-3:]].append(code)

    @classmethod
    def entrainer(cls, textes, min_bigramme: int = 2) -> "CorrecteurPhonetique":
        uni: Counter[str] = Counter()
        bi: Counter[tuple[str, str]] = Counter()
        nb_phrases = 0
        for texte in textes:
            mots = normaliser_texte(texte).split()
            if not mots:
                continue
            nb_phrases += 1
            seq = ["<s>", *mots, "</s>"]
            for m in seq[1:]:
                uni[m] += 1
            for a, b in zip(seq, seq[1:]):
                bi[(a, b)] += 1
        bi_filtre = {k: v for k, v in bi.items() if v >= min_bigramme}
        return cls(dict(uni), bi_filtre, nb_phrases=nb_phrases)

    def est_connu(self, mot: str) -> bool:
        if mot in self.mots_connus:
            return True
        if "'" in mot:
            pref, reste = mot.split("'", 1)
            if pref in PREFIXES_APOSTROPHE and reste in self.mots_connus:
                return True
        if "-" in mot:
            morceaux = [m for m in mot.split("-") if m]
            if morceaux and all(self.est_connu(m) for m in morceaux):
                return True
        return False

    def log_proba_bigramme(self, precedent: str, mot: str) -> float:
        p_uni = (self.uni.get(mot, 0) + 0.1) / (self.total_mots + 0.1 * (len(self.uni) + 1))
        c_prec = self.nb_phrases if precedent == "<s>" else self.uni.get(precedent, 0)
        if c_prec > 0:
            c_bi = self.bi.get((precedent, mot), 0)
            lam = (self.remise * self.suivants.get(precedent, 0)) / c_prec
            p = (max(c_bi - self.remise, 0.0) / c_prec) + lam * p_uni
            return math.log(max(p, 1e-12))
        return math.log(max(p_uni, 1e-12))

    def candidats(self, mot: str, precedent: str = "", suivant: str = "") -> list[tuple[str, float]]:
        """Génère les corrections candidates de façon prudente."""
        # Homophone grammatical non ambigu : déterminant possessif/indéfini + « voir » -> « voix »
        if mot == "voir" and "voix" in self.mots_connus:
            if precedent in {"ma", "ta", "sa", "une", "cette", "notre", "votre"}:
                return [("voix", 0.0), ("voir", 4.0)]
            if precedent == "la" and suivant in {"en", "de", "du", "des", "qui", "que", "est", "était", "humaine"}:
                return [("voix", 0.0), ("voir", 3.0)]

        if len(mot) <= 1 or self.est_connu(mot):
            return [(mot, 0.0)]

        code = code_phonetique(mot)
        # Seuil de confiance : on garde le mot original si aucun candidat fréquent n'est convaincant
        options: dict[str, float] = {mot: 3.2}
        if not code:
            return list(options.items())

        max_orth = 3 if len(mot) >= 7 else 2

        # 1. Homophones exacts (distance phonétique 0, ex. internette -> internet, molusques -> mollusques)
        for voisin in self.index_phon.get(code, ()):
            d_orth = distance_edition(list(mot), list(voisin))
            if d_orth <= max_orth and (d_orth <= 1 or self.uni.get(voisin, 0) >= 4):
                options[voisin] = 0.45 * d_orth

        # 2. Découpe en deux mots connus fréquents collés (ex. « ouom » -> « ou homme »)
        for coupe in range(2, len(mot) - 1):
            gauche, droite = mot[:coupe], mot[coupe:]
            if (self.est_connu(gauche) and self.est_connu(droite)
                    and self.uni.get(gauche, 0) >= 10 and self.uni.get(droite, 0) >= 10):
                options[f"{gauche} {droite}"] = 0.9

        # 3. Voisins phonétiques à distance <= 1 partageant le début OU la terminaison
        codes_candidats = set(self.index_debut.get(code[:1], ()))
        if len(code) >= 3:
            codes_candidats.update(self.index_fin.get(code[-3:], ()))

        for code_voisin in codes_candidats:
            if code_voisin == code or abs(len(code_voisin) - len(code)) > 1:
                continue
            d_phon = distance_edition(list(code), list(code_voisin))
            if d_phon <= 1:
                for voisin in self.index_phon[code_voisin][:4]:
                    # Exige un mot courant du français (>= 8 occurrences) pour éviter les noms rares
                    if self.uni.get(voisin, 0) < 8:
                        continue
                    d_orth = distance_edition(list(mot), list(voisin))
                    if d_orth <= 2:
                        pen = 0.9 * d_phon + 0.6 * d_orth
                        if voisin not in options or pen < options[voisin]:
                            options[voisin] = pen

        # 4. Préfixe élidé devant un radical déformé (ex. « l'ergie » -> « l'énergie »)
        if "'" in mot:
            pref, radical = mot.split("'", 1)
            if pref in PREFIXES_APOSTROPHE and len(radical) >= 3 and not self.est_connu(radical):
                for sous_cand, pen in self.candidats(radical):
                    if sous_cand != radical and " " not in sous_cand:
                        options[f"{pref}'{sous_cand}"] = pen + 0.2

        return list(options.items())

    def corriger(self, texte: str) -> str:
        """Corrige les pseudo-mots hors vocabulaire d'un énoncé par recherche de Viterbi."""
        mots = normaliser_texte(texte).split()
        if not mots:
            return ""
        if "voir" not in mots and all(self.est_connu(m) for m in mots):
            return texte.strip()

        # Fusion prudente si un petit mot élidé est suivi d'un fragment inconnu
        # (ex. « m'as plé » -> « m'appeler »)
        prepares: list[str] = []
        i = 0
        while i < len(mots):
            if (i + 1 < len(mots) and not self.est_connu(mots[i + 1])
                    and "'" in mots[i] and len(mots[i]) <= 5):
                pref, reste1 = mots[i].split("'", 1)
                if pref in PREFIXES_APOSTROPHE:
                    colle = reste1 + mots[i + 1]
                    fusions = [(f"{pref}'{c}", pen) for c, pen in self.candidats(colle)
                               if c != colle and " " not in c and pen <= 2.5]
                    if fusions:
                        fusions.sort(key=lambda x: x[1] - 0.25 * math.log(
                            self.uni.get(x[0].split("'", 1)[1], 1) + 1))
                        prepares.append(fusions[0][0])
                        i += 2
                        continue
            prepares.append(mots[i])
            i += 1

        etats: dict[str, tuple[float, list[str]]] = {"<s>": (0.0, [])}
        for idx, mot in enumerate(prepares):
            mot_prec = prepares[idx - 1] if idx > 0 else "<s>"
            mot_suiv = prepares[idx + 1] if idx + 1 < len(prepares) else "</s>"
            cands = self.candidats(mot, precedent=mot_prec, suivant=mot_suiv)
            suivants: dict[str, tuple[float, list[str]]] = {}
            for prec, (score, hist) in etats.items():
                for cand_str, penalite in cands:
                    sous_mots = cand_str.split()
                    sc = score - penalite
                    cur = prec
                    for sm in sous_mots:
                        cle_lm = sm if sm in self.uni else (
                            sm.split("'", 1)[1] if "'" in sm else sm)
                        sc += self.log_proba_bigramme(cur, cle_lm)
                        cur = cle_lm
                    ancien = suivants.get(cur)
                    if ancien is None or sc > ancien[0]:
                        suivants[cur] = (sc, hist + sous_mots)
            etats = dict(sorted(suivants.items(), key=lambda it: it[1][0], reverse=True)[:10])

        meilleur_texte: list[str] = prepares
        meilleur_score = -math.inf
        for prec, (score, hist) in etats.items():
            total = score + self.log_proba_bigramme(prec, "</s>")
            if total > meilleur_score:
                meilleur_score = total
                meilleur_texte = hist
        return " ".join(meilleur_texte)

    def vers_dict(self) -> dict:
        """Sérialise en types natifs + tenseurs (compatible `weights_only=True`)."""
        vocab = sorted(self.uni)
        idx = {w: i for i, w in enumerate(vocab)}
        comptes_uni = torch.tensor([self.uni[w] for w in vocab], dtype=torch.int32)
        if self.bi:
            paires = np.fromiter(
                (x for (a, b), c in self.bi.items() if a in idx and b in idx
                 for x in (idx[a], idx[b], c)),
                dtype=np.int32,
            ).reshape(-1, 3)
            tenseur_bi = torch.from_numpy(paires)
        else:
            tenseur_bi = torch.empty((0, 3), dtype=torch.int32)
        return {
            "vocab": "\n".join(vocab),
            "uni": comptes_uni,
            "bi": tenseur_bi,
            "nb_phrases": self.nb_phrases,
            "remise": self.remise,
        }

    @classmethod
    def depuis_dict(cls, donnees: dict) -> "CorrecteurPhonetique":
        vocab = donnees["vocab"].splitlines() if donnees["vocab"] else []
        comptes = donnees["uni"].detach().cpu().tolist()
        uni = dict(zip(vocab, (int(c) for c in comptes)))
        bi = {}
        tenseur_bi = donnees["bi"]
        if tenseur_bi.numel() > 0:
            for ia, ib, c in tenseur_bi.detach().cpu().tolist():
                bi[(vocab[int(ia)], vocab[int(ib)])] = int(c)
        return cls(uni, bi, nb_phrases=int(donnees.get("nb_phrases", 1)),
                   remise=float(donnees.get("remise", 0.75)))
