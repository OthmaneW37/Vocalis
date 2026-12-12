"""Modèle de langue 4-grammes sur sous-mots BPE, écrit sans dépendance externe.

Entraîné uniquement sur les transcriptions d'entraînement (`train.tsv`), il guide
la recherche en faisceau CTC (« shallow fusion ») pour départager les homophones
et corriger les syllabes ambiguës sans pénaliser les mots hors vocabulaire.
"""

from collections import Counter
import math

import numpy as np
import torch

from .tokenizer import TokenizerBPE, normaliser_texte


class ModeleLangueBPE:
    """Modèle 4-grammes interpolé à remise absolue sur les identifiants BPE."""

    def __init__(self, base: int, bos: int, eos: int, total: int,
                 n1: dict[int, int], n2: dict[int, int],
                 n3: dict[int, int], n4: dict[int, int],
                 remise: float = 0.75):
        self.base = int(base)
        self.bos = int(bos)
        self.eos = int(eos)
        self.total = max(1, int(total))
        self.remise = float(remise)
        self.c1 = n1
        self.c2, self.ctx2 = n2, self._indexer_contextes(n2, self.base)
        self.c3, self.ctx3 = n3, self._indexer_contextes(n3, self.base)
        self.c4, self.ctx4 = n4, self._indexer_contextes(n4, self.base)
        self._cache: dict[int, float] = {}

    @staticmethod
    def _indexer_contextes(comptes: dict[int, int], base: int) -> dict[int, tuple[int, int]]:
        totaux: dict[int, int] = {}
        suivants: dict[int, int] = {}
        for code, n in comptes.items():
            ctx = code // base
            totaux[ctx] = totaux.get(ctx, 0) + n
            suivants[ctx] = suivants.get(ctx, 0) + 1
        return {ctx: (totaux[ctx], suivants[ctx]) for ctx in totaux}

    @classmethod
    def entrainer(cls, textes, tokenizer: TokenizerBPE, remise: float = 0.75,
                  min_3gram: int = 2, min_4gram: int = 2) -> "ModeleLangueBPE":
        """Compte les 1..4-grammes BPE sur un corpus de textes bruts."""
        bos = tokenizer.taille
        eos = tokenizer.taille + 1
        base = tokenizer.taille + 2
        b2 = base * base
        b3 = b2 * base

        c1: Counter[int] = Counter()
        c2: Counter[int] = Counter()
        c3: Counter[int] = Counter()
        c4: Counter[int] = Counter()
        total = 0

        for texte in textes:
            ids = tokenizer.encoder(normaliser_texte(texte))
            if not ids:
                continue
            seq = [bos, bos, bos, *ids, eos]
            for i in range(3, len(seq)):
                t = seq[i]
                h3, h2, h1 = seq[i - 1], seq[i - 2], seq[i - 3]
                c1[t] += 1
                total += 1
                c2[h3 * base + t] += 1
                c3[h2 * b2 + h3 * base + t] += 1
                c4[h1 * b3 + h2 * b2 + h3 * base + t] += 1

        n3 = {k: v for k, v in c3.items() if v >= min_3gram}
        n4 = {k: v for k, v in c4.items() if v >= min_4gram}
        return cls(base=base, bos=bos, eos=eos, total=total,
                   n1=dict(c1), n2=dict(c2), n3=n3, n4=n4, remise=remise)

    def log_proba(self, h1: int, h2: int, h3: int, jeton: int) -> float:
        """ln P(jeton | h1, h2, h3) par interpolation des ordres 1 à 4."""
        b = self.base
        k23 = h2 * b + h3
        k123 = h1 * b * b + k23
        cle = k123 * b + jeton
        resultat = self._cache.get(cle)
        if resultat is not None:
            return resultat

        d = self.remise
        p = (self.c1.get(jeton, 0) + 0.5) / (self.total + 0.5 * b)

        st2 = self.ctx2.get(h3)
        if st2 is not None:
            c = self.c2.get(h3 * b + jeton, 0)
            p = (max(c - d, 0.0) + d * st2[1] * p) / st2[0]

        st3 = self.ctx3.get(k23)
        if st3 is not None:
            c = self.c3.get(k23 * b + jeton, 0)
            p = (max(c - d, 0.0) + d * st3[1] * p) / st3[0]

        st4 = self.ctx4.get(k123)
        if st4 is not None:
            c = self.c4.get(cle, 0)
            p = (max(c - d, 0.0) + d * st4[1] * p) / st4[0]

        resultat = math.log(max(p, 1e-12))
        if len(self._cache) < 250_000:
            self._cache[cle] = resultat
        return resultat

    @staticmethod
    def _empaqueter(d: dict[int, int]) -> torch.Tensor:
        if not d:
            return torch.empty((0, 2), dtype=torch.int64)
        tableau = np.fromiter((x for kv in d.items() for x in kv),
                              dtype=np.int64, count=2 * len(d)).reshape(-1, 2)
        return torch.from_numpy(tableau)

    @staticmethod
    def _depaqueter(tenseur: torch.Tensor) -> dict[int, int]:
        if tenseur.numel() == 0:
            return {}
        arr = tenseur.detach().cpu().numpy()
        return dict(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))

    def vers_dict(self) -> dict:
        """Sérialise en types natifs + tenseurs (compatible `weights_only=True`)."""
        return {
            "base": self.base,
            "bos": self.bos,
            "eos": self.eos,
            "total": self.total,
            "remise": self.remise,
            "n1": self._empaqueter(self.c1),
            "n2": self._empaqueter(self.c2),
            "n3": self._empaqueter(self.c3),
            "n4": self._empaqueter(self.c4),
        }

    @classmethod
    def depuis_dict(cls, donnees: dict) -> "ModeleLangueBPE":
        return cls(
            base=int(donnees["base"]),
            bos=int(donnees["bos"]),
            eos=int(donnees["eos"]),
            total=int(donnees["total"]),
            remise=float(donnees.get("remise", 0.75)),
            n1=cls._depaqueter(donnees["n1"]),
            n2=cls._depaqueter(donnees["n2"]),
            n3=cls._depaqueter(donnees["n3"]),
            n4=cls._depaqueter(donnees["n4"]),
        )
