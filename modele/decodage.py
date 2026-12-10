"""Décodage CTC (glouton et recherche en faisceau) et taux d'erreur."""

import math

import numpy as np

from .tokenizer import normaliser_texte

_MOINS_INF = -math.inf


def _logaddexp(a: float, b: float) -> float:
    if a == _MOINS_INF:
        return b
    if b == _MOINS_INF:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _vers_numpy(tableau) -> np.ndarray:
    if hasattr(tableau, "detach"):
        tableau = tableau.detach().cpu().numpy()
    return np.asarray(tableau, dtype=np.float64)


def reduire_ctc(ids) -> list[int]:
    """Règle de la CTC : fusionner les répétitions, puis retirer le blanc (id 0)."""
    sortie, precedent = [], None
    for i in ids:
        i = int(i)
        if i != precedent and i != 0:
            sortie.append(i)
        precedent = i
    return sortie


def decoder_glouton(log_probas, longueurs, tokenizer) -> list[str]:
    """log_probas [B, T, vocab] → un texte par énoncé (meilleur symbole à chaque trame)."""
    meilleurs = log_probas.argmax(dim=-1) if hasattr(log_probas, "dim") else np.asarray(log_probas).argmax(axis=-1)
    return [tokenizer.decoder(reduire_ctc(meilleurs[b, : int(longueurs[b])].tolist()))
            for b in range(meilleurs.shape[0])]


def decoder_faisceau_un(log_probas_2d, largeur: int = 5, top_k: int | None = None) -> list[int]:
    """Prefix beam search CTC sur une séquence [T, vocab] de log-probabilités."""
    if largeur < 1:
        raise ValueError("La largeur du faisceau doit être >= 1.")
    matrice = _vers_numpy(log_probas_2d)
    if matrice.ndim != 2:
        raise ValueError("log_probas_2d doit être de forme [T, vocab].")
    nb_trames, nb_vocab = matrice.shape
    if nb_trames == 0 or nb_vocab == 0:
        return []

    k = nb_vocab if top_k is None else max(1, min(nb_vocab, int(top_k)))
    if top_k is None and nb_vocab > max(largeur * 2, 16):
        k = max(largeur * 2, 16)

    # prefixe -> (log_proba finissant par blanc, log_proba finissant par non-blanc)
    faisceau: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _MOINS_INF)}

    for t in range(nb_trames):
        lp = matrice[t]
        if k < nb_vocab:
            candidats = np.argpartition(lp, -k)[-k:].tolist()
        else:
            candidats = list(range(nb_vocab))
        symboles = [int(s) for s in candidats if int(s) != 0]
        lp_blanc = float(lp[0])

        suivant: dict[tuple[int, ...], tuple[float, float]] = {}
        for prefixe, (pb, pnb) in faisceau.items():
            p_total = _logaddexp(pb, pnb)

            nb_b, nb_nb = suivant.get(prefixe, (_MOINS_INF, _MOINS_INF))
            suivant[prefixe] = (_logaddexp(nb_b, p_total + lp_blanc), nb_nb)

            dernier = prefixe[-1] if prefixe else None
            for s in symboles:
                lp_s = float(lp[s])
                if s == dernier:
                    nb_b, nb_nb = suivant.get(prefixe, (_MOINS_INF, _MOINS_INF))
                    suivant[prefixe] = (nb_b, _logaddexp(nb_nb, pnb + lp_s))
                    if pb > _MOINS_INF:
                        etendu = prefixe + (s,)
                        eb, enb = suivant.get(etendu, (_MOINS_INF, _MOINS_INF))
                        suivant[etendu] = (eb, _logaddexp(enb, pb + lp_s))
                else:
                    etendu = prefixe + (s,)
                    eb, enb = suivant.get(etendu, (_MOINS_INF, _MOINS_INF))
                    suivant[etendu] = (eb, _logaddexp(enb, p_total + lp_s))

        meilleurs = sorted(
            suivant.items(),
            key=lambda item: _logaddexp(item[1][0], item[1][1]),
            reverse=True,
        )[:largeur]
        faisceau = dict(meilleurs)

    meilleur_prefixe = max(faisceau, key=lambda p: _logaddexp(faisceau[p][0], faisceau[p][1]))
    return list(meilleur_prefixe)


def decoder_faisceau(log_probas, longueurs, tokenizer, largeur: int = 5,
                     top_k: int | None = None) -> list[str]:
    """log_probas [B, T, vocab] → un texte par énoncé via prefix beam search CTC."""
    matrice = _vers_numpy(log_probas)
    return [
        tokenizer.decoder(decoder_faisceau_un(matrice[b, : int(longueurs[b])],
                                              largeur=largeur, top_k=top_k))
        for b in range(matrice.shape[0])
    ]


def distance_edition(reference: list, hypothese: list) -> int:
    """Distance de Levenshtein (substitutions + suppressions + insertions)."""
    precedente = list(range(len(hypothese) + 1))
    for i, r in enumerate(reference, 1):
        courante = [i]
        for j, h in enumerate(hypothese, 1):
            courante.append(min(precedente[j] + 1, courante[j - 1] + 1,
                                precedente[j - 1] + (r != h)))
        precedente = courante
    return precedente[-1]


def taux_erreur(references: list[str], hypotheses: list[str], niveau: str = "mot") -> float:
    """WER (niveau="mot") ou CER (niveau="caractere") sur un corpus, après normalisation."""
    erreurs = total = 0
    for reference, hypothese in zip(references, hypotheses):
        r, h = normaliser_texte(reference), normaliser_texte(hypothese)
        r, h = (r.split(), h.split()) if niveau == "mot" else (list(r), list(h))
        erreurs += distance_edition(r, h)
        total += len(r)
    return erreurs / total if total else 0.0
