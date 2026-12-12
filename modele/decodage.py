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


def decoder_faisceau_un(log_probas_2d, largeur: int = 5, top_k: int | None = None,
                        modele_langue=None, poids_lm: float = 0.38,
                        bonus_jeton: float = 0.20) -> list[int]:
    """Prefix beam search CTC sur une séquence [T, vocab] de log-probabilités.

    Si `modele_langue` (ModeleLangueBPE) est fourni, combine le score acoustique
    CTC et le score 4-grammes BPE (« shallow fusion ») avec un léger bonus
    d'insertion par sous-mot pour éviter les omissions.
    """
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

    avec_lm = modele_langue is not None and poids_lm > 0.0
    bos = modele_langue.bos if avec_lm else 0
    eos = modele_langue.eos if avec_lm else 0

    # prefixe -> (log_proba finissant par blanc, log_proba finissant par non-blanc, score_lm)
    faisceau: dict[tuple[int, ...], tuple[float, float, float]] = {(): (0.0, _MOINS_INF, 0.0)}

    for t in range(nb_trames):
        lp = matrice[t]
        if k < nb_vocab:
            candidats = np.argpartition(lp, -k)[-k:].tolist()
        else:
            candidats = list(range(nb_vocab))
        symboles = [int(s) for s in candidats if int(s) != 0]
        lp_blanc = float(lp[0])

        suivant: dict[tuple[int, ...], tuple[float, float, float]] = {}
        for prefixe, (pb, pnb, sc_lm) in faisceau.items():
            p_total = _logaddexp(pb, pnb)

            nb_b, nb_nb, _ = suivant.get(prefixe, (_MOINS_INF, _MOINS_INF, sc_lm))
            suivant[prefixe] = (_logaddexp(nb_b, p_total + lp_blanc), nb_nb, sc_lm)

            n_pref = len(prefixe)
            dernier = prefixe[-1] if n_pref else None
            if avec_lm:
                h3 = prefixe[-1] if n_pref >= 1 else bos
                h2 = prefixe[-2] if n_pref >= 2 else bos
                h1 = prefixe[-3] if n_pref >= 3 else bos

            for s in symboles:
                lp_s = float(lp[s])
                if s == dernier:
                    nb_b, nb_nb, _ = suivant.get(prefixe, (_MOINS_INF, _MOINS_INF, sc_lm))
                    suivant[prefixe] = (nb_b, _logaddexp(nb_nb, pnb + lp_s), sc_lm)
                    if pb > _MOINS_INF:
                        etendu = prefixe + (s,)
                        nouveau_lm = (sc_lm + poids_lm * modele_langue.log_proba(h1, h2, h3, s)
                                      + bonus_jeton) if avec_lm else 0.0
                        eb, enb, _ = suivant.get(etendu, (_MOINS_INF, _MOINS_INF, nouveau_lm))
                        suivant[etendu] = (eb, _logaddexp(enb, pb + lp_s), nouveau_lm)
                else:
                    etendu = prefixe + (s,)
                    nouveau_lm = (sc_lm + poids_lm * modele_langue.log_proba(h1, h2, h3, s)
                                  + bonus_jeton) if avec_lm else 0.0
                    eb, enb, _ = suivant.get(etendu, (_MOINS_INF, _MOINS_INF, nouveau_lm))
                    suivant[etendu] = (eb, _logaddexp(enb, p_total + lp_s), nouveau_lm)

        meilleurs = sorted(
            suivant.items(),
            key=lambda item: _logaddexp(item[1][0], item[1][1]) + item[1][2],
            reverse=True,
        )[:largeur]
        faisceau = dict(meilleurs)

    def score_final(item) -> float:
        pref, (pb, pnb, sc_lm) = item
        total = _logaddexp(pb, pnb) + sc_lm
        if avec_lm:
            n_p = len(pref)
            h3 = pref[-1] if n_p >= 1 else bos
            h2 = pref[-2] if n_p >= 2 else bos
            h1 = pref[-3] if n_p >= 3 else bos
            total += poids_lm * modele_langue.log_proba(h1, h2, h3, eos)
        return total

    meilleur_prefixe, _ = max(faisceau.items(), key=score_final)
    return list(meilleur_prefixe)


def decoder_faisceau(log_probas, longueurs, tokenizer, largeur: int = 5,
                     top_k: int | None = None, modele_langue=None,
                     poids_lm: float = 0.38, bonus_jeton: float = 0.20) -> list[str]:
    """log_probas [B, T, vocab] → un texte par énoncé via prefix beam search CTC."""
    matrice = _vers_numpy(log_probas)
    return [
        tokenizer.decoder(decoder_faisceau_un(
            matrice[b, : int(longueurs[b])], largeur=largeur, top_k=top_k,
            modele_langue=modele_langue, poids_lm=poids_lm, bonus_jeton=bonus_jeton))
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
