# src/lib/metriche.py — le tre metriche del banco, su una classifica di chunk già giudicati
import math


def posizione(pertinenze: list[bool]) -> int:
    """La posizione (da 1) del primo chunk pertinente; 0 se non ce n'è nessuno."""
    return next((i for i, p in enumerate(pertinenze, start=1) if p), 0)


def hit_at_k(pertinenze: list[bool], k: int) -> float:
    """Il chunk giusto è arrivato? 1 se ce n'è almeno uno fra i primi k, altrimenti 0."""
    return 1.0 if any(pertinenze[:k]) else 0.0


def reciprocal_rank(pertinenze: list[bool], k: int) -> float:
    """E in che posizione? L'inverso della posizione del primo pertinente: la media è l'MRR."""
    p = posizione(pertinenze[:k])
    return 1.0 / p if p else 0.0


def ndcg_at_k(pertinenze: list[bool], k: int, pertinenti_nella_vista: int) -> float:
    """E quanto è buono l'insieme? Ogni chunk pertinente fra i primi k vale, scontato in
    modo logaritmico con la posizione; il totale si divide per il migliore possibile.

    Il migliore possibile dipende da quanti chunk pertinenti ci sono nella vista: se la
    risposta sta in tre chunk, la classifica ideale li mette tutti e tre in cima. Per questo
    nDCG distingue una classifica che azzecca il primo e sbaglia il resto da una che li porta
    tutti, e MRR no.
    """
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(pertinenze[:k], start=1) if p)
    ideali = min(k, max(pertinenti_nella_vista, sum(pertinenze[:k])))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideali + 1))
    return dcg / idcg if idcg else 0.0
