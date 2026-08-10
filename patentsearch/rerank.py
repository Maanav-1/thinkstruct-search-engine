"""Part 3 - phase two of two-phase search: cross-encoder reranking.

Phase one (bi-encoder + BM25) embeds the query and every chunk independently, so
a chunk's vector cannot depend on the query. That is what makes it fast enough
to scan the whole corpus, and also what limits it: it can tell that a claim is
*about* wheel bearings without noticing that the query wants the bearing preloaded
and the candidate describes it free-floating.

A cross-encoder reads the query and the candidate together in one pass, so every
token can attend to both sides. Far too slow to run over 30,000 chunks, which is
exactly why it runs second, over the ~100 candidates phase one has already found.
"""

from __future__ import annotations

import numpy as np

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_CHARS = 1200   # claims get long; the model truncates at 512 tokens anyway

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, max_length=512)
    return _reranker


DEFAULT_BLEND = 0.7


def cross_encode(query: str, hits: list, *, top_k: int = 20,
                 blend: float = DEFAULT_BLEND) -> list:
    """Rescore ``hits`` with the cross-encoder and return the best ``top_k``.

    ``blend`` mixes the phase-one score back in:
    ``blend * phase1 + (1 - blend) * cross_encoder``.

    The default of 0.7 is measured, not guessed - and the measurement says
    something uncomfortable, so it is worth stating plainly: on the evaluation
    in ``eval/results.md`` this reranker does **not** beat phase one at any
    blend, and trusting it outright (``blend=0``) is much worse. It is trained
    on MS MARCO web search, where the query is a short question; a patent
    abstract matched against formal claim language is a different problem. The
    ranking degrades smoothly as its weight rises, which is why 0.7 is the
    default when reranking is switched on, and why reranking is off by default.

    Two caveats keep this from being the last word. The evaluation is a
    surrogate that rewards lexical overlap, which favours the phase-one blend it
    is being compared against. And the fix is known: fine-tune on in-domain
    pairs. See the README.
    """
    if not hits:
        return hits

    pairs = [(query, hit.chunk.text_index[:MAX_CHARS]) for hit in hits]
    scores = np.asarray(get_reranker().predict(pairs, batch_size=32), dtype=np.float32)

    if blend > 0:
        scaled = _min_max(scores)
        phase1 = _min_max(np.array([h.score for h in hits], dtype=np.float32))
        final = blend * phase1 + (1 - blend) * scaled
    else:
        final = scores

    for hit, raw, combined in zip(hits, scores, final):
        hit.rerank = float(raw)
        hit.score = float(combined)

    return sorted(hits, key=lambda h: -h.score)[:top_k]


def _min_max(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    return np.zeros_like(values) if high - low < 1e-9 else (values - low) / (high - low)
