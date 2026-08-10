"""The search engine: hybrid lexical + semantic retrieval under metadata filters.

Query types accepted
    text     - a natural-language description of an invention
    claim    - the literal text of a claim to map against the corpus
    patent   - an existing document number, using that patent's own independent
               claims as the query and excluding it from its own results

Filters (the "hybrid search" of the brief)
    classification prefix   e.g. B60B for vehicle wheels
    title / abstract keywords
    exact title

Filters are applied *before* scoring, never after. See :meth:`_candidates`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .corpus import ABSTRACT, CLAIM, PARAGRAPH, Chunk, Patent
from .index import PatentIndex, encode, tokenise

SCOPES = {
    "claims": (0,),          # the legally operative text - the default
    "description": (2,),
    "all": (0, 1, 2),
}


@dataclass
class Filters:
    classification: str | None = None
    title_keywords: list[str] = field(default_factory=list)
    abstract_keywords: list[str] = field(default_factory=list)
    exact_title: str | None = None
    independent_only: bool = False

    def active(self) -> bool:
        return bool(self.classification or self.title_keywords
                    or self.abstract_keywords or self.exact_title
                    or self.independent_only)

    def describe(self) -> str:
        parts = []
        if self.classification:
            parts.append(f"class={self.classification}")
        if self.title_keywords:
            parts.append(f"title~{'+'.join(self.title_keywords)}")
        if self.abstract_keywords:
            parts.append(f"abstract~{'+'.join(self.abstract_keywords)}")
        if self.exact_title:
            parts.append(f'title="{self.exact_title}"')
        if self.independent_only:
            parts.append("independent-only")
        return ", ".join(parts) or "none"


@dataclass
class Hit:
    chunk: Chunk
    patent: Patent
    score: float
    lexical: float = 0.0
    semantic: float = 0.0
    rerank: float | None = None


@dataclass
class SearchResult:
    hits: list[Hit]
    candidates_scored: int
    elapsed_ms: float
    phase1_ms: float = 0.0
    rerank_ms: float = 0.0
    encode_ms: float = 0.0   # embedding the query - independent of corpus size
    score_ms: float = 0.0    # scanning the candidates - grows with corpus size
    filters: str = "none"

    def by_patent(self, limit: int = 10) -> list[tuple[Patent, list[Hit]]]:
        """Collapse chunk hits into patents, keeping the best evidence for each.

        A patent's score is its best chunk, not the sum: one claim that reads on
        the query is what matters, and summing would just reward long filings.
        """
        grouped: dict[str, list[Hit]] = {}
        for hit in self.hits:
            grouped.setdefault(hit.patent.doc_number, []).append(hit)
        ranked = sorted(grouped.values(), key=lambda hs: -max(h.score for h in hs))
        return [(hs[0].patent, hs[:3]) for hs in ranked[:limit]]


class SearchEngine:
    def __init__(self, index: PatentIndex, *, alpha: float = 0.5):
        self.index = index
        self.alpha = alpha  # weight on the semantic score; 1-alpha on BM25

    # ------------------------------------------------------------------
    # Candidate selection - the reason hybrid search is fast, not slow
    # ------------------------------------------------------------------
    def _candidates(self, filters: Filters, scope: str) -> np.ndarray | slice:
        """Rows eligible for scoring.

        Because patents are stored in CPC order, a classification prefix is a
        contiguous patent range and therefore a contiguous run of chunk rows,
        found by binary search rather than by testing every row. When the scope
        spans all chunk kinds this is returned as a ``slice``, which the scoring
        pass reads as a view of the embedding matrix with no copy at all.
        Narrower scopes cut the scope's precomputed row array down to the same
        range, still without a scan. Only keyword and exact-title filters, which
        select scattered patents, need an explicit row array.
        """
        index = self.index
        patent_ids: np.ndarray | None = None
        contiguous: tuple[int, int] | None = None

        if filters.exact_title:
            key = filters.exact_title.lower().strip()
            from .index import _normalise_title
            match = index.title_exact.get(_normalise_title(key))
            patent_ids = np.array([match] if match is not None else [], dtype=np.int32)

        if filters.classification and patent_ids is None:
            lo, hi = index.patents_by_class_prefix(filters.classification)
            contiguous = (lo, hi)
        elif filters.classification:
            lo, hi = index.patents_by_class_prefix(filters.classification)
            patent_ids = patent_ids[(patent_ids >= lo) & (patent_ids < hi)]

        for word in filters.title_keywords:
            hits = index.patents_with_keyword(word, "title")
            patent_ids = hits if patent_ids is None else np.intersect1d(patent_ids, hits)
        for word in filters.abstract_keywords:
            hits = index.patents_with_keyword(word, "abstract")
            patent_ids = hits if patent_ids is None else np.intersect1d(patent_ids, hits)

        if patent_ids is not None and contiguous is not None:
            lo, hi = contiguous
            patent_ids = patent_ids[(patent_ids >= lo) & (patent_ids < hi)]
            contiguous = None

        kinds_wanted = SCOPES[scope]

        if patent_ids is None:
            if contiguous is not None:
                start, stop = index.chunk_range(*contiguous)
            else:
                start, stop = 0, index.n_chunks
            if len(kinds_wanted) == 3 and not filters.independent_only:
                return slice(start, stop)          # zero-copy: a view, not a copy
            # Otherwise cut the scope's precomputed row array down to the patent
            # range with two binary searches.
            scope_rows = index.rows_by_scope[scope]
            rows = scope_rows[np.searchsorted(scope_rows, start):
                              np.searchsorted(scope_rows, stop)]
            if filters.independent_only:
                rows = rows[index.independent[rows]]
            return rows

        rows = index.rows_for_patents(np.asarray(patent_ids, dtype=np.int32))
        if len(rows):
            keep = np.isin(index.kinds[rows], kinds_wanted)
            if filters.independent_only:
                keep &= index.independent[rows]
            rows = rows[keep]
        return rows

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _bm25(self, query: str, rows: np.ndarray | slice, n_rows: int) -> np.ndarray:
        """BM25 over the candidate rows only.

        Postings are stored in ascending row order, so when the candidate set is
        a contiguous range the relevant slice of each postings list is found by
        binary search. The lexical pass then costs what the filter left behind
        rather than what the corpus contains, exactly like the dense pass.
        """
        tokens = set(tokenise(query))

        if isinstance(rows, slice):
            start, stop = rows.start, rows.stop
            scores = np.zeros(stop - start, dtype=np.float32)
            for token in tokens:
                posting = self.index.postings.get(token)
                if posting is None:
                    continue
                doc_rows, weights = posting
                lo = np.searchsorted(doc_rows, start)
                hi = np.searchsorted(doc_rows, stop)
                if hi > lo:
                    scores[doc_rows[lo:hi] - start] += weights[lo:hi]
            return scores

        scores = np.zeros(self.index.n_chunks, dtype=np.float32)
        for token in tokens:
            posting = self.index.postings.get(token)
            if posting is not None:
                doc_rows, weights = posting
                scores[doc_rows] += weights
        return scores[rows]

    def _semantic(self, query_vec: np.ndarray, rows: np.ndarray | slice) -> np.ndarray:
        block = self.index.embeddings[rows]      # a view when rows is a slice
        return block @ query_vec

    @staticmethod
    def _normalise(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        low, high = float(values.min()), float(values.max())
        return np.zeros_like(values) if high - low < 1e-9 else (values - low) / (high - low)

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        filters: Filters | None = None,
        scope: str = "claims",
        top_k: int = 20,
        candidate_k: int = 100,
        rerank: bool = False,
        rerank_blend: float | None = None,
        mode: str = "hybrid",
        exclude_patent: str | None = None,
    ) -> SearchResult:
        filters = filters or Filters()
        started = time.perf_counter()

        rows = self._candidates(filters, scope)
        n_rows = (rows.stop - rows.start) if isinstance(rows, slice) else len(rows)
        if n_rows == 0:
            return SearchResult([], 0, (time.perf_counter() - started) * 1000,
                                filters=filters.describe())

        lexical = np.zeros(n_rows, dtype=np.float32)
        semantic = np.zeros(n_rows, dtype=np.float32)
        encode_ms = 0.0
        query_vec = None
        if mode in ("semantic", "hybrid") and self.index.embeddings is not None:
            encode_started = time.perf_counter()
            query_vec = encode([query])[0]
            encode_ms = (time.perf_counter() - encode_started) * 1000

        scoring_started = time.perf_counter()
        if mode in ("lexical", "hybrid"):
            lexical = self._normalise(self._bm25(query, rows, n_rows))
        if query_vec is not None:
            semantic = self._semantic(query_vec, rows)

        if mode == "lexical":
            blended = lexical
        elif mode == "semantic":
            blended = semantic
        else:
            blended = self.alpha * self._normalise(semantic) + (1 - self.alpha) * lexical

        # Phase 1 keeps `candidate_k` when a reranker will run, otherwise top_k.
        # In prior-art mode the query patent's own claims will fill the top of
        # the list and then be discarded, so over-fetch to compensate.
        keep = min((candidate_k if rerank else top_k) + (50 if exclude_patent else 0), n_rows)
        top = np.argpartition(-blended, keep - 1)[:keep]
        top = top[np.argsort(-blended[top])]
        absolute = (np.arange(rows.start, rows.stop, dtype=np.int32)[top]
                    if isinstance(rows, slice) else rows[top])
        score_ms = (time.perf_counter() - scoring_started) * 1000

        hits = []
        for local, row in zip(top, absolute):
            chunk = self.index.corpus.chunks[row]
            patent = self.index.corpus.patents[chunk.patent_idx]
            if exclude_patent and patent.doc_number == exclude_patent:
                continue
            hits.append(Hit(chunk=chunk, patent=patent, score=float(blended[local]),
                            lexical=float(lexical[local]), semantic=float(semantic[local])))

        phase1_ms = (time.perf_counter() - started) * 1000
        rerank_ms = 0.0
        if rerank and hits:
            from .rerank import DEFAULT_BLEND, cross_encode
            started_rerank = time.perf_counter()
            blend = DEFAULT_BLEND if rerank_blend is None else rerank_blend
            hits = cross_encode(query, hits, top_k=top_k, blend=blend)
            rerank_ms = (time.perf_counter() - started_rerank) * 1000
        else:
            hits = hits[:top_k]

        return SearchResult(
            hits=hits,
            candidates_scored=n_rows,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            phase1_ms=phase1_ms,
            rerank_ms=rerank_ms,
            encode_ms=encode_ms,
            score_ms=score_ms,
            filters=filters.describe(),
        )

    # ------------------------------------------------------------------
    def search_by_patent(self, doc_number: str, **kwargs) -> SearchResult:
        """Prior-art search: use a patent's own independent claims as the query."""
        patent_idx = self.index.doc_index.get(doc_number)
        if patent_idx is None:
            raise KeyError(f"patent {doc_number} is not in the corpus")
        start, stop = self.index.chunk_range(patent_idx, patent_idx + 1)
        claims = [c for c in self.index.corpus.chunks[start:stop]
                  if c.kind == CLAIM and c.is_independent]
        if not claims:
            claims = [c for c in self.index.corpus.chunks[start:stop] if c.kind == ABSTRACT]
        query = " ".join(c.text_index for c in claims)[:4000]
        kwargs.setdefault("exclude_patent", doc_number)
        return self.search(query, **kwargs)
