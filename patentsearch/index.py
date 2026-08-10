"""Build the searchable index: BM25 postings, dense vectors, and metadata filters.

Two layout decisions do most of the work here.

**Patents are stored in classification order.** A patent's chunks are contiguous,
and patents are sorted by CPC code, so a prefix constraint like ``B60B`` resolves
to a *contiguous row range* by binary search. Filtering then costs a slice rather
than a gather, and the filtered similarity search reads a contiguous block of
memory. This is what makes hybrid search cheaper than unconstrained search
instead of more expensive - see the timings in the README.

**BM25 weights are precomputed.** The BM25 weight of a term in a document depends
only on the document, so the whole matrix can be built at index time and a query
becomes a sum over a handful of postings lists.
"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import ABSTRACT, CLAIM, PARAGRAPH, Corpus, load_corpus

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K1 = 1.5   # BM25 term-frequency saturation
B = 0.75   # BM25 length normalisation

_TOKEN = re.compile(r"[a-z][a-z0-9]*(?:[-/][a-z0-9]+)*")

# Patent prose is full of drafting filler that carries no topical signal.
_STOPWORDS = frozenset("""
a an the and or of to in on at by for with from as is are be been being that this these those
which such said wherein whereby comprising comprises comprise including includes include
having has have had it its into upon about between among each other another one two first
second third least more most than then when where while can may might will would shall should
not no nor but if so than there their them they he she we you i also thereof therein thereto
""".split())


def tokenise(text: str) -> list[str]:
    """Lowercase word tokens, minus stopwords and bare reference numerals.

    Dropping pure-numeric tokens is what makes splitting fused numerals safe:
    ``"element13is"`` becomes ``["element", "is"]`` rather than being deleted, so
    genuine alphanumerics such as the tyre code ``125/65R19`` survive intact.
    """
    return [t for t in _TOKEN.findall(text.lower())
            if t not in _STOPWORDS and len(t) > 1 and not t.isdigit()]


@dataclass
class PatentIndex:
    corpus: Corpus
    chunk_offsets: np.ndarray      # patent i owns chunks [offsets[i]:offsets[i+1]]
    class_codes: list[str]         # classification per patent, sorted ascending
    kinds: np.ndarray              # chunk kind code: 0 claim, 1 abstract, 2 paragraph
    independent: np.ndarray        # bool per chunk
    rows_by_scope: dict[str, np.ndarray]   # sorted chunk rows per search scope
    postings: dict[str, tuple[np.ndarray, np.ndarray]]
    title_tokens: dict[str, np.ndarray]
    abstract_tokens: dict[str, np.ndarray]
    title_exact: dict[str, int]
    doc_index: dict[str, int]
    embeddings: np.ndarray | None = None

    KIND_CODES = {CLAIM: 0, ABSTRACT: 1, PARAGRAPH: 2}

    @property
    def n_chunks(self) -> int:
        return len(self.corpus.chunks)

    @property
    def n_patents(self) -> int:
        return len(self.corpus.patents)

    # -- metadata filters --------------------------------------------------
    def patents_by_class_prefix(self, prefix: str) -> tuple[int, int]:
        """Half-open patent range matching a CPC prefix, by binary search."""
        prefix = prefix.upper().strip()
        lo = bisect_left(self.class_codes, prefix)
        hi = bisect_left(self.class_codes, prefix + "￿")
        return lo, hi

    def chunk_range(self, patent_lo: int, patent_hi: int) -> tuple[int, int]:
        """The contiguous chunk rows owned by a contiguous patent range."""
        return int(self.chunk_offsets[patent_lo]), int(self.chunk_offsets[patent_hi])

    def patents_with_keyword(self, word: str, field: str) -> np.ndarray:
        table = self.title_tokens if field == "title" else self.abstract_tokens
        return table.get(word.lower(), np.empty(0, dtype=np.int32))

    def rows_for_patents(self, patent_ids: np.ndarray) -> np.ndarray:
        """Expand patent ids into their chunk rows."""
        if len(patent_ids) == 0:
            return np.empty(0, dtype=np.int32)
        starts = self.chunk_offsets[patent_ids]
        ends = self.chunk_offsets[patent_ids + 1]
        return np.concatenate([np.arange(s, e, dtype=np.int32)
                               for s, e in zip(starts, ends)])


def _normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def build_index(
    data_dir: str | Path,
    *,
    cache_dir: str | Path | None = "index_cache",
    embed: bool = True,
    raw: bool = False,
    include_description: bool = True,
    show_progress: bool = True,
) -> PatentIndex:
    corpus = load_corpus(data_dir, raw=raw, include_description=include_description)

    # Sort patents by classification so that a CPC prefix is a contiguous range.
    order = sorted(range(len(corpus.patents)),
                   key=lambda i: (corpus.patents[i].classification, corpus.patents[i].doc_number))
    rank = {old: new for new, old in enumerate(order)}
    corpus.patents = [corpus.patents[i] for i in order]
    corpus.chunks.sort(key=lambda c: rank[c.patent_idx])
    for chunk in corpus.chunks:
        chunk.patent_idx = rank[chunk.patent_idx]

    n_patents, n_chunks = len(corpus.patents), len(corpus.chunks)

    offsets = np.zeros(n_patents + 1, dtype=np.int64)
    for chunk in corpus.chunks:
        offsets[chunk.patent_idx + 1] += 1
    np.cumsum(offsets, out=offsets)

    kinds = np.array([PatentIndex.KIND_CODES[c.kind] for c in corpus.chunks], dtype=np.int8)
    independent = np.array([c.is_independent for c in corpus.chunks], dtype=bool)

    postings = _build_bm25(corpus)

    title_tokens: dict[str, list[int]] = defaultdict(list)
    abstract_tokens: dict[str, list[int]] = defaultdict(list)
    title_exact: dict[str, int] = {}
    doc_index: dict[str, int] = {}
    for i, patent in enumerate(corpus.patents):
        for token in set(tokenise(patent.title)):
            title_tokens[token].append(i)
        for token in set(tokenise(patent.abstract)):
            abstract_tokens[token].append(i)
        title_exact.setdefault(_normalise_title(patent.title), i)
        doc_index[patent.doc_number] = i

    # Chunks are laid out patent by patent, which is what makes a classification
    # prefix a contiguous range. That ordering cannot also group chunks by kind,
    # so each scope gets a precomputed sorted array of its rows. Restricting a
    # patent range to one scope is then two binary searches, not a scan.
    from .search import SCOPES
    rows_by_scope = {name: np.flatnonzero(np.isin(kinds, wanted)).astype(np.int32)
                     for name, wanted in SCOPES.items()}

    index = PatentIndex(
        corpus=corpus,
        chunk_offsets=offsets,
        class_codes=[p.classification for p in corpus.patents],
        kinds=kinds,
        independent=independent,
        rows_by_scope=rows_by_scope,
        postings=postings,
        title_tokens={k: np.array(v, dtype=np.int32) for k, v in title_tokens.items()},
        abstract_tokens={k: np.array(v, dtype=np.int32) for k, v in abstract_tokens.items()},
        title_exact=title_exact,
        doc_index=doc_index,
    )

    if embed:
        index.embeddings = _load_or_build_embeddings(
            [c.text_index for c in corpus.chunks], cache_dir, raw=raw,
            show_progress=show_progress,
        )
    return index


def _build_bm25(corpus: Corpus) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Precompute BM25 weights as postings lists of (row ids, weights).

    The weight of term *t* in chunk *d* has no dependence on the query, so it is
    computed once here. Scoring a query is then a sum over |query| postings
    lists rather than a pass over the corpus.
    """
    tokenised = [tokenise(c.text_index) for c in corpus.chunks]
    lengths = np.array([len(t) for t in tokenised], dtype=np.float32)
    avg_len = float(lengths.mean()) if len(lengths) else 1.0
    n_docs = len(tokenised)

    raw_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row, tokens in enumerate(tokenised):
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for token, tf in counts.items():
            raw_postings[token].append((row, tf))

    postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for token, entries in raw_postings.items():
        rows = np.fromiter((r for r, _ in entries), dtype=np.int32, count=len(entries))
        tfs = np.fromiter((f for _, f in entries), dtype=np.float32, count=len(entries))
        idf = np.log(1.0 + (n_docs - len(entries) + 0.5) / (len(entries) + 0.5))
        norm = K1 * (1.0 - B + B * lengths[rows] / avg_len)
        postings[token] = (rows, (idf * tfs * (K1 + 1.0) / (tfs + norm)).astype(np.float32))
    return postings


# --------------------------------------------------------------------------
# Dense vectors
# --------------------------------------------------------------------------
_encoder = None


def get_encoder():
    """Load the bi-encoder lazily - importing torch costs a couple of seconds."""
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(EMBED_MODEL)
    return _encoder


def warm_encoder() -> None:
    """Load and prime the encoder so the first real query is not timing a cold start.

    Loading the model takes ~16 s on CPU. When embeddings come from the cache the
    encoder is never touched during indexing, so without this the first search
    reports 16,000 ms and every latency number is nonsense.
    """
    encode(["warm up"])


def encode(texts: list[str], *, show_progress: bool = False) -> np.ndarray:
    vectors = get_encoder().encode(
        texts, batch_size=64, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=show_progress,
    )
    return vectors.astype(np.float32)


def _load_or_build_embeddings(texts, cache_dir, *, raw: bool, show_progress: bool) -> np.ndarray:
    if cache_dir is None:
        return encode(texts, show_progress=show_progress)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Key the cache on the text itself, so any change to the cleaning pipeline
    # invalidates it automatically.
    digest = hashlib.md5(("\n".join(texts) + EMBED_MODEL + str(raw)).encode()).hexdigest()[:12]
    path = cache_dir / f"embeddings-{digest}.npy"
    meta = cache_dir / f"embeddings-{digest}.json"

    if path.exists():
        return np.load(path)

    vectors = encode(texts, show_progress=show_progress)
    np.save(path, vectors)
    meta.write_text(json.dumps({"model": EMBED_MODEL, "chunks": len(texts),
                                "dim": int(vectors.shape[1]), "raw_corpus": raw}, indent=2))
    return vectors
