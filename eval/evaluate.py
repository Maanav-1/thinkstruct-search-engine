"""Measure the search engine, and write ``eval/results.md``.

    python -m eval.evaluate              # everything
    python -m eval.evaluate --skip-raw   # skip the cleaning ablation (saves a build)

Ground truth
------------
There are no relevance judgements shipped with this data, so we build a
surrogate: **a patent's abstract is used as the query, and the claims of that
same patent are the relevant documents.** The abstract and the claims describe
one invention in deliberately different registers - a plain-language summary
against formal claim language - so linking them is the same abstract-to-claim
alignment problem that prior-art search relies on, and it needs no annotation.

Its limits, stated plainly: it rewards matching an invention to its *own*
claims, which is easier than finding *other* patents that read on it, and the
two texts share drafting vocabulary. Treat the absolute numbers as a way to
compare configurations against each other, not as prior-art accuracy. Test-set
leakage is avoided by searching claim chunks only, so the abstract itself is
never in the searchable set.

A secondary signal, ``subclass@10``, reports how often the retrieved patents sit
in the query's own CPC subclass. It needs no ground truth at all and is a decent
check that results are topically sane.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from patentsearch.index import build_index, warm_encoder
from patentsearch.search import Filters, SearchEngine

N_QUERIES = 120          # deterministic sample; the full 640 takes ~8x longer
N_RERANK_QUERIES = 120   # same sample as the other tables: 60 was too noisy to call
TOP_K = 10
OUT = Path(__file__).parent / "results.md"


def sample_queries(index, n: int) -> list[tuple[str, str]]:
    """Evenly spaced (doc_number, abstract) pairs, so the sample spans all CPCs."""
    patents = [p for p in index.corpus.patents if p.abstract.strip()]
    step = max(1, len(patents) // n)
    return [(p.doc_number, p.abstract) for p in patents[::step]][:n]


def metrics(hits, gold_doc: str, subclass: str, n_gold: int, k: int = TOP_K) -> dict:
    ranks = [i for i, hit in enumerate(hits[:k], 1) if hit.patent.doc_number == gold_doc]
    dcg = sum(1.0 / np.log2(r + 1) for r in ranks)
    # The ideal ranking puts every relevant chunk that exists at the top, so a
    # run that retrieves one of eight relevant claims is penalised accordingly.
    ideal = sum(1.0 / np.log2(i + 1) for i in range(1, min(k, max(n_gold, 1)) + 1))
    same_subclass = [h for h in hits[:k] if h.patent.subclass == subclass]
    return {
        "hit@1": 1.0 if ranks and ranks[0] == 1 else 0.0,
        "recall@10": 1.0 if ranks else 0.0,
        "mrr@10": 1.0 / ranks[0] if ranks else 0.0,
        "ndcg@10": dcg / ideal if ideal else 0.0,
        "subclass@10": len(same_subclass) / max(1, len(hits[:k])),
    }


def claim_counts(index) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in index.corpus.chunks:
        if chunk.kind == "claim":
            doc = index.corpus.patents[chunk.patent_idx].doc_number
            counts[doc] = counts.get(doc, 0) + 1
    return counts


def evaluate(engine, queries, *, label: str, **search_kwargs) -> dict:
    totals: dict[str, list[float]] = {}
    latencies = []
    gold_sizes = claim_counts(engine.index)
    for doc_number, abstract in queries:
        result = engine.search(abstract, scope="claims", top_k=TOP_K,
                               exclude_patent=None, **search_kwargs)
        latencies.append(result.elapsed_ms)
        subclass = engine.index.corpus.patents[engine.index.doc_index[doc_number]].subclass
        row = metrics(result.hits, doc_number, subclass, gold_sizes.get(doc_number, 1))
        for key, value in row.items():
            totals.setdefault(key, []).append(value)
    row = {k: sum(v) / len(v) for k, v in totals.items()}
    row["ms"] = statistics.mean(latencies)
    row["label"] = label
    return row


def table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(name for name, _ in columns) + " |"
    divider = "|" + "|".join("---" if i == 0 else ":---:" for i in range(len(columns))) + "|"
    lines = [header, divider]
    for row in rows:
        cells = []
        for _, key in columns:
            value = row.get(key, "")
            if key == "label":
                cells.append(str(value))
            elif key == "ms":
                cells.append(f"{value:.0f}")
            elif isinstance(value, float):
                cells.append(f"{value:.3f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
def rerank_sweep(engine, queries) -> tuple[list[dict], float]:
    """Table 3: how much of phase one to keep when the cross-encoder disagrees.

    The cross-encoder is scored once per query and the blends are recombined
    from those scores, so sweeping five weights costs one pass, not five.
    """
    from patentsearch import rerank

    blends = [1.0, 0.7, 0.5, 0.3, 0.0]
    labels = {1.0: "1.0 — phase 1 only, no reranking",
              0.7: "**0.7 — the default**",
              0.0: "0.0 — pure cross-encoder"}
    collected: dict[float, list[dict]] = {b: [] for b in blends}
    gold_sizes = claim_counts(engine.index)
    phase2_ms = []

    for doc_number, abstract in queries:
        hits = engine.search(abstract, scope="claims", top_k=100, candidate_k=100).hits[:100]
        if not hits:
            continue
        started = time.perf_counter()
        scores = np.asarray(
            rerank.get_reranker().predict(
                [(abstract, h.chunk.text_index[:rerank.MAX_CHARS]) for h in hits],
                batch_size=32),
            dtype=np.float32)
        phase2_ms.append((time.perf_counter() - started) * 1000)

        phase1 = rerank._min_max(np.array([h.score for h in hits], dtype=np.float32))
        cross = rerank._min_max(scores)
        subclass = engine.index.corpus.patents[engine.index.doc_index[doc_number]].subclass
        for blend in blends:
            order = np.argsort(-(blend * phase1 + (1 - blend) * cross))[:TOP_K]
            collected[blend].append(metrics([hits[i] for i in order], doc_number,
                                            subclass, gold_sizes.get(doc_number, 1)))

    rows = []
    for blend in blends:
        averaged = {k: float(np.mean([d[k] for d in collected[blend]]))
                    for k in collected[blend][0]}
        rows.append({"label": labels.get(blend, f"{blend}"), **averaged})
    return rows, statistics.mean(phase2_ms)


def description_ablation(data_dir: str) -> tuple[list[dict], int, int]:
    """The cleaning ablation where the biggest defect actually lives.

    73% of description paragraphs carry fused reference numerals against 0.3% of
    claims, so a claims-only ablation cannot see the repair that matters most.
    This runs the same surrogate over description paragraphs with BM25 only -
    no embeddings, so it needs no GPU-minutes and is exactly reproducible.
    """
    rows, sizes = [], []
    for label, raw in [("Raw JSON, no cleaning", True), ("**Cleaned** (this repo)", False)]:
        index = build_index(data_dir, embed=False, raw=raw, cache_dir=None,
                            show_progress=False)
        engine = SearchEngine(index)
        gold_sizes: dict[str, int] = {}
        for chunk in index.corpus.chunks:
            if chunk.kind == "paragraph":
                doc = index.corpus.patents[chunk.patent_idx].doc_number
                gold_sizes[doc] = gold_sizes.get(doc, 0) + 1
        sizes.append(sum(1 for c in index.corpus.chunks if c.kind == "paragraph"))

        collected = []
        for doc_number, abstract in sample_queries(index, N_QUERIES):
            if not gold_sizes.get(doc_number):
                continue      # one of the 119 patents with no description text
            result = engine.search(abstract, scope="description", top_k=TOP_K,
                                   mode="lexical")
            subclass = index.corpus.patents[index.doc_index[doc_number]].subclass
            collected.append(metrics(result.hits, doc_number, subclass,
                                     gold_sizes[doc_number]))
        averaged = {k: float(np.mean([d[k] for d in collected])) for k in collected[0]}
        rows.append({"label": label, **averaged})
    return rows, sizes[0], sizes[1]


def filter_timings(engine, queries) -> list[dict]:
    """Table 4: what metadata constraints cost, or rather save.

    Also times the naive implementation - score the whole corpus, then throw
    away everything that fails the filter - which is the version most people
    write first and the reason hybrid search is assumed to be expensive.
    """
    configs = [
        ("no filter", Filters()),
        ("classification B60B", Filters(classification="B60B")),
        ("classification B60C", Filters(classification="B60C")),
        ("B60B + abstract keyword 'spoke'",
         Filters(classification="B60B", abstract_keywords=["spoke"])),
        ("title keyword 'tire'", Filters(title_keywords=["tire"])),
        ("independent claims only", Filters(independent_only=True)),
    ]

    rows = []
    for label, filters in configs:
        engine.search(queries[0][1], filters=filters, scope="claims", top_k=TOP_K)  # warm
        totals, scans, scored = [], [], 0
        for _, abstract in queries[:40]:
            started = time.perf_counter()
            result = engine.search(abstract, filters=filters, scope="claims", top_k=TOP_K)
            totals.append((time.perf_counter() - started) * 1000)
            scans.append(result.score_ms)
            scored = result.candidates_scored
        rows.append({"label": label, "scored": f"{scored:,}",
                     "ms": statistics.mean(totals),
                     "scan": f"{statistics.mean(scans):.2f}",
                     "p95": f"{np.percentile(totals, 95):.0f}"})

    # The naive alternative: score everything, then discard what fails the
    # filter. Same answers, and the reason hybrid search is assumed to be slow.
    naive, naive_scans = [], []
    for _, abstract in queries[:40]:
        started = time.perf_counter()
        result = engine.search(abstract, scope="claims", top_k=400)
        _ = [h for h in result.hits
             if h.patent.classification.startswith("B60B")
             and "spoke" in h.patent.abstract.lower()][:TOP_K]
        naive.append((time.perf_counter() - started) * 1000)
        naive_scans.append(result.score_ms)
    rows.append({"label": "*naive post-filter, same constraint*",
                 "scored": f"{engine.index.rows_by_scope['claims'].size:,}",
                 "ms": statistics.mean(naive),
                 "scan": f"{statistics.mean(naive_scans):.2f}",
                 "p95": f"{np.percentile(naive, 95):.0f}"})
    return rows


# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/patent_data_small")
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()

    print("building cleaned index (claims + abstracts)...")
    index = build_index(args.data_dir, include_description=False, show_progress=True)
    warm_encoder()   # otherwise the first query in each table times a cold model load
    engine = SearchEngine(index)
    queries = sample_queries(index, N_QUERIES)
    print(f"  {index.n_chunks:,} chunks, {len(queries)} eval queries")

    sections: list[str] = []

    # -- table 2 first: it defines the baseline the others are compared to --
    print("evaluating retrieval modes...")
    modes = [evaluate(engine, queries, label=label, mode=mode) for label, mode in
             [("BM25 only (lexical)", "lexical"),
              ("Bi-encoder only (semantic)", "semantic"),
              ("**Hybrid** (0.5 semantic + 0.5 BM25)", "hybrid")]]
    sections.append("## Retrieval mode\n\n" + table(modes, [
        ("Mode", "label"), ("hit@1", "hit@1"), ("recall@10", "recall@10"),
        ("MRR@10", "mrr@10"), ("nDCG@10", "ndcg@10"),
        ("subclass@10", "subclass@10"), ("ms", "ms")]))

    # -- table 1: what the ingest cleaning is worth ------------------------
    if not args.skip_raw:
        print("building raw (uncleaned) index for the ablation...")
        raw_index = build_index(args.data_dir, raw=True, include_description=False,
                                show_progress=True)
        raw_engine = SearchEngine(raw_index)
        raw_queries = [(d, a) for d, a in queries if d in raw_index.doc_index]
        rows = [
            evaluate(raw_engine, raw_queries, label="Raw JSON, no cleaning", mode="hybrid"),
            evaluate(engine, raw_queries, label="**Cleaned** (this repo)", mode="hybrid"),
        ]
        delta = {k: rows[1][k] - rows[0][k] for k in
                 ("hit@1", "recall@10", "mrr@10", "ndcg@10")}
        rows.append({"label": "*absolute change*", **delta, "ms": rows[1]["ms"],
                     "subclass@10": rows[1]["subclass@10"] - rows[0]["subclass@10"]})
        print("running the description-scope cleaning ablation...")
        desc_rows, raw_paras, clean_paras = description_ablation(args.data_dir)
        sections.insert(0, "### On description paragraphs (BM25 only)\n\n"
                        "Where the fused-numeral repair actually applies: 73% of paragraphs "
                        f"versus 0.3% of claims. {raw_paras:,} raw paragraphs vs "
                        f"{clean_paras:,} cleaned.\n\n" + table(desc_rows, [
                            ("Corpus", "label"), ("hit@1", "hit@1"),
                            ("recall@10", "recall@10"), ("MRR@10", "mrr@10"),
                            ("nDCG@10", "ndcg@10")]))

        sections.insert(0, "## Effect of the ingest cleaning\n\n### On claims\n\n"
                        f"Same queries, same retriever, {raw_index.n_chunks:,} raw chunks vs "
                        f"{index.n_chunks:,} cleaned.\n\n" + table(rows, [
                            ("Corpus", "label"), ("hit@1", "hit@1"), ("recall@10", "recall@10"),
                            ("MRR@10", "mrr@10"), ("nDCG@10", "ndcg@10"),
                            ("subclass@10", "subclass@10"), ("ms", "ms")]))

    # -- table 3: two-phase search ----------------------------------------
    if not args.skip_rerank:
        print(f"evaluating two-phase search over {N_RERANK_QUERIES} queries...")
        rows, ce_ms = rerank_sweep(engine, queries[:N_RERANK_QUERIES])
        sections.append(
            "## Two-phase search (part 3)\n\n"
            "Phase 1 retrieves 100 candidates; the cross-encoder rescores them and the "
            "final ranking is `blend x phase1 + (1 - blend) x cross-encoder`. "
            f"Phase 2 costs {ce_ms:.0f} ms per query for 100 candidates on CPU.\n\n"
            + table(rows, [
                ("Blend", "label"), ("hit@1", "hit@1"), ("recall@10", "recall@10"),
                ("MRR@10", "mrr@10"), ("nDCG@10", "ndcg@10")]))

    # -- table 4: filter timings -------------------------------------------
    print("timing metadata filters...")
    sections.append("## Hybrid filter cost\n\n" + table(filter_timings(engine, queries), [
        ("Constraint", "label"), ("chunks scored", "scored"),
        ("scan ms", "scan"), ("end-to-end ms", "ms"), ("p95 ms", "p95")]))

    # Reported over the full corpus, descriptions included. The evaluation index
    # above holds claims and abstracts only, and reporting its counters would
    # show zero paragraphs cleaned and zero fused numerals repaired - true of
    # that index, and thoroughly misleading about the pipeline.
    from patentsearch.corpus import load_corpus
    sections.append("## Ingest report\n\nEvery decision the loader makes, counted, over the "
                    "full corpus (`python -m patentsearch.cli stats`).\n\n```\n"
                    + load_corpus(args.data_dir).stats.as_table() + "\n```")

    OUT.write_text(
        "# Evaluation results\n\n"
        f"Generated by `python -m eval.evaluate`. "
        f"{len(queries)} queries, top-{TOP_K}, corpus of {index.n_chunks:,} claim and "
        f"abstract chunks over {index.n_patents:,} patents.\n\n"
        + "\n\n".join(sections) + "\n",
        encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
