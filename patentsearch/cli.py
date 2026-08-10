"""Command-line interface.

    python -m patentsearch.cli stats
    python -m patentsearch.cli search "tyre tread with silica compound"
    python -m patentsearch.cli search "spoke fastening" --class B60B --rerank
    python -m patentsearch.cli patent 20240051333 --rerank
"""

from __future__ import annotations

import argparse
import sys

from .index import build_index, warm_encoder
from .search import Filters, SearchEngine, SearchResult

DATA_DIR = "data/patent_data_small"


def _render(result: SearchResult, *, limit: int, show_chunks: int = 2) -> None:
    timing = f"{result.elapsed_ms:.0f} ms"
    if result.rerank_ms:
        timing = (f"{result.elapsed_ms:.0f} ms "
                  f"(retrieve {result.phase1_ms:.0f} + rerank {result.rerank_ms:.0f})")
    print(f"\n{len(result.hits)} chunk hits from {result.candidates_scored:,} candidates "
          f"in {timing}   [filters: {result.filters}]\n")

    if not result.hits:
        print("  no matches - try loosening the filters\n")
        return

    for rank, (patent, hits) in enumerate(result.by_patent(limit=limit), 1):
        print(f"{rank:2}. {patent.title}")
        print(f"    US{patent.doc_number}  |  {patent.classification}  |  "
              f"filed {patent.filing_date}  |  score {hits[0].score:.3f}")
        for hit in hits[:show_chunks]:
            snippet = hit.chunk.text_raw[:260].rsplit(" ", 1)[0]
            detail = f"lex {hit.lexical:.2f} / sem {hit.semantic:.2f}"
            if hit.rerank is not None:
                detail += f" / ce {hit.rerank:+.2f}"
            print(f"      - {hit.chunk.label()}  [{detail}]")
            print(f"        {snippet}...")
        print()


def _filters_from_args(args) -> Filters:
    return Filters(
        classification=args.classification,
        title_keywords=args.title_keyword or [],
        abstract_keywords=args.abstract_keyword or [],
        exact_title=args.exact_title,
        independent_only=args.independent_only,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="patentsearch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DATA_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="print the data-cleaning report")
    sub.add_parser("build", help="build and cache the index")

    for name, help_text in [("search", "search with a text query"),
                            ("patent", "find prior art for a patent already in the corpus")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("query", help="query text" if name == "search" else "document number")
        p.add_argument("-c", "--class", dest="classification", help="CPC prefix, e.g. B60B")
        p.add_argument("-t", "--title-keyword", action="append", help="repeatable")
        p.add_argument("-a", "--abstract-keyword", action="append", help="repeatable")
        p.add_argument("--exact-title")
        p.add_argument("--independent-only", action="store_true",
                       help="restrict to independent claims")
        p.add_argument("-s", "--scope", default="claims",
                       choices=["claims", "description", "all"])
        p.add_argument("-k", "--top-k", type=int, default=20)
        p.add_argument("-n", "--patents", type=int, default=10, help="patents to display")
        p.add_argument("--rerank", action="store_true",
                       help="two-phase search: cross-encoder rerank (part 3)")
        p.add_argument("--rerank-blend", type=float, default=0.7,
                       help="0 = pure cross-encoder, 1 = pure phase one (default 0.7)")
        p.add_argument("--alpha", type=float, default=0.5,
                       help="semantic weight in the phase-one blend")

    args = parser.parse_args(argv)

    if args.command == "stats":
        from .corpus import load_corpus
        corpus = load_corpus(args.data_dir)
        print(corpus.stats.as_table())
        return 0

    print("loading index...", file=sys.stderr)
    index = build_index(args.data_dir, show_progress=args.command == "build")
    warm_encoder()
    if args.command == "build":
        print(f"index ready: {index.n_chunks:,} chunks over {index.n_patents:,} patents")
        return 0

    engine = SearchEngine(index, alpha=args.alpha)
    common = dict(filters=_filters_from_args(args), scope=args.scope, top_k=args.top_k,
                  rerank=args.rerank, rerank_blend=args.rerank_blend)

    if args.command == "patent":
        patent = index.corpus.patents[index.doc_index[args.query]] \
            if args.query in index.doc_index else None
        if patent is None:
            print(f"patent {args.query} is not in this corpus", file=sys.stderr)
            return 1
        print(f'\nprior art for US{patent.doc_number}: "{patent.title}" ({patent.classification})')
        result = engine.search_by_patent(args.query, **common)
    else:
        result = engine.search(args.query, **common)

    _render(result, limit=args.patents)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
