"""Flask API and web UI.

    python -m patentsearch.api        ->  http://127.0.0.1:5000

The index is built once at start-up and held in memory. At the scale described
in ``scale/DESIGN.md`` this becomes a stateless query service in front of a
vector database, but the request shape stays exactly the same.
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from .index import build_index, warm_encoder
from .search import Filters, SearchEngine

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
DATA_DIR = os.environ.get("PATENT_DATA_DIR", "data/patent_data_small")

app = Flask(__name__, static_folder=None)
_engine: SearchEngine | None = None


def engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine(build_index(DATA_DIR, show_progress=True))
        warm_encoder()
    return _engine


def _hit_json(hit) -> dict:
    return {
        "label": hit.chunk.label(),
        "kind": hit.chunk.kind,
        "text": hit.chunk.text_raw,
        "score": round(hit.score, 4),
        "lexical": round(hit.lexical, 4),
        "semantic": round(hit.semantic, 4),
        "rerank": None if hit.rerank is None else round(hit.rerank, 4),
        "preamble_restored": hit.chunk.preamble,
    }


def _result_json(result) -> dict:
    return {
        "candidates_scored": result.candidates_scored,
        "elapsed_ms": round(result.elapsed_ms, 1),
        "phase1_ms": round(result.phase1_ms, 1),
        "rerank_ms": round(result.rerank_ms, 1),
        "filters": result.filters,
        "patents": [
            {
                "doc_number": patent.doc_number,
                "title": patent.title,
                "classification": patent.classification,
                "filing_date": patent.filing_date,
                "url": patent.url,
                "abstract": patent.abstract,
                "has_description": patent.has_description,
                "score": round(max(h.score for h in hits), 4),
                "hits": [_hit_json(h) for h in hits],
            }
            for patent, hits in result.by_patent(limit=20)
        ],
    }


@app.get("/")
def home():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/api/stats")
def stats():
    index = engine().index
    corpus = index.corpus
    subclasses: dict[str, int] = {}
    for patent in corpus.patents:
        subclasses[patent.subclass] = subclasses.get(patent.subclass, 0) + 1
    return jsonify({
        "patents": len(corpus.patents),
        "chunks": len(corpus.chunks),
        "subclasses": sorted(subclasses.items(), key=lambda kv: -kv[1]),
        "cleaning": corpus.stats.__dict__ | {"notes": None},
    })


@app.get("/api/search")
def search():
    args = request.args
    query = (args.get("q") or "").strip()
    doc_number = (args.get("patent") or "").strip()
    if not query and not doc_number:
        return jsonify({"error": "provide q or patent"}), 400

    filters = Filters(
        classification=args.get("class") or None,
        title_keywords=[w for w in (args.get("title") or "").split() if w],
        abstract_keywords=[w for w in (args.get("abstract") or "").split() if w],
        exact_title=args.get("exact_title") or None,
        independent_only=args.get("independent") == "1",
    )
    options = dict(
        filters=filters,
        scope=args.get("scope", "claims"),
        top_k=int(args.get("top_k", 30)),
        rerank=args.get("rerank") == "1",
        rerank_blend=float(args.get("blend", 0.7)),
    )

    try:
        if doc_number:
            result = engine().search_by_patent(doc_number, **options)
        else:
            result = engine().search(query, **options)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(_result_json(result))


def main() -> None:
    engine()  # build before serving so the first request is not slow
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)


if __name__ == "__main__":
    main()
