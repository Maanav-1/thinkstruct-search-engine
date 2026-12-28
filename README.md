# Patent Claim Search

A search engine over 640 US vehicle patent applications. Give it a description of an invention, a claim, or a patent number, and it returns the **individual claims** most likely to read on it. I built it as my take-home for the Thinkstruct software engineering co-op.

![Search results page showing ranked patents with the matching claims and their keyword and embedding scores](docs/screenshot.png)

*A real search over the committed index.*

## What I found

120 queries, each one a patent's abstract, with that patent's own claims as the right answers:

| Mode | hit@1 | recall@10 | MRR@10 | nDCG@10 | ms |
|---|:---:|:---:|:---:|:---:|:---:|
| BM25 only | 0.892 | 0.975 | 0.928 | **0.717** | **1** |
| Embeddings only | 0.817 | 0.933 | 0.853 | 0.540 | 93 |
| **Hybrid (50/50)** | **0.925** | **0.983** | **0.947** | 0.716 | 80 |

**BM25 on its own beat the embeddings on their own on all four measures above.** Claims use precise terms of art, and a general sentence model does not know most of them. Embeddings were ahead only at finding claims in the right patent subclass (0.970 vs 0.953). The hybrid is the default because it wins on top-1 and MRR, but it does that by adding meaning to a strong keyword baseline.

I also added a cross-encoder reranker, and it didn't beat plain hybrid search at any weight. It ships turned off behind `--rerank`.

## Example

```
$ python -m patentsearch.cli search "tire tread with silica compound for wet grip" -n 1

 1. TIRE COMPRISING A DUAL-LAYER TREAD
    US20250042202  |  B60C1100FI  |  filed 2025-02-06  |  score 0.916
      - Claim 6 (depends on 4)  [lex 1.00 / sem 0.49]
        The pneumatic tire of claim 4 or 5 , wherein the wet traction of the second
        tread compound is higher than the wet traction of the first tread...
```

`lex` and `sem` are the keyword and embedding scores, so you can see why a claim matched. (Output trimmed to the first claim. The date printed as `filed` is the publication date.)

## How it works

- **Claims, not documents.** An examiner needs "claim 7 of this patent covers it", so each claim and description paragraph is indexed separately, then grouped under its patent.
- **BM25 written by hand** in numpy, combined with `all-MiniLM-L6-v2` embeddings. There is no vector database.
- **Filters run before the embedding scan.** Patents are sorted by classification code, so a prefix like `B60B` is a range lookup. For one narrow filter, filtering first took 1.87 ms, against 11.86 ms for scoring everything and filtering afterwards. End to end you won't feel it at this size, because embedding the query dominates.
- **A plan for 10M patents.** [`scale/DESIGN.md`](scale/DESIGN.md) covers schema, costs and failure handling, and `scale/queue.py` is a working job queue with retries and a dead-letter list.

## The part that mattered most: cleaning the data

The source JSON was damaged in ways that break search. I found eight problems and counted every fix. Two examples:

- **Reference numerals fused into words** (`element13is`) in 72% of description paragraphs. I split them instead of deleting the digits, because deleting would also destroy tire sizes like `125/65R19`.
- **Independent claims with no opening line.** Dependent claims still name the invention ("The tire assembly of claim 1"), so I rebuilt 1,518 preambles from the patent's own words.

On description paragraphs (BM25 only, 99 queries), cleaning raised nDCG@10 from 0.622 to **0.689**, with recall unchanged and hit@1 one point lower. On claims the gain was small enough to be noise.

## Run it

```bash
pip install -r requirements.txt
python -m patentsearch.api           # http://127.0.0.1:5000
```

The index is committed, so there is no build step. The first run downloads the embedding model (about 90 MB) from HuggingFace. The reranker (another 90 MB) downloads the first time you use `--rerank`.

| Command | What it does |
|---|---|
| `python -m patentsearch.cli stats` | Data-cleaning report, no models needed |
| `python -m patentsearch.cli search "..."` | Search from the terminal |
| `python -m eval.evaluate` | Regenerates [`eval/results.md`](eval/results.md) |

## Limits

- Matching an abstract to its own claims is easier than finding other patents that read on it. **Use these numbers to compare configurations, not as prior-art accuracy.** Real examiner citations are the first thing I'd add.
- With 120 queries, the standard error on hit@1 is about 2.4 points, so the 95% margin is roughly ±5.
- Long claims are cut at the embedding model's token limit.
- 640 patents is not 10M, and several choices here would flip at that scale.

## Full write-up

[`docs/WRITEUP.md`](docs/WRITEUP.md) has all eight data problems, filter timings, the reranker experiment, the scaling proof of concept and what I'd do next.
