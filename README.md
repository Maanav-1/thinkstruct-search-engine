# Patent claim search

Claim-level prior-art search over 640 US vehicle patent applications
(2024–2025), built for the Thinkstruct take-home.

```bash
pip install -r requirements.txt
python -m patentsearch.cli build                    # one-off, ~10 min on CPU
python -m patentsearch.api                          # http://127.0.0.1:5000
```

---

## The problem I chose to solve

> **Given a description of an invention, an existing claim, or a patent number,
> find the individual claims most likely to read on it — under the constraints a
> patent examiner actually works with.**

Two choices follow from that framing and shape everything else.

**Retrieval is claim-level, not document-level.** An examiner assessing novelty
needs *"claim 7 of US20240109369 covers this"*, not *"this 40-page filing is
broadly relevant"*. So the unit of retrieval is a single claim or paragraph, and
chunks are grouped back into patents only for display, each patent carrying the
specific claims that matched as evidence.

**The corpus is damaged, and fixing it is most of the work.** The JSON was
produced by an XML parser that quietly corrupted the exact text search depends
on. Embedding a broken corpus with a good model gives you confident nonsense, so
the ingest layer is where this submission spends its effort — and the effect is
measured, not asserted (§3).

### Four things the measurements say

1. **Repairing the ingest is worth +6.7 points of nDCG@10** on description
   search — more than any retrieval change I made (§3.1.1).
2. **Pre-filtering makes the scan 6× cheaper** under a narrow constraint, but
   end-to-end latency does not move, because at this corpus size the query is
   encoder-bound rather than scan-bound. Both halves of that matter (§3.3).
3. **BM25 alone beats the bi-encoder alone** on every accuracy metric, at 1 ms
   against 42. The hybrid wins by adding to a strong lexical baseline, not by
   replacing it (§3.4).
4. **The off-the-shelf cross-encoder does not beat phase one** on this
   evaluation, at any blend. Reported as measured, with the diagnosis and the
   fix (§4).

---

## 1. Running it

```bash
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python -m patentsearch.cli stats` | The data-cleaning report — every decision the loader makes, counted. Runs in seconds, no model needed. |
| `python -m patentsearch.cli build` | Builds and caches the index. **~10 min on CPU**, once; afterwards startup is a few seconds. |
| `python -m patentsearch.api` | Flask API + web UI at `http://127.0.0.1:5000`. |
| `python -m eval.evaluate` | Regenerates every number in [`eval/results.md`](eval/results.md). |

First run downloads two models from HuggingFace (~180 MB): `all-MiniLM-L6-v2`
for retrieval and `ms-marco-MiniLM-L-6-v2` for reranking.

**Searching from the command line**

```bash
# natural language
python -m patentsearch.cli search "tire tread with silica compound for wet grip"

# hybrid: semantic query + examiner-style metadata constraints
python -m patentsearch.cli search "spoke fastening" --class B60B --abstract-keyword rim

# two-phase search with the cross-encoder (part 3; opt-in, see §4 for why)
python -m patentsearch.cli search "run-flat sidewall reinforcement" --rerank

# prior art for a patent already in the corpus, using its own independent claims
python -m patentsearch.cli patent 20240051333 --rerank
```

In the web UI, typing a bare document number switches automatically to prior-art
mode.

---

## 2. Repository map

```
patentsearch/
  clean.py      every text repair, one function each, each one counted
  corpus.py     JSON -> patents + chunks, and the missing-data decisions
  index.py      BM25 postings, dense vectors, metadata filter indexes
  search.py     hybrid retrieval + pre-filtering
  rerank.py     part 3: cross-encoder second phase
  cli.py        command line
  api.py        Flask API
web/index.html  single-file UI, no build step
scale/
  DESIGN.md     part 2: the system at 10M patents, with costs
  queue.py      part 2 PoC: ingestion job queue, retries, dead-letter
  dashboard.py  part 2 PoC: live status dashboard
  Dockerfile    containerised query service
eval/
  evaluate.py   the harness behind every number below
  results.md    generated output
```

---

## 3. Part 1: the search engine

### 3.1 The ingest problem

I profiled all 640 patents before writing any retrieval code. Eight distinct
defects, each verified and counted:

| # | Defect | Scale | What I do |
|---|---|---|---|
| 1 | **Fused reference numerals** — `"the first cover element13is arranged"` | 14,313 texts; 73% of description paragraphs, 0.3% of claims | Split into `element 13 is`. **Split, never delete**: this corpus is tyres and wheels, and deleting the digits turns the tyre size `125/65R19` into `125/65R`. The tokeniser drops bare numerals, so BM25 gets the benefit without the loss. |
| 2 | **Canceled claims** — `"1 - 21 . (canceled)"` | 167 of 10,578 | Dropped. One of them spells it `(cancelled)`. |
| 3 | **Stripped claim preambles** — claim 1 of `20240059096` begins `"a rim body formed in a cylindrical shape;"` | 585 of 640 first claims | Reconstructed — see below. |
| 4 | **Cross-document boilerplate** — `"Variations in the present invention are possible…"` | 92 paragraphs, 475 instances | Fingerprinted and dropped. |
| 5 | **Present-but-empty fields** | 119 of 640 patents (18.6%) have an all-empty description | Kept, flagged, counted — see §5. |
| 6 | **Invisible Unicode** — `U+2062` INVISIBLE TIMES and friends | 403 occurrences | Stripped. They silently fuse tokens; you cannot see them in a diff. |
| 7 | **Claim numbers as text** — `"2 . The tire assembly of…"` | 7,190 of 10,411 | Parsed into metadata, stripped from the indexed text. |
| 8 | **Unbalanced parentheses** — `"a semicircular plate ("` | 175 claims (1.7%), 91 paragraphs | Unmatched brackets removed. |

Two of these were more interesting than they first looked.

**Preambles are recoverable from the dependent claims.** The obvious repair is
to prepend the title, but titles are often a bare `"SPOKE"`. The dependent
claims survived intact and name the invention in the patent's own words —
`"2 . The tire assembly of claim 1 wherein…"`. Mining the most frequent such
noun phrase reconstructs `"A tire assembly, comprising:"` from the document
itself. **1,518 claims** get a preamble this way; only **339** fall back to the
title. Claims that still start with an article kept theirs and are left alone.

**Claim numbering is recoverable from list position.** Claim numbers are
sequential and the JSON preserves order, so a missing number can be read off its
neighbours. That lifts numbered claims from 69% to **91%**, and the recovered
numbering is monotonic in 638 of 640 patents. Where a canceled range makes the
arithmetic ambiguous, it stays unknown rather than guessed.

That second repair exposed a subtler problem. Claims that lost their number also
lost their lead-in, so `"wherein the passageway includes a tube…"` looks like an
independent claim but is a dependent one with its head cut off. Prepending a
preamble to those would have been actively wrong. Classifying them as fragments
brings independent claims per patent from an implausible 5.2 down to **3.1**,
which matches how patents are really drafted.

**Displayed text stays verbatim.** Every chunk keeps two versions: `text_raw`
for display and `text_index` for BM25 and the encoder. In a legal setting the
words shown have to be the words filed, so no normalisation reaches the UI. The
one exception is unmatched brackets, which the applicant never filed — they are
damage introduced between the filing and us.

### 3.1.1 What the cleaning is worth

Same queries, same retriever, raw corpus versus cleaned. On **claims**:

| Corpus | hit@1 | recall@10 | MRR@10 | nDCG@10 |
|---|:---:|:---:|:---:|:---:|
| Raw JSON, no cleaning | 0.908 | 0.975 | 0.936 | 0.699 |
| **Cleaned** | 0.925 | 0.983 | 0.947 | 0.716 |

Every metric moves the right way, but I would not oversell this: with 120
queries the standard error on hit@1 is ~2.4 points, so a +1.7 point move is
inside the noise. The defensible claim is that cleaning does not hurt, and that
the corpus is materially more correct — 1,857 claims recover a preamble, 167
dead claims leave, 91% of claims carry a usable number.

The claims scope is also the wrong place to look for the headline repair: fused
numerals affect 0.3% of claims and **73% of description paragraphs**. Running
the same ablation over descriptions, with BM25 only so it is exactly
reproducible and needs no embeddings:

| Corpus | hit@1 | recall@10 | MRR@10 | nDCG@10 |
|---|:---:|:---:|:---:|:---:|
| Raw JSON, no cleaning | 0.828 | 0.899 | 0.852 | 0.622 |
| **Cleaned** | 0.818 | 0.899 | 0.851 | **0.689** |

**+6.7 points of nDCG@10**, with hit rate unchanged. That shape is the giveaway:
cleaning does not find documents that were previously unfindable, it stops junk
— boilerplate definitions, figure captions, numeral-mangled tokens — from
occupying slots in the top 10. Which is exactly what an examiner notices.

### 3.2 Retrieval

**Hybrid scoring.** BM25 (implemented directly, ~50 lines over numpy) blended
with dense cosine similarity from `all-MiniLM-L6-v2`, min-max normalised, `α =
0.5`. Lexical matching matters more in patents than in most domains — claim
language is deliberately precise and a term of art is not a synonym — so BM25
earns its half.

**Chunk scope.** Claims and abstracts by default; description paragraphs are
available with `--scope all`. Claims are the legally enforceable text, which is
what claim mapping is about.

**Query types.** Free text, a pasted claim, or a document number (which uses
that patent's own independent claims as the query and excludes itself).

### 3.3 Hybrid filtering, and why it makes search faster

Metadata constraints are applied **before** scoring, never after:

* **Classification prefix** — patents are stored sorted by CPC code, so `B60B`
  resolves by two binary searches to a *contiguous* patent range, and therefore
  to a contiguous block of chunk rows. No predicate is evaluated per row.
* **Scope** — chunk rows for each scope are precomputed as a sorted array, so
  restricting a patent range to claims only is two more binary searches rather
  than a scan over the range.
* **Title / abstract keywords** — inverted index per field, intersected as
  sorted integer arrays.
* **Exact title** — hash lookup.

BM25 benefits from the same layout: postings are stored in ascending row order,
so a contiguous candidate range slices each postings list by binary search
instead of scattering into a corpus-sized buffer. Both halves of the hybrid
score therefore cost what the filter left behind, not what the corpus holds.

120 queries, claims scope. **Scan** is the candidate-scoring pass; **end-to-end**
adds the constant cost of embedding the query.

| Constraint | chunks scored | scan ms | end-to-end ms |
|---|:---:|:---:|:---:|
| no filter | 10,411 | 10.8 | 65 |
| classification `B60B` | 4,782 | 6.7 | 72 |
| classification `B60C` | 5,209 | 7.1 | 67 |
| `B60B` + abstract keyword *spoke* | 355 | **1.9** | 61 |
| title keyword *tire* | 4,043 | 5.8 | 68 |
| independent claims only | 1,984 | 3.8 | 62 |
| *naive post-filter, same constraint* | 10,411 | 11.9 | 77 |

**Commentary.**

The naive implementation scores all 10,411 chunks and discards what fails the
filter, which is why hybrid search has a reputation for being expensive. Pushing
the constraint down into candidate selection instead makes the scan **6× cheaper**
under a narrow filter (11.9 ms → 1.9 ms) for identical results: the query gets
faster the more specific the examiner is, rather than slower.

**But look at the end-to-end column, because it is the more useful finding.** It
is flat, and the differences there are noise. At this corpus size the query is
*encoder-bound*, not scan-bound — embedding one query with MiniLM on CPU costs
~55 ms regardless of how many chunks follow, so a 10 ms saving disappears into
it. Reporting only the end-to-end number would have hidden a real 6× improvement;
reporting only the scan number would have implied a speedup a user cannot feel.

That ratio is also what tells you when the work pays off. The scan grows with the
corpus and the encode does not: at 640 patents the scan is about a sixth of the
query, at
10M patents it dominates completely and the pre-filter becomes the whole game.
The immediate win at *this* size is different and cheaper — cache query
embeddings, since examiners re-run near-identical searches all day.

The three things that made the scan difference:

1. **Sorting the corpus by the filter key.** A CPC prefix becomes an integer
   range instead of a predicate evaluated per row.
2. **A CSR-style offsets array** mapping patents to chunk rows, so a patent
   filter expands to row ids without scanning.
3. **Pre-normalised float32 embeddings**, making cosine a single BLAS matmul
   over the candidate submatrix — no per-query normalisation, and a plain view
   rather than a copy when the candidate set is contiguous.

What I would add next, in order of value: caching query embeddings in Redis
(examiners re-run near-identical searches all day); an int8 quantised vector
path; and the selectivity-aware planner described in
[`scale/DESIGN.md §7`](scale/DESIGN.md) — at 500M vectors pre-filtering stops
being a free win, because an ANN index cannot seek into an arbitrary subset, and
broad filters are better served by post-filtering with over-fetch.

### 3.4 Does the hybrid actually earn its keep?

| Mode | hit@1 | recall@10 | MRR@10 | nDCG@10 | subclass@10 | ms |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| BM25 only | 0.892 | 0.975 | 0.928 | **0.717** | 0.953 | **1** |
| Bi-encoder only | 0.817 | 0.933 | 0.853 | 0.540 | 0.970 | 42 |
| **Hybrid** (α = 0.5) | **0.925** | **0.983** | **0.947** | 0.716 | 0.970 | 39 |

Worth reading carefully rather than skipping to the bold row. **BM25 alone beats
the bi-encoder alone on every accuracy metric**, and does it in 1 ms instead of
42. That is not the usual story about semantic search, and it is not an accident:
patent claims are written in deliberately precise language where a term of art is
not interchangeable with its synonym, and a general-purpose sentence encoder
trained on web text has never seen most of this vocabulary.

The hybrid still wins where it counts — hit@1 and MRR — so it is the default. But
it wins by *adding* semantics to a strong lexical baseline, not by replacing it,
and on nDCG@10 it is a tie. Anyone starting this problem by reaching for
embeddings alone would ship something worse than `BM25` in 50 lines, which is the
main reason the α parameter is exposed and the modes are measured separately.

---

## 4. Part 3: two-phase search

**Why this enhancement.** Phase one embeds the query and every chunk
*independently*, which is exactly what makes it fast enough to scan a corpus —
and exactly what limits it. A bi-encoder can tell that a claim is about wheel
bearings without noticing that the query wants the bearing preloaded while the
candidate describes it free-floating. A cross-encoder reads query and candidate
together, so every token attends to both sides. It is far too slow to run over
30,000 chunks, which is the whole reason it runs second, over the ~100
candidates phase one already found.

**Implementation.** `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores the top 100,
and the final ranking is `blend × phase1 + (1 − blend) × cross_encoder`.

120 queries. The cross-encoder is scored once per query and the weights are
recombined from those scores, so sweeping five blends costs one pass.

| Blend | hit@1 | recall@10 | MRR@10 | nDCG@10 |
|---|:---:|:---:|:---:|:---:|
| 1.0 — phase 1 only | **0.933** | **0.983** | **0.951** | **0.717** |
| 0.7 — the default when enabled | 0.917 | 0.983 | 0.943 | 0.675 |
| 0.5 | 0.917 | 0.975 | 0.938 | 0.640 |
| 0.3 | 0.858 | 0.975 | 0.899 | 0.589 |
| 0.0 — pure cross-encoder | 0.808 | 0.933 | 0.846 | 0.521 |

**The result, stated plainly: on this evaluation the off-the-shelf reranker does
not beat phase one at any blend, and the more weight it gets, the worse the
ranking.** So reranking ships **off by default**, and `0.7` is the setting used
when it is switched on.

I would rather report that than tune until a table looks good. Three things are
worth saying about it.

*It is not a truncation bug.* That was my first hypothesis — a ~700-character
abstract plus a claim overflowing the 512-token budget would silently cut the
candidate in half. I measured it: the median pair is 144 tokens, the longest
334. Nothing is being truncated. The model is simply out of domain — MS MARCO
trains on short web questions against passages, and a patent abstract matched
against formal claim language is a different task.

*An earlier run said the opposite, and it was noise.* At 40 queries the sweep
showed `blend = 0.7` beating phase one on hit@1 (0.975 vs 0.950). At 120 queries
that reversed. With ~120 binary trials the standard error on hit@1 is about
2.4 points, so differences of that size are not real. The sample size is now the
same across every table for exactly this reason.

*The evaluation is biased against the reranker.* Relevance here means "came from
the same document", and abstract and claims share drafting vocabulary, which is
precisely what the lexical half of phase one already exploits. A cross-encoder
optimises topical relevance, which this proxy does not reward. That does not
rescue the result, but it does mean the honest conclusion is "not demonstrated
on this proxy", not "cross-encoders do not work for patents".

**Cost.** Phase 2 adds roughly 5 s per query for 100 candidates on this CPU
(4.5-6.7 s across runs) against ~65 ms for phase 1. That ratio is the argument for two-phase search in one line:
you cannot afford this model over a corpus, you can afford it over a shortlist.
On a GPU it is roughly 50 ms; ONNX export and a distilled reranker are the
standard next steps.

**What I would do next**, and the reason the pipeline is built this way: fine-tune
the reranker on in-domain pairs — the other enhancement in the brief, which this
one sets up. Positive pairs are free here (a patent's abstract against its own
claims, or claims within a family). The hard negatives are the valuable part,
and this evaluation already produces them: same-subclass claims that phase one
ranks in the top 10 and that are not relevant. The measurement harness is the
prerequisite for that work, which is why building it mattered more than getting
a green number out of a pretrained model.

---

## 5. Data handling decisions

The brief asks that these be stated explicitly.

* **A patent is dropped only if it lacks `doc_number`, `title`, or any claims.**
  No patent in this sample is dropped for that reason — all 640 have all eight
  fields present.
* **Patents with an empty `detailed_description` are kept.** 119 of 640 (18.6%)
  have a description that is entirely empty strings. They still have a title, an
  abstract and claims, which is everything claim mapping needs; discarding a
  fifth of the corpus would be an unforced loss. They are flagged
  `has_description=False`, contribute no paragraph chunks, and are labelled in
  the UI.
* **Presence and content are counted separately.** A field that exists but holds
  `[""]` is reported as empty, never as missing.
* **Canceled claims are dropped**; they have no legal effect.
* **Duplicate claims across patents are kept.** Identical claims in different
  filings are a genuine prior-art signal, not noise.

`python -m patentsearch.cli stats` prints the full report.

---

## 6. Part 2: scale

[`scale/DESIGN.md`](scale/DESIGN.md) covers the 10M-patent system: components,
pipelines, a Postgres schema to start from, error handling, observability, and
costs (**under $100** of compute for the one-off backfill, **~$3,800/month**
steady state, about **$0.0013/query**).

The proof of concept is the ingestion control plane — the part that decides
whether a backfill is operable, since embedding models and vector stores are
commodities but knowing *which of 200,000 shards failed and why* is what you get
paged about.

```bash
python -m scale.queue seed
python -m scale.dashboard                                 # terminal 1 -> :5001
python -m scale.queue run --workers 4 --fail-rate 0.15    # terminal 2
```

Atomic job claiming across 4 workers, bounded retries with exponential backoff,
a dead-letter state, per-shard reconciliation counters, and a live dashboard
reading real job state. Failures are injected on purpose so the retry and
dead-letter paths are visible rather than merely described.

Running it surfaced a real scale bug worth having found early: the sharded
pipeline produces **31,325** chunks where the single-process build produces
**30,860**. Boilerplate detection needs to see a paragraph repeat across ≥5
patents, and a 10-patent shard cannot. Any cross-document rule — boilerplate,
family dedup, IDF — has to run as a second global pass, not inside the per-shard
worker.

---

## 7. Demo script

Two minutes, in this order:

1. `python -m patentsearch.cli stats` — the ingest report. Eight defects, counted.
2. Web UI: search *"tire tread with silica compound for wet grip"*. Point at the
   claim-level evidence under each patent and the `lex / sem` breakdown.
3. Add the `B60B` class filter and an abstract keyword — watch **chunks scored**
   drop from 10,411 to a few hundred.
4. Type `20240051333` — the UI switches to prior-art mode and queries with that
   patent's own independent claims.
5. Tick **Cross-encoder rerank** on the same query to show phase 2 and its cost.
6. `python -m scale.dashboard` beside `python -m scale.queue run --workers 4
   --fail-rate 0.4` — shards move through the queue, failures retry, some
   dead-letter.

---

## 8. Honest limitations

* **The evaluation is a surrogate.** Abstract-to-own-claims retrieval needs no
  annotation, but it measures matching an invention to *its own* claims, which
  is easier than finding *other* patents that read on it. The numbers compare
  configurations against each other; they are not prior-art accuracy. Real
  examiner citations from the USPTO would be the fix.
* **640 patents is not 10M.** Everything here fits in memory, and several
  choices that are optimal at this size — exhaustive scan, pre-filtering,
  corpus-wide boilerplate detection — invert at scale. `DESIGN.md §7` says where.
* **Long claims truncate.** The encoder stops at 512 tokens; the longest claim
  here is 4,829 characters, so its tail is invisible to semantic search.
* **The reranker is out of domain.** `ms-marco-MiniLM` is trained on web search,
  not patent claim language. Fine-tuning it on claim/citation pairs is the
  obvious next step and the one I would take first.
* **No patent-family deduplication.** Continuations repeat claims almost
  verbatim, so a top-10 can contain several versions of one invention.
