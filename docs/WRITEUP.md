# Patent Claim Search: full write-up

The complete version of the [README](../README.md). Run all commands from the repo root.

My submission for the Thinkstruct software engineering co-op take-home.

I built a search engine over the 640 US vehicle patent applications in the
provided dataset. You give it a description of an invention, a claim, or a patent
number, and it returns the **individual claims** most likely to read on it.

Everything below is real output from running the code in this repo.

**Contents**

| | |
|---|---|
| [How to run it](#how-to-run-it) | install and four commands |
| [Part 1 — the search engine](#part-1--the-search-engine) | what it does, with examples |
| [Fixing the data](#fixing-the-data--the-part-that-mattered-most) | eight defects I found and repaired |
| [Hybrid filters and timing](#hybrid-filters-and-how-long-they-take) | the filters, and what they cost |
| [Part 2 — running this at scale](#part-2--running-this-at-scale) | design doc + working pipeline demo |
| [Part 3 — two-phase search](#part-3--two-phase-search) | the enhancement I picked |
| [How I handled messy data](#how-i-handled-messy-data) | my choices, stated explicitly |
| [What I'd do next](#what-id-do-next) | limitations |

---

## How to run it

```bash
pip install -r requirements.txt
python -m patentsearch.api           # then open http://127.0.0.1:5000
```

**There's no build step — I've committed the prebuilt index.** Embedding the
30,860 pieces of text takes about 10 minutes on a CPU, so rather than make you
wait for it I've included the result (`index_cache/`, 45 MB). Startup is a few
seconds.

If you'd rather build it yourself, delete `index_cache/` and run
`python -m patentsearch.cli build`. The cache filename is a hash of the text
being embedded, so it regenerates automatically if anything in the ingest
pipeline changes — it can't go stale on you.

The first run downloads the embedding model from HuggingFace (~90 MB). The Part 3
reranker (another ~90 MB) downloads the first time you use `--rerank`.

Four commands cover everything:

| Command | What it does |
|---|---|
| `python -m patentsearch.cli stats` | Prints my data-cleaning report. Runs in 2 seconds, no models needed — **the quickest way to see what I did.** |
| `python -m patentsearch.cli search "..."` | Search from the terminal. |
| `python -m patentsearch.api` | Web UI + JSON API. |
| `python -m eval.evaluate` | Regenerates the evaluation tables, into [`eval/results.md`](../eval/results.md). This one does build its own two smaller indexes, so allow 15 minutes or more on a CPU, since it compares a cleaned corpus against an uncleaned one. |

---

## Part 1 — the search engine

### The problem I chose to solve

> **Given a description of an invention, an existing claim, or a patent number,
> find the individual claims most likely to read on it — under the constraints a
> patent examiner actually works with.**

The key decision I made is that **search returns claims, not documents.** An
examiner checking novelty needs to know *"claim 7 of US20240109369 covers this"*,
not *"this 40-page filing is somewhat related"*. So I index each claim and each
description paragraph separately, then group them back under their patent for
display, showing the specific claims that matched as evidence.

### How it works

Two scoring methods, combined:

- **BM25** — classic keyword scoring. I wrote this myself (~50 lines of numpy)
  rather than pulling in a library.
- **Semantic similarity** — sentence embeddings from `all-MiniLM-L6-v2`, so a
  query matches claims that mean the same thing in different words.

Each result shows both scores (`lex` and `sem`) so you can see *why* it matched.

### Example: plain English query

```
$ python -m patentsearch.cli search "tire tread with silica compound for wet grip" -n 3

20 chunk hits from 10,411 candidates in 34 ms   [filters: none]

 1. TIRE COMPRISING A DUAL-LAYER TREAD
    US20250042202  |  B60C1100FI  |  filed 2025-02-06  |  score 0.916
      - Claim 6 (depends on 4)  [lex 1.00 / sem 0.49]
        The pneumatic tire of claim 4 or 5 , wherein the wet traction of the second
        tread compound is higher than the wet traction of the first tread...
      - Claim 4 (independent)  [lex 0.63 / sem 0.48]
        a first layer comprising a first tread compound having a loss modulus E″ a
        second layer comprising a second tread compound having a loss modulus E″...

 2. SUSTAINABLE TIRE
    US20240109369  |  B60C100FI  |  filed 2024-04-04  |  score 0.751
      - Claim 5 (depends on 1)  [lex 0.50 / sem 0.63]
        The tire according to claim 1 , wherein said tread rubber composition
        comprises from 50 phr to 160 phr of bio-based...
      - Claim 6 (depends on 5)  [lex 0.46 / sem 0.58]
        The tire according to claim 5 , wherein said silica is selected from rice
        husk ash silica and sugarcane ash...

 3. HIGH MILEAGE RUBBER COMPOSITION FOR A RADIAL MEDIUM TRUCK (RMT) TIRE TREAD
    US20250108663  |  B60C100FI  |  filed 2025-04-03  |  score 0.744
      - Claim 5 (depends on 1)  [lex 0.53 / sem 0.59]
        The tire tread of claim 1 , wherein the rubber composition comprises no
        more than 2 phr...
```

Note that it labels each claim as independent or dependent, and says which claim
it depends on. That information was not in the source data — I reconstructed it
(see the next section).

### Example: prior art for an existing patent

Give it a document number and it uses that patent's **own independent claims** as
the query, excluding the patent itself from the results:

```
$ python -m patentsearch.cli patent 20240051333 -n 3

prior art for US20240051333: "SPOKE" (B60B104FI)

20 chunk hits from 10,411 candidates in 47 ms   [filters: none]

 1. CARBON FIBER REINFORCED THERMOPLASTIC SPOKE AND MANUFACTURING METHOD FOR THE SAME
    US20240208263  |  B60B502FI  |  filed 2024-06-27  |  score 0.456
      - Claim 4 (depends on 3)  [lex 0.20 / sem 0.67]
        The spoke as claimed in claim 3 , wherein the spoke has a thread formed on a
        peripheral surface of the tube of one of the at least one connecting unit...

 2. REINFORCED-RUBBER SPOKE FOR A NON-PNEUMATIC TIRE
    US20240092123  |  B60C714FI  |  filed 2024-03-21  |  score 0.434
      - Claim 13 (independent)  [lex 0.12 / sem 0.71]
        an annular tread for contacting ground; a shearband supporting the tread; and
        a connecting structure for connecting the shearband to a wheel hub, the
        connecting structure comprising a plurality of a reinforced-rubber spokes...

 3. WHEEL ASSEMBLY
    US20240239136  |  B60B1900FI  |  filed 2024-07-18  |  score 0.432
      - Claim 17 (dependent, parent unrecoverable)  [lex 0.12 / sem 0.71]
        wherein a plurality of spokes are provided at an outer peripheral surface of
        the driving body and arranged along a driving circumferential direction...
```

Look at the `lex` scores here — 0.12 to 0.20, i.e. almost no keyword overlap. All
three results were found by meaning alone. This is the case where the semantic
half earns its keep.

### The web UI

`python -m patentsearch.api` serves a single-page interface at
`http://127.0.0.1:5000`. It's one HTML file with no build step, so there's no npm
install to fight with. You can type a query or a patent number (it detects a bare
document number and switches to prior-art mode automatically), set the filters,
and see the matched claims with their scores.

---

## Fixing the data — the part that mattered most

Before writing any search code, I profiled all 640 patents. **The JSON has been
damaged by whatever XML parser produced it**, in ways that break exactly the text
search depends on. Embedding a broken corpus with a good model just gives you
confident nonsense, so I spent most of my time here.

I found eight distinct problems. Every one is verified with a count, and every
fix is counted too, so the effect is measurable rather than assumed:

| # | What's wrong | How much | What I did |
|---|---|---|---|
| 1 | **Reference numerals fused into words** — `"the first cover element13is arranged"` | 14,313 texts — 72% of all description paragraphs | Split into `element 13 is`. **Split, not delete** — see below. |
| 2 | **Canceled claims still present** — `"1 - 21 . (canceled)"` | 167 of 10,578 | Dropped. They have no legal effect. |
| 3 | **Claim 1 has no preamble** — it starts mid-sentence: `"a rim body formed in a cylindrical shape;"` | 585 of 640 first claims | Reconstructed — see below. |
| 4 | **Boilerplate repeated across filings** — `"Variations in the present invention are possible…"` | 92 paragraphs, 475 copies | Fingerprinted and dropped. It matches almost any query in the domain. |
| 5 | **Fields that exist but are empty** | 119 of 640 patents (18.6%) have an all-empty description | Kept and flagged, not dropped — see [my choices](#how-i-handled-messy-data). |
| 6 | **Invisible Unicode characters** — `U+2062` INVISIBLE TIMES and friends | 403 occurrences | Stripped. These silently glue two words into one and you can't see them. |
| 7 | **Claim numbers left in the text** — `"2 . The tire assembly of…"` | 7,190 claims | Parsed out into proper metadata. |
| 8 | **Unmatched brackets** — `"a semicircular plate ("` | 175 claims, 91 paragraphs | Removed the orphan brackets. The parser deleted what was inside them. |

### Two of these were more interesting than they looked

**Why I split the fused numerals instead of deleting them.** The obvious fix is
to delete the stray digits. I didn't, because this dataset is about wheels and
tyres: deleting digits turns the tyre size `125/65R19` into `125/65R`, destroying
a real search term. Splitting loses nothing, and since my tokeniser ignores
standalone numbers, BM25 gets the benefit anyway.

**The missing preambles can be recovered from the patent itself.** The easy fix
is to paste the title on the front, but titles are often a bare word like
`"SPOKE"`. Then I noticed the *dependent* claims survived intact, and they name
the invention in the patent's own words: `"2 . The tire assembly of claim 1
wherein…"`. So I mine the most common phrase they use to refer back, and rebuild
the independent claims as `"A tire assembly, comprising:"`. **1,518 claims get a real preamble
this way**, and only 339 fall back to the title.

I also recovered the missing claim numbers from list position — claim numbers run
in sequence and the JSON preserves order, so a gap can be read off its
neighbours. That took claims with a known number from 69% to **91%**, and the
result is correctly ordered in 580 of the 582 patents that have claim numbers.

That fix then exposed a subtler bug in my own first attempt. Claims that lost
their number *also* lost their opening line, so `"wherein the passageway includes
a tube…"` looks like an independent claim but is really a dependent one with its
head cut off. Adding a preamble to those would have been actively wrong. Once I
detected and labelled them separately, independent claims per patent dropped from
an implausible 5.2 to **3.1**, which is what real patents look like.

**One rule I held throughout: the text shown to the user is the text that was
filed.** Every chunk stores two versions — a verbatim one for display and a
cleaned one for searching. In a legal product you can't quietly reword a claim.
The only exception is those orphan brackets, which the applicant never filed
either.

### The cleaning report

```
$ python -m patentsearch.cli stats

Patents
    seen                                        640
    kept                                        640
    dropped (a required field was missing)        0
    kept but with no description text           119

Claims
    seen                                     10,578
    dropped (canceled)                          167
    numbered in the source                    7,190
    number recovered from list position       2,336
    dependent, lead-in unrecoverable          1,350
    indexed                                  10,411
    preamble rebuilt from dependent claims    1,518
    preamble fell back to the title             339

Description paragraphs
    slots in source JSON                     42,040
    dropped (empty string)                   20,819
    dropped (under 100 chars)                   937
    dropped (cross-document boilerplate)        475
    indexed                                  19,809

Repairs applied to indexed text
    texts with fused reference numerals      14,313
    texts with invisible characters              17
    texts with orphan parentheses               263
    distinct boilerplate paragraphs found        92
```

### Was the cleaning worth it? I measured it

I built the index twice — once from the raw JSON, once cleaned — and ran the same
queries through both. On **claims**:

| Corpus | hit@1 | recall@10 | MRR@10 | nDCG@10 |
|---|:---:|:---:|:---:|:---:|
| Raw JSON | 0.908 | 0.975 | 0.936 | 0.699 |
| **Cleaned** | 0.925 | 0.983 | 0.947 | 0.716 |

Everything improves, but I won't oversell it: with 120 queries the standard
error on hit@1 is about 2.4 points (a 95% margin of roughly ±5), so a 1.7-point gain is inside the noise.

The claims are also the wrong place to look, because none of them have
fused numerals, while **72% of description paragraphs** do. Running the same
comparison on descriptions (BM25 only, 99 queries):

| Corpus | hit@1 | recall@10 | MRR@10 | nDCG@10 |
|---|:---:|:---:|:---:|:---:|
| Raw JSON | 0.828 | 0.899 | 0.852 | 0.622 |
| **Cleaned** | 0.818 | 0.899 | 0.851 | **0.689** |

**+6.7 points of nDCG@10**, with recall unchanged and hit@1 one point lower. That shape tells you
what the cleaning actually does: it doesn't find documents that were previously
unfindable, it stops junk — boilerplate, figure captions, mangled tokens — from
taking up slots in the top 10. Which is the thing a user actually notices.

This was a bigger gain than any retrieval change I made.

---

## Hybrid filters, and how long they take

The brief asked for three filters, and I added a fourth I found useful:

- **classification code prefix** — `B60B` for vehicle wheels
- **keywords in the title or abstract**
- **an exact title**
- **independent claims only** — examiners usually start there

Example, combining a semantic query with two filters:

```
$ python -m patentsearch.cli search "spoke fastening to the rim" --class B60B --abstract-keyword rim -n 3

20 chunk hits from 1,092 candidates in 19 ms   [filters: class=B60B, abstract~rim]

 1. VEHICLE WHEEL RIM
    US20240300262  |  B60B104FI  |  filed 2024-09-12  |  score 0.946
      - Claim 16 (depends on 15)  [lex 0.94 / sem 0.61]
        The rim according to claim 15 , wherein said engagement surface is in a spoke
        nipple connected to said spoke and said spoke nipple is an external spoke...

 2. V-SHAPED WHEEL SPOKE
    US20240399787  |  B60B102FI  |  filed 2024-12-05  |  score 0.946
      - Claim 8 (depends on 6)  [lex 0.98 / sem 0.58]
        The V-shaped wheel spoke according to claim 6 , wherein the fastening cap and
        the connection part are integrally formed as a single piece by carbon fiber...
```

(Output trimmed.) The filter took the search from 10,411 candidates down to 1,092.

### Timing, with and without the filters

The brief asked me to time this. Here's the measurement — **scan** is the actual
searching, **end-to-end** includes embedding the query:

| Filter | chunks scored | scan ms | end-to-end ms |
|---|:---:|:---:|:---:|
| none | 10,411 | 10.8 | 65 |
| `B60B` | 4,782 | 6.7 | 72 |
| `B60C` | 5,209 | 7.1 | 67 |
| `B60B` + abstract keyword *spoke* | 355 | **1.9** | 61 |
| title keyword *tire* | 4,043 | 5.8 | 68 |
| independent claims only | 1,984 | 3.8 | 62 |
| *the naive way, same filter* | 10,411 | 11.9 | 77 |

### What I did to make it fast, and what I noticed

**I apply the filters before scoring, not after.** The naive version — which I
also timed, on the last row — scores all 10,411 claims and then throws away
whatever fails the filter. Doing it the other way round makes the scan **6×
faster** (11.9 ms → 1.9 ms). So a search gets *cheaper* the
more specific the examiner is, rather than more expensive.

Three things made that possible:

1. **I store the patents sorted by classification code.** A prefix like `B60B` is
   then just a range, found with two binary searches, instead of a test applied
   to every row.
2. **An offsets array maps each patent to its rows**, so a patent filter turns
   into row numbers without scanning anything.
3. **Embeddings are pre-normalised float32**, so the similarity search is a
   single matrix multiply over just the candidates — and when the candidates are
   a contiguous range it doesn't even need to copy them.

**But look at the end-to-end column, because that's the more useful finding.**
It's flat — the differences there are just noise. At this corpus size the query
is limited by *embedding the query* (~55 ms on a CPU, the same no matter what
follows), not by the search. A 9 ms saving vanishes into it.

I could have reported only the scan number and implied a 6× speedup a user can't
feel, or only the end-to-end number and hidden a real improvement. Both would
have been misleading, so the table shows both.

That ratio also tells you when the work pays off. The scan grows with the corpus
and the embedding doesn't: at 640 patents the scan is about a sixth of the query,
but at 10M patents it dominates completely and pre-filtering becomes the whole
game. The cheaper win at *this* size is different — cache query embeddings, since
examiners re-run near-identical searches all day.

### Does combining BM25 and embeddings actually help?

I checked instead of assuming:

| Mode | hit@1 | recall@10 | MRR@10 | nDCG@10 | ms |
|---|:---:|:---:|:---:|:---:|:---:|
| BM25 only | 0.892 | 0.975 | 0.928 | **0.717** | **1** |
| Embeddings only | 0.817 | 0.933 | 0.853 | 0.540 | 93 |
| **Both (50/50)** | **0.925** | **0.983** | **0.947** | 0.716 | 80 |

**BM25 on its own beats the embeddings on their own, on every measure in
this table, and does it in 1 ms instead of 93.** That surprised me, but it makes sense:
patent claims use deliberately precise language where a term of art isn't
interchangeable with its synonym, and a general-purpose sentence model trained on
web text has never seen most of this vocabulary.

The combination still wins where it counts — top-1 and MRR — so it's the default.
But it wins by *adding* meaning to a strong keyword baseline, not by replacing it.
Anyone who started this problem by reaching straight for embeddings would have
shipped something worse than 50 lines of BM25.

---

## Part 2 — running this at scale

[**`scale/DESIGN.md`**](../scale/DESIGN.md) is the write-up: the components, the
pipelines, a Postgres schema to start from, how errors are handled, what to
monitor, and a cost breakdown. The headline numbers for 10M patents (≈500M
searchable chunks):

- **under $100** of compute for the one-off backfill — the surprise is that
  embedding the entire US patent corpus is cheap
- **~$3,800/month** to run, which is about **$0.0013 per query**
- the number that drives the architecture: those embeddings are 768 GB as
  float32, 192 GB as int8, or **24 GB compressed** — that single choice decides
  whether the index fits on three machines or thirty

It also has an honest section on what will break, including the one I think is
most likely to bite: pre-filtering is strictly better at 640 patents but *not* at
500M, because an approximate index can't seek into an arbitrary subset. At scale
you need a planner that pre-filters for narrow constraints and post-filters for
broad ones.

### What I built as the proof of concept

I picked the **ingestion pipeline's control plane**, because that's the part that
decides whether a 10M-patent backfill is actually operable. Embedding models and
vector databases are commodities; knowing *which of 200,000 shards failed, why,
and whether it's safe to retry* is what you get paged about at 2am.

It's a SQLite job queue with real workers:

```bash
python -m scale.queue seed
python -m scale.dashboard                                 # terminal 1 → :5001
python -m scale.queue run --workers 4 --fail-rate 0.35    # terminal 2
```

```
$ python -m scale.queue run --workers 4 --fail-rate 0.35

  pending  64  done   0  dead  0
  ...
  pending   0  done  61  dead  3

64 shards
  dead        3
  done       61

  records ingested   610
  chunks produced    29,792
  mean shard time    206 ms
  total attempts     86 (retries included)

  dead letter queue (3):
    patents_ipa240509.json  simulated transient failure (malformed XML entity)
```

(Output trimmed.) 86 attempts for the 61 shards that finished, so 25 failures
were retried and recovered. The other 3 gave up after three tries and landed in the dead-letter queue with their error message
attached. `python -m scale.queue requeue` puts them back. There's also a live
dashboard on `:5001` reading the same database, so you can watch shards move
through pending → running → done while failures retry.

I inject failures on purpose (`--fail-rate`) so the retry and dead-letter paths
are actually exercised, rather than just described in a document.

**Running it found a real bug I'd otherwise have shipped.** The sharded pipeline
produced 31,325 chunks where the single-process build produces 30,860. The reason:
detecting repeated boilerplate needs to see a paragraph appear across ≥5 patents,
and a 10-patent shard can't. Any cross-document rule — boilerplate, duplicate
detection, IDF — has to run as a second global pass, not inside the per-shard
worker. That's exactly the kind of thing that never pages anyone and just shows
up as "search feels worse this quarter", so I'm glad the PoC surfaced it. It's
written up in the design doc.

---

## Part 3 — two-phase search

### Why I picked this one

Phase one embeds the query and every claim *separately*. That's what makes it
fast enough to scan a whole corpus, and it's also its limit: it can tell that a
claim is about wheel bearings without noticing that my query wants the bearing
*preloaded* while the claim describes it free-floating.

A cross-encoder reads the query and the claim *together*, so every word can
attend to both sides. It's far too slow to run over 30,000 claims — which is
precisely why it runs second, over the ~100 candidates phase one has already
narrowed down to. That two-stage shape is the standard answer, and I wanted to
build it and find out whether it earns its cost here.

I use `cross-encoder/ms-marco-MiniLM-L-6-v2`, and the final ranking is
`blend × phase1 + (1 − blend) × cross_encoder`.

```
$ python -m patentsearch.cli search "non-pneumatic tire with polymeric spokes" --rerank -k 10 -n 2

10 chunk hits from 10,411 candidates in 3842 ms (retrieve 35 + rerank 3805)   [filters: none]

 1. NON-PNEUMATIC TIRE WITH Y-SHAPED SPOKE STRUCTURE
    US20240326516  |  B60C714FI  |  filed 2024-10-03  |  score 0.982
      - Claim 11 (independent)  [lex 0.90 / sem 0.75 / ce +5.23]
        a plurality of spokes positioned between a shear band and a hub, wherein the
        plurality of spokes each have a Y-shaped architecture composed of: a first
        side comprising a first leg and a second leg extending along the same plane...
      - Claim 15 (independent)  [lex 0.86 / sem 0.75 / ce +5.29]
        a first set of spokes extending between a shear band and a hub, wherein the
        spokes of the first set have three legs positioned in a Y-shaped architecture...

 2. NON-PNEUMATIC TIRE
    US20250050683  |  B60C714FI  |  filed 2025-02-13  |  score 0.877
      - Claim 4 (depends on 1)  [lex 0.83 / sem 0.71 / ce +5.75]
        The non-pneumatic tire according to claim 1 , wherein the supporting elements
        are rubber spokes comprising cords extending within the rubber...
```

Note the timing split: **35 ms to retrieve, 3,805 ms to rerank.** That ratio is
the whole argument for two-phase search in one line — you can't afford this model
over a corpus, but you can afford it over a shortlist.

### The result, reported as I measured it

I swept the blend weight across 120 queries:

| Blend | hit@1 | recall@10 | MRR@10 | nDCG@10 |
|---|:---:|:---:|:---:|:---:|
| 1.0 — no reranking | **0.933** | **0.983** | **0.951** | **0.717** |
| 0.7 — my default when it's on | 0.917 | 0.983 | 0.943 | 0.675 |
| 0.5 | 0.917 | 0.975 | 0.938 | 0.640 |
| 0.3 | 0.858 | 0.975 | 0.899 | 0.589 |
| 0.0 — cross-encoder alone | 0.808 | 0.933 | 0.846 | 0.521 |

The 1.0 row differs slightly from the earlier hybrid row because this sweep
re-sorts the hits, which can reorder tied scores.

**The off-the-shelf reranker doesn't beat phase one on my evaluation, at any
weight, and the more I trust it the worse it gets.** So reranking ships turned
off, and `--rerank` is opt-in.

I'd rather report that than tune until a table looks good. Three things are worth
saying about it:

**It isn't a truncation bug.** That was my first theory — a 700-character
abstract plus a claim could overflow the model's 512-token limit and silently cut
the claim in half. I measured it: the median pair is 144 tokens, the longest 334.
The token limit is never reached, because the code already cuts each claim at
1,200 characters, and only 263 of the 10,411 claims are longer. The model is simply out of its domain. MS MARCO
trains on short web questions against passages; a patent abstract against formal
claim language is a different problem.

**An earlier run of mine said the opposite, and it was noise.** At 40 queries the
sweep showed `blend = 0.7` *beating* phase one (hit@1 0.975 vs 0.950). At 120
queries it reversed. With ~120 yes/no trials the standard error on hit@1 is
about 2.4 points (roughly ±5 at 95%), so a difference that size means nothing. I now use the same
sample size across every table for this reason.

**My evaluation is biased against the reranker.** "Relevant" here means "came
from the same patent", and an abstract shares drafting vocabulary with its own
claims — which is exactly what the keyword half of phase one already exploits. A
cross-encoder optimises topical relevance, which my proxy doesn't reward. That
doesn't rescue the result, but it does mean the honest conclusion is "not
demonstrated on this proxy", not "cross-encoders don't work for patents".

**What I'd do next, and why this was still the right thing to build:** fine-tune
the reranker on in-domain pairs — which is the other enhancement in the brief,
and this one sets it up. Positive pairs are free here (a patent's abstract
against its own claims). The hard negatives are the valuable part, and this
evaluation already produces them: same-subclass claims that phase one ranks in
the top 10 and that aren't actually relevant. The measurement harness is the
prerequisite for that work, which is why building it mattered more to me than
getting a green number out of a pretrained model.

### How I measured any of this

There are no relevance labels in the dataset, so I built a proxy: **use each
patent's abstract as the query, and treat that patent's own claims as the correct
answers.** An abstract and its claims describe one invention in deliberately
different registers — plain summary versus formal claim language — so linking
them is the same abstract-to-claim alignment that prior-art search relies on, and
it needs no hand-labelling. I only ever search claims, so the abstract itself is
never in the searchable set.

Its limits, plainly: matching an invention to its *own* claims is easier than
finding *other* patents that read on it. **Use these numbers to compare
configurations against each other, not as prior-art accuracy.** Real examiner
citations from the USPTO would be the proper fix and it's the first thing I'd add.

Everything is in [`eval/results.md`](../eval/results.md), regenerated by
`python -m eval.evaluate`.

---

## How I handled messy data

The brief asked me to state these choices explicitly.

- **I drop a patent only if it has no `doc_number`, no `title`, or no claims.**
  No patent in this dataset is dropped for that reason — all 640 have all eight
  fields present.
- **I keep the 119 patents with an empty `detailed_description`** (18.6% of the
  dataset). They still have a title, an abstract and claims, which is everything
  claim mapping needs, so throwing away a fifth of the corpus would be a
  self-inflicted loss. They're flagged `has_description=False`, contribute no
  paragraphs, and are labelled in the UI.
- **I count "field is missing" and "field is empty" separately.** A field that
  exists but holds `[""]` is reported as empty, never as missing.
- **I drop canceled claims** (167). They have no legal effect.
- **I keep claims that are duplicated across patents.** Identical claims in
  different filings are a genuine prior-art signal, not noise.

---

## What I'd do next

Honest limitations, in the order I'd tackle them:

1. **Get real relevance labels.** My evaluation compares configurations but can't
   tell me whether actual prior art is being found. USPTO examiner citations are
   free and would fix this.
2. **Fine-tune the reranker** on in-domain pairs (see Part 3).
3. **Handle long claims.** The encoder stops at 256 tokens and the longest claim
   here is 4,829 characters, so its tail is invisible to semantic search. Sliding
   windows fix it at the cost of more vectors.
4. **Deduplicate patent families.** Continuations repeat claims almost verbatim,
   so a top-10 can contain several versions of one invention.
5. **Cache query embeddings.** The cheapest available latency win at this size,
   since ~55 ms of every 65 ms query is embedding the query text.

And the general caveat: **640 patents is not 10M.** Several choices that are
optimal here — exhaustive scanning, pre-filtering, corpus-wide boilerplate
detection — invert at scale. `scale/DESIGN.md §7` says where and why.

---

## Where things are

```
patentsearch/
  clean.py      the eight text repairs, one function each, all counted
  corpus.py     JSON -> patents + claims/paragraphs; the missing-data decisions
  index.py      BM25 postings, embeddings, and the filter indexes
  search.py     hybrid scoring + pre-filtering
  rerank.py     Part 3: the cross-encoder second phase
  cli.py        command line
  api.py        Flask API
web/index.html  the whole UI, one file, no build step
scale/
  DESIGN.md     Part 2: the 10M-patent system, with costs
  queue.py      Part 2 PoC: job queue with retries and dead-letter
  dashboard.py  Part 2 PoC: live status dashboard
  Dockerfile    containerised query service
eval/
  evaluate.py   the harness behind the evaluation tables
  results.md    its output
data/           the 640-patent sample, committed so results reproduce
index_cache/    prebuilt embeddings, committed so there's no build step
```

Built with Python, numpy, sentence-transformers and Flask. No vector database or
search engine dependency — BM25, the filter indexes and the ranking are all
written out in this repo, which felt like the point of the exercise.
