# Scaling the search engine to 10M patents

Part 1 holds 640 patents in memory and rebuilds from JSON in a couple of
minutes. This describes what has to change at 10 million, what it costs, and
what will hurt. It is written so that someone joining next week can pick a
component and start building.

The design principle throughout: **keep the query path boring and push all the
difficulty into the ingest path.** Ingest is retryable and runs offline. The
query path is what a lawyer is waiting on.

---

## 1. Sizing

Measured on the 640-patent sample and extrapolated:

| Quantity | Per patent | At 10M patents |
|---|---:|---:|
| Source JSON/XML | 25 KB | **250 GB** (~60 GB compressed) |
| Indexable chunks (claims + abstract + paragraphs) | 48 | **~500M chunks** |
| Embeddings, fp32 @ 384-dim | 74 KB | **768 GB** |
| Embeddings, int8 | 18 KB | **192 GB** |
| Embeddings, PQ (48 bytes/vector) | 2.3 KB | **24 GB** |

The jump from 768 GB to 24 GB is the single most important number in this
document. It decides whether the vector index fits in RAM on three machines or
thirty. Quantisation is not an optimisation to do later; it is a design input.

---

## 2. Components

```
                    ┌──────────────────┐
  USPTO bulk XML ──▶│  raw store (S3)  │  immutable, versioned, one key per shard
   (weekly)         └────────┬─────────┘
                             │  job per shard
                    ┌────────▼─────────┐
                    │   job queue      │  SQS / Postgres queue  ◀── the PoC in queue.py
                    └────────┬─────────┘
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        parse workers   parse workers   parse workers      (stateless, autoscaled)
              │  clean.py runs here, unchanged
              ▼
      ┌───────────────┐        ┌────────────────────┐
      │   Postgres    │        │  embedding workers │  GPU, batched
      │  patents      │        └─────────┬──────────┘
      │  chunks       │                  │
      │  ingest_jobs  │                  ▼
      └───────┬───────┘        ┌────────────────────┐
              │                │   vector index     │  Qdrant / pgvector
              │                │   HNSW + payload   │  partitioned by CPC section
              │                └─────────┬──────────┘
              └────────────┬─────────────┘
                           ▼
                  ┌─────────────────┐     ┌──────────────┐
                  │  query service  │◀───▶│ Redis cache  │
                  │  (Flask, part 1)│     └──────────────┘
                  └────────┬────────┘
                           ▼
                  ┌─────────────────┐
                  │  rerank service │  cross-encoder on GPU, top-100 only
                  └─────────────────┘
```

Nothing here is exotic on purpose. Every box is a managed service or a stateless
container, so the on-call surface is the queue and the vector index.

### Postgres schema (start here)

```sql
CREATE TABLE patents (
    doc_number      TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    abstract        TEXT,
    classification  TEXT NOT NULL,
    filing_date     DATE,
    source_shard    TEXT NOT NULL,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    content_hash    TEXT NOT NULL      -- re-ingest is a no-op when this matches
);
CREATE INDEX ON patents (classification text_pattern_ops);  -- prefix filter
CREATE INDEX ON patents USING gin (to_tsvector('english', title || ' ' || abstract));

CREATE TABLE chunks (
    chunk_id     BIGSERIAL PRIMARY KEY,
    doc_number   TEXT REFERENCES patents ON DELETE CASCADE,
    kind         SMALLINT NOT NULL,     -- 0 claim, 1 abstract, 2 paragraph
    claim_num    INTEGER,
    depends_on   INTEGER,
    text_raw     TEXT NOT NULL,         -- displayed verbatim
    text_index   TEXT NOT NULL,         -- normalised, embedded
    embedded_at  TIMESTAMPTZ
);
CREATE INDEX ON chunks (doc_number);
CREATE INDEX ON chunks (embedded_at) WHERE embedded_at IS NULL;  -- work queue
```

`text_raw` and `text_index` are stored separately for the same reason as in part
1: what gets displayed must be what was filed. `content_hash` makes the whole
pipeline idempotent — a reprocessed shard updates nothing if the bytes match.

---

## 3. Pipelines

### 3.1 Backfill (one-off, ~10M patents)

1. Mirror the USPTO bulk archives into S3. One object per weekly file, never
   mutated. This is the only copy that matters; everything else is derived and
   can be rebuilt.
2. Seed one queue job per shard, keyed on the shard name.
3. Parse workers: XML → records → `clean.py` → `patents` + `chunks`, in one
   transaction per shard. Emit the same counters `CleaningStats` already
   produces, per shard.
4. Embedding workers: claim `chunks WHERE embedded_at IS NULL` in blocks of
   10,000, encode on GPU, upsert into the vector index, stamp `embedded_at`.
   Separated from parsing because GPUs are expensive and parsing is not.

Parsing is ~139 core-hours; on a 64-vCPU box that is about two hours. Embedding
is the long pole at ~56 GPU-hours (see costs). Both are embarrassingly parallel,
so wall-clock is a budget decision, not an engineering one.

### 3.2 Incremental (weekly)

The USPTO publishes new applications weekly. Same path, one shard, ~10 minutes.
The only extra requirement is that it be *safe to run twice*, which the shard
key and `content_hash` already give.

### 3.3 Re-embedding (whenever the model changes)

Treat the embedding model version as part of the index identity: write to
`chunks_v2` / a new vector collection, backfill, then flip an alias. Never
mutate a live collection. Budget for this — it will happen every time the model
is fine-tuned, and it costs a full backfill of GPU time.

---

## 4. Cost

Rates are AWS us-east-1 on-demand, early 2026, rounded.

**One-off backfill**

| Stage | Basis | Cost |
|---|---|---:|
| Parse 10M patents | 139 core-hours on c6i.16xlarge | ~$6 |
| Embed 500M chunks | 56 GPU-hours, g5.xlarge @ 2.5k chunks/s | ~$60 |
| S3 upload + storage of 250 GB | — | ~$6 |
| | **total** | **< $100** |

That number is worth internalising: the compute to embed the entire US patent
corpus costs less than a team lunch. The recurring infrastructure is what costs
money, and engineering time dwarfs both.

**Monthly steady state**

| Component | Instance | Cost/mo |
|---|---|---:|
| Vector index (500M PQ vectors + HNSW) | 3 × r6g.4xlarge | $1,740 |
| Postgres (10M patents, 500M chunk rows) | db.r6g.2xlarge + 500 GB gp3 | $760 |
| Query service | 3 × c6i.xlarge | $370 |
| Rerank service (scale-to-zero off-peak) | 1 × g5.xlarge | $735 |
| Redis cache | cache.r6g.large | $146 |
| S3, queue, logs, metrics | — | $80 |
| | **total** | **~$3,800/mo** |

At 100k queries/day that is about **$0.0013 per query**. Two levers move it
most: dropping the rerank GPU (‑$735, and reranking is where quality comes from,
so measure before cutting) and moving the vector index to disk-backed nodes
(i4i, roughly ‑40%, at the cost of p99 latency).

For reference, the CPU used to develop part 1 encodes 35 chunks/s. Embedding
500M chunks on it would take **165 days**. The GPU is not a luxury here.

---

## 5. Errors and how they are handled

| Failure | Handling |
|---|---|
| Malformed XML in one shard | Job retries 3× with backoff, then dead-letters with the exception. The other 199,999 shards are unaffected. |
| A field the parser expects is missing | Never fatal. `corpus.py` already keeps patents with empty descriptions and counts them. Ingest must degrade, not reject. |
| Worker dies mid-shard | The shard transaction never committed, so the job returns to `pending` after its visibility timeout. |
| Duplicate delivery | `content_hash` + shard key make reprocessing a no-op. |
| Vector index write fails after Postgres commit | `embedded_at` stays NULL, so the next embedding pass picks it up. Postgres is the source of truth; the vector index is a cache with an expensive miss. |
| Upstream schema change | Cleaning counters per shard are the canary — see below. |

**Data-quality gates are the important one.** The counters in `CleaningStats`
are not just a report, they are assertions. Record the per-shard rates at
backfill time and alert when a new shard deviates: if the fraction of claims
with a recoverable preamble drops from 91% to 40%, the upstream format changed
and the index is quietly degrading. Every defect fixed in `clean.py` was
invisible until it was counted; that is precisely the class of bug that does not
page anyone and shows up as "search feels worse this quarter".

---

## 6. Observability

* **Contents** — `SELECT count(*), max(filing_date) FROM patents` answers "what
  is in the index"; per-shard rows answer "why is this patent missing".
* **Status** — the `ingest_jobs` table is the control plane. The dashboard in
  `dashboard.py` is a working version of this, reading real job state.
* **Metrics** — shards/hour, chunks embedded/hour, queue depth, retry rate,
  dead-letter count, query p50/p95, cache hit rate, rerank GPU utilisation.
* **The one alert that matters** — queue depth rising while throughput is flat.
  Everything else is a dashboard.

---

## 7. What will actually hurt

1. **Filter selectivity.** Part 1 pre-filters, which is strictly better at 640
   patents. At 500M vectors it is not: an ANN index cannot seek into an
   arbitrary subset, so a narrow pre-filter degrades HNSW into a near-brute-force
   scan of the matching partition. A broad filter is better served by
   post-filtering with over-fetch. You need a **selectivity-aware planner**:
   estimate matching rows from Postgres statistics, pre-filter below roughly 1%,
   post-filter above it. Finding that crossover empirically is a real project,
   and getting it wrong is the most likely cause of a slow query at scale.
2. **CPC partitioning is uneven.** Partitioning by CPC section makes prefix
   filters cheap, but the sections are wildly unequal — this sample is 93% B60B
   and B60C. Expect hot partitions and plan to split by CPC subclass with
   rebalancing.
3. **Long claims exceed the encoder.** A 4,829-character claim (the longest
   here) truncates at 512 tokens, so the tail is invisible to search. Sliding
   windows fix it and multiply the vector count; decide deliberately.
4. **Patent families are near-duplicates.** Continuations and international
   equivalents repeat claims almost verbatim. Without family-aware dedup, the
   top 10 becomes ten versions of one invention. Cluster on
   `content_hash`/DOCDB family and collapse at display time.
5. **Re-embedding is a recurring full backfill.** Every model improvement costs
   the whole corpus again. Version collections from day one.
6. **Recall is unmeasured.** The proxy in `eval/` compares configurations; it
   does not tell you whether real prior art is being found. Before optimising
   hard, buy or build a few hundred real judgements — examiner citations from
   the USPTO are the obvious free source.
7. **Shard-local cleaning is not corpus-level cleaning.** Running the proof of
   concept made this concrete: the sharded pipeline emitted 31,325 chunks where
   the single-process build emits 30,860. Boilerplate detection needs to see a
   paragraph repeat across ≥5 patents, and a 10-patent shard cannot. Any
   cross-document rule — boilerplate, family dedup, IDF — is a global aggregate
   and has to run as a second pass over a shared fingerprint table, not inside
   the per-shard worker. Worth catching in design rather than discovering as a
   slow drift in result quality.

---

## 8. Proof of concept in this repo

`queue.py` and `dashboard.py` implement §3.1 and §6 at 1/15,000th scale: a
SQLite-backed job queue with atomic claiming, bounded retries with exponential
backoff, a dead-letter state, per-shard reconciliation counters, and a live
status dashboard. Failures are injected deliberately so the retry and
dead-letter paths are visible rather than merely described.

```bash
python -m scale.queue seed
python -m scale.dashboard          # terminal 1, then open http://127.0.0.1:5001
python -m scale.queue run --workers 4 --fail-rate 0.15   # terminal 2
python -m scale.queue requeue      # drain the dead-letter queue
```

Swapping SQLite for SQS and the thread pool for a container fleet is a change of
address, not of design: the states, the idempotency key, and the counters are
the parts that matter and they do not change.
