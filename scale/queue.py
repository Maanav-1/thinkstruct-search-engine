"""Part 2 proof-of-concept: the ingestion control plane, shrunk to one SQLite file.

This is the piece of ``DESIGN.md`` I chose to build, because it is the part that
decides whether a 10M-patent backfill is operable or not. Embedding models and
vector stores are commodities; knowing which of 200,000 shards failed, why, and
whether it is safe to retry is the thing you actually get paged about.

What it demonstrates, at 1/15,000th of the scale:

* one job per shard, with the shard key as the idempotency key
* atomic claiming, so N workers can run concurrently without double-processing
* bounded retries with exponential backoff
* a dead-letter state for jobs that exhaust their retries, holding the error
* per-job counters that reconcile input records against indexed chunks

Usage:
    python -m scale.queue seed
    python -m scale.queue run --workers 4 --fail-rate 0.15
    python -m scale.queue status
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "pipeline.db"
DATA_DIR = Path(__file__).parent.parent / "data" / "patent_data_small"
MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    shard        TEXT PRIMARY KEY,       -- idempotency key: re-seeding is a no-op
    state        TEXT NOT NULL,          -- pending | running | done | dead
    attempts     INTEGER NOT NULL DEFAULT 0,
    worker       TEXT,
    error        TEXT,
    not_before   REAL NOT NULL DEFAULT 0,-- retry backoff gate
    records_in   INTEGER,
    chunks_out   INTEGER,
    duration_ms  REAL,
    updated_at   TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, not_before);

CREATE TABLE IF NOT EXISTS events (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts     TEXT NOT NULL,
    shard  TEXT NOT NULL,
    level  TEXT NOT NULL,
    detail TEXT
);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")     # lets workers read while one writes
    conn.row_factory = sqlite3.Row
    return conn


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(conn, shard: str, level: str, detail: str = "") -> None:
    conn.execute("INSERT INTO events (ts, shard, level, detail) VALUES (?,?,?,?)",
                 (now(), shard, level, detail))


# --------------------------------------------------------------------------
def seed(reset: bool = False) -> int:
    conn = connect()
    conn.executescript(SCHEMA)
    if reset:
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM events")

    shards = sorted(p.name for p in DATA_DIR.glob("patents_ipa*.json"))
    for shard in shards:
        # INSERT OR IGNORE on the shard key is what makes re-running the backfill
        # safe: an interrupted seed can simply be run again.
        conn.execute(
            "INSERT OR IGNORE INTO jobs (shard, state, updated_at) VALUES (?, 'pending', ?)",
            (shard, now()))
    log(conn, "-", "info", f"seeded {len(shards)} shards")
    conn.close()
    return len(shards)


def claim(conn, worker: str) -> sqlite3.Row | None:
    """Atomically take the next eligible job.

    The UPDATE ... WHERE shard = (SELECT ... LIMIT 1) is the whole trick: SQLite
    serialises writers, so exactly one worker can win a given row. At scale this
    is a visibility timeout on SQS or SELECT ... FOR UPDATE SKIP LOCKED.
    """
    conn.execute("BEGIN IMMEDIATE")
    row = conn.execute(
        """UPDATE jobs SET state='running', worker=?, attempts=attempts+1, updated_at=?
           WHERE shard = (SELECT shard FROM jobs
                          WHERE state='pending' AND not_before <= ?
                          ORDER BY not_before, shard LIMIT 1)
           RETURNING *""",
        (worker, now(), time.time())).fetchone()
    conn.execute("COMMIT")
    return row


def process(shard: str) -> tuple[int, int]:
    """The unit of work: parse one shard and report input/output counts.

    Each job gets its own staging directory. Workers run concurrently and
    ``load_corpus`` reads a whole directory, so a shared scratch space would
    have every worker parsing every other worker's shard.
    """
    import shutil
    import sys
    import tempfile
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from patentsearch.corpus import load_corpus

    with open(DATA_DIR / shard, encoding="utf-8") as handle:
        records = len(json.load(handle))

    staging = Path(tempfile.mkdtemp(prefix="shard-"))
    try:
        shutil.copy(DATA_DIR / shard, staging / shard)
        corpus = load_corpus(staging)
        return records, len(corpus.chunks)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def work(worker: str, fail_rate: float, stop_when_empty: bool = True) -> None:
    conn = connect()
    while True:
        job = claim(conn, worker)
        if job is None:
            if stop_when_empty:
                return
            time.sleep(0.2)
            continue

        shard, attempts = job["shard"], job["attempts"]
        started = time.perf_counter()
        try:
            # Injected failures so the retry path and the dead-letter state are
            # actually exercised in the demo rather than merely written down.
            if random.random() < fail_rate:
                raise RuntimeError("simulated transient failure (malformed XML entity)")
            records, chunks = process(shard)
            conn.execute(
                """UPDATE jobs SET state='done', error=NULL, records_in=?, chunks_out=?,
                   duration_ms=?, updated_at=? WHERE shard=?""",
                (records, chunks, (time.perf_counter() - started) * 1000, now(), shard))
            log(conn, shard, "done", f"{records} records -> {chunks} chunks")

        except Exception as exc:                                  # noqa: BLE001
            if attempts >= MAX_ATTEMPTS:
                conn.execute(
                    "UPDATE jobs SET state='dead', error=?, updated_at=? WHERE shard=?",
                    (str(exc), now(), shard))
                log(conn, shard, "dead", f"gave up after {attempts} attempts: {exc}")
            else:
                backoff = 2 ** attempts * 0.5
                conn.execute(
                    """UPDATE jobs SET state='pending', error=?, not_before=?, updated_at=?
                       WHERE shard=?""",
                    (str(exc), time.time() + backoff, now(), shard))
                log(conn, shard, "retry", f"attempt {attempts} failed, retrying in {backoff:.1f}s")
    conn.close()


def run(workers: int, fail_rate: float) -> None:
    threads = [threading.Thread(target=work, args=(f"worker-{i+1}", fail_rate, False),
                                daemon=True) for i in range(workers)]
    for thread in threads:
        thread.start()

    conn = connect()
    while True:
        counts = dict(conn.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
        pending = counts.get("pending", 0) + counts.get("running", 0)
        print(f"\r  pending {pending:3}  done {counts.get('done', 0):3}  "
              f"dead {counts.get('dead', 0):3}", end="", flush=True)
        if pending == 0:
            break
        time.sleep(0.3)
    print()
    status()


def status() -> None:
    conn = connect()
    rows = conn.execute("SELECT state, COUNT(*) n FROM jobs GROUP BY state").fetchall()
    total = sum(r["n"] for r in rows)
    print(f"\n{total} shards")
    for row in rows:
        print(f"  {row['state']:<8} {row['n']:>4}")

    agg = conn.execute(
        """SELECT SUM(records_in) r, SUM(chunks_out) c, AVG(duration_ms) d,
                  SUM(attempts) a FROM jobs WHERE state='done'""").fetchone()
    if agg["r"]:
        print(f"\n  records ingested   {agg['r']:,}")
        print(f"  chunks produced    {agg['c']:,}")
        print(f"  mean shard time    {agg['d']:.0f} ms")
        print(f"  total attempts     {agg['a']} (retries included)")

    dead = conn.execute("SELECT shard, error FROM jobs WHERE state='dead'").fetchall()
    if dead:
        print(f"\n  dead letter queue ({len(dead)}):")
        for row in dead:
            print(f"    {row['shard']}  {row['error'][:60]}")

    print("\n  recent events:")
    for row in conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT 8").fetchall():
        print(f"    {row['ts']}  {row['level']:<6} {row['shard']:<26} {row['detail'][:52]}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    seed_cmd = sub.add_parser("seed")
    seed_cmd.add_argument("--reset", action="store_true")
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--workers", type=int, default=4)
    run_cmd.add_argument("--fail-rate", type=float, default=0.15,
                         help="probability a shard fails, to exercise retries")
    sub.add_parser("status")
    sub.add_parser("requeue", help="move dead-letter jobs back to pending")

    args = parser.parse_args()
    if args.command == "seed":
        print(f"seeded {seed(reset=args.reset)} shards into {DB_PATH.name}")
    elif args.command == "run":
        run(args.workers, args.fail_rate)
    elif args.command == "status":
        status()
    elif args.command == "requeue":
        conn = connect()
        n = conn.execute(
            "UPDATE jobs SET state='pending', attempts=0, not_before=0 WHERE state='dead'"
        ).rowcount
        log(conn, "-", "info", f"requeued {n} dead jobs")
        print(f"requeued {n} jobs")


if __name__ == "__main__":
    main()
