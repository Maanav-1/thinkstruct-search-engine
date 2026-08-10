"""Status dashboard for the ingestion queue.

    python -m scale.queue seed
    python -m scale.dashboard          ->  http://127.0.0.1:5001

Reads the same SQLite file the workers write to, so it shows real state, not
dummy data. Run it in one terminal and ``python -m scale.queue run`` in another
to watch shards move through pending -> running -> done, with failures retrying
and eventually landing in the dead-letter queue.
"""

from __future__ import annotations

import os

from flask import Flask, jsonify

from .queue import connect

app = Flask(__name__)

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Ingestion pipeline</title><style>
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,sans-serif;
     margin:0;background:#fbfbfa;color:#1a1a1a}
.wrap{max-width:880px;margin:0 auto;padding:26px 24px}
h1{font-size:18px;margin:0 0 2px}.sub{color:#6b6b6b;font-size:13px;margin-bottom:20px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:20px}
.card{background:#fff;border:1px solid #e4e4e0;border-radius:9px;padding:14px}
.card .n{font-size:26px;font-weight:640;font-variant-numeric:tabular-nums}
.card .k{font-size:12px;color:#6b6b6b;text-transform:uppercase;letter-spacing:.5px}
.pending .n{color:#9a6b00}.running .n{color:#1f4ed8}.done .n{color:#137333}.dead .n{color:#c5221f}
.bar{height:9px;background:#eceae6;border-radius:5px;overflow:hidden;display:flex;margin-bottom:20px}
.bar i{display:block;height:100%}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e4e4e0;
      border-radius:9px;overflow:hidden;margin-bottom:18px}
th{text-align:left;font-size:11.5px;text-transform:uppercase;letter-spacing:.5px;color:#6b6b6b;
   padding:9px 12px;border-bottom:1px solid #e4e4e0;font-weight:600}
td{padding:8px 12px;border-bottom:1px solid #f2f1ee;font-size:13px;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:0}
.pill{font-size:11px;padding:2px 8px;border-radius:20px;font-weight:600}
.s-pending{background:#fdf3d8;color:#9a6b00}.s-running{background:#e6ecff;color:#1f4ed8}
.s-done{background:#e3f2e5;color:#137333}.s-dead{background:#fce8e6;color:#c5221f}
.err{color:#c5221f;font-size:12px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.5px;color:#6b6b6b;margin:22px 0 8px}
</style></head><body><div class="wrap">
<h1>Ingestion pipeline</h1>
<div class="sub">Shard-level status, refreshed every second. Source of truth: <code>pipeline.db</code></div>
<div class="cards" id="cards"></div><div class="bar" id="bar"></div>
<h2>Throughput</h2><table id="agg"></table>
<h2>Shards</h2><table id="jobs"></table>
<h2>Recent events</h2><table id="events"></table>
</div><script>
const esc=s=>(s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const COLOURS={pending:'#f0c14b',running:'#1f4ed8',done:'#34a853',dead:'#c5221f'};
async function tick(){
  const d=await (await fetch('/api/state')).json();
  document.getElementById('cards').innerHTML=['pending','running','done','dead']
    .map(s=>`<div class="card ${s}"><div class="n">${d.counts[s]||0}</div><div class="k">${s}</div></div>`).join('');
  const total=Object.values(d.counts).reduce((a,b)=>a+b,0)||1;
  document.getElementById('bar').innerHTML=['done','running','pending','dead']
    .map(s=>`<i style="width:${100*(d.counts[s]||0)/total}%;background:${COLOURS[s]}"></i>`).join('');
  document.getElementById('agg').innerHTML=
    `<tr><th>Records in</th><th>Chunks out</th><th>Mean shard</th><th>Attempts</th><th>Retry rate</th></tr>
     <tr><td>${(d.agg.records||0).toLocaleString()}</td><td>${(d.agg.chunks||0).toLocaleString()}</td>
     <td>${d.agg.mean_ms?d.agg.mean_ms.toFixed(0)+' ms':'-'}</td><td>${d.agg.attempts||0}</td>
     <td>${d.agg.retry_rate}</td></tr>`;
  document.getElementById('jobs').innerHTML=
    '<tr><th>Shard</th><th>State</th><th>Try</th><th>Records</th><th>Chunks</th><th>ms</th><th>Note</th></tr>'
    + d.jobs.map(j=>`<tr><td>${esc(j.shard)}</td>
        <td><span class="pill s-${j.state}">${j.state}</span></td><td>${j.attempts}</td>
        <td>${j.records_in??'-'}</td><td>${j.chunks_out??'-'}</td>
        <td>${j.duration_ms?j.duration_ms.toFixed(0):'-'}</td>
        <td class="err">${esc((j.error||'').slice(0,46))}</td></tr>`).join('');
  document.getElementById('events').innerHTML='<tr><th>Time</th><th>Level</th><th>Shard</th><th>Detail</th></tr>'
    + d.events.map(e=>`<tr><td>${esc(e.ts.slice(11))}</td><td><span class="pill s-${
        e.level==='done'?'done':e.level==='dead'?'dead':'running'}">${esc(e.level)}</span></td>
        <td>${esc(e.shard)}</td><td>${esc(e.detail)}</td></tr>`).join('');
}
tick(); setInterval(tick,1000);
</script></body></html>"""


@app.get("/")
def home():
    return PAGE


@app.get("/api/state")
def state():
    conn = connect()
    counts = {row["state"]: row["n"] for row in
              conn.execute("SELECT state, COUNT(*) n FROM jobs GROUP BY state")}
    agg = conn.execute(
        """SELECT SUM(records_in) r, SUM(chunks_out) c, AVG(duration_ms) d, SUM(attempts) a,
                  COUNT(*) n FROM jobs WHERE state='done'""").fetchone()
    jobs = [dict(row) for row in conn.execute(
        """SELECT * FROM jobs ORDER BY
           CASE state WHEN 'dead' THEN 0 WHEN 'running' THEN 1 WHEN 'pending' THEN 2 ELSE 3 END,
           shard LIMIT 40""")]
    events = [dict(row) for row in
              conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT 12")]
    conn.close()

    done, attempts = agg["n"] or 0, agg["a"] or 0
    return jsonify({
        "counts": counts,
        "agg": {"records": agg["r"], "chunks": agg["c"], "mean_ms": agg["d"],
                "attempts": attempts,
                "retry_rate": f"{100 * (attempts - done) / attempts:.0f}%" if attempts else "-"},
        "jobs": jobs,
        "events": events,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)), debug=False)
