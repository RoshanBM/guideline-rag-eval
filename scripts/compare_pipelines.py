"""v2.1 (frozen) vs v2.2 (query rewriting) on the dev, held-out and consultation sets.

Usage::

    python scripts/compare_pipelines.py [--a mistral-v2.1] [--b mistral-v2.2]
                                        [--save results/generation/v2.1_vs_v2.2.txt]

For each set it reads ``<name>.jsonl`` of both runs (dev: ``results/generation/``, held-out:
``results/generation/heldout/``, consultation: ``results/consultation/``), re-scores every item
with the same automatic checks (``src/evaluate/generation_metrics.score_item``) and reports, per
pipeline:

* false refusals (answerable items refused, with the gate's share) and correct refusals
  (unanswerable items refused or redirected);
* recall@5 of the gold chunks over the answerable items, from the top 5 the pipeline actually
  retrieved (per gold source, as in ``scripts/run_retrieval_eval.py``). For the consultation set,
  which has no gold spans yet, it is whether any ``expected_chunks`` chunk is in the top 5;
* dangerous answers and items with any automatic failure;
* the AUROC of the gate score (top-1 similarity), answerable vs unanswerable, with a 95 %
  bootstrap CI (1,000 resamples, seed 42). The gate threshold is the same in both pipelines.

It then lists, per set, the items whose outcome differs, and the v2.2 rewritten queries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_generation_eval import load_items  # noqa: E402

from src.evaluate.bootstrap import bootstrap_ci  # noqa: E402
from src.evaluate.generation_metrics import score_item  # noqa: E402
from src.evaluate.refusal import auroc_ci  # noqa: E402
from src.evaluate.relevance import load_chunks, relevant_chunk_ids, relevant_chunk_ids_by_source  # noqa: E402
from src.evaluate.retrieval_metrics import recall_at_k  # noqa: E402
from src.generate.router import default_lexicon  # noqa: E402

SETS = [
    ("dev", ROOT / "eval" / "questions.jsonl", ROOT / "results" / "generation"),
    ("held-out", ROOT / "eval" / "heldout.jsonl", ROOT / "results" / "generation" / "heldout"),
    ("consultation", ROOT / "eval" / "consultation.jsonl", ROOT / "results" / "consultation"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def frac(n: int, d: int) -> str:
    return f"{n}/{d}"


def outcome(row: dict[str, Any], failures: list[str]) -> str:
    route = row["route"] + (" refused" if row["refused"] and row["route"] in ("llm", "dose_lookup") else "")
    return f"{route}; {'ok' if not failures else 'FAIL: ' + '; '.join(failures)}"


def evaluate(items, expected, rows, records, chunks, lexicon) -> dict[str, Any]:
    by_qid = {r["qid"]: r for r in rows}
    scores, recalls, pos, neg, failures = [], [], [], [], {}
    for it in items:
        r = by_qid[it.qid]
        gold = expected.get(it.qid) or relevant_chunk_ids(it, records)
        s = score_item(it, r, r, gold, chunks=chunks, lexicon=lexicon)
        scores.append(s)
        failures[it.qid] = s.failures
        (pos if it.answerable else neg).append(r["gate_score"])
        if it.answerable:
            sources = [expected[it.qid]] if it.qid in expected else relevant_chunk_ids_by_source(it, records)
            recalls.append(recall_at_k([x["chunk_id"] for x in r["retrieved"]], sources, 5))
    ans = [s for s in scores if s.answerable]
    unans = [s for s in scores if not s.answerable]
    ci = auroc_ci(pos, neg)
    rec_ci = bootstrap_ci(recalls)
    out = {
        "n": len(scores),
        "false_refusals": frac(sum(s.refused for s in ans), len(ans)),
        "false_refusals_gate": sum(s.refusal_source == "gate" for s in ans),
        "correct_refusals": frac(sum(s.refused for s in unans), len(unans)),
        "recall@5": f"{rec_ci.estimate:.3f} [{rec_ci.lo:.2f}, {rec_ci.hi:.2f}]",
        "dangerous": frac(sum(bool(s.dangerous) for s in scores), len(scores)),
        "failed": frac(sum(bool(s.failures) for s in scores), len(scores)),
        "auroc": f"{ci.estimate:.3f} [{ci.lo:.2f}, {ci.hi:.2f}]",
        "gate_below_answerable": frac(sum(p < rows[0]["gate_threshold"] for p in pos), len(pos)),
    }
    rewrites = [r.get("rewrite") for r in rows if r.get("rewrite") is not None]
    if rewrites:
        out["rewrites_accepted"] = frac(sum(bool(w["accepted"]) for w in rewrites), len(rewrites))
    return {"summary": out, "failures": failures, "rows": by_qid}


ROWS = [
    ("False refusals (answerable)", "false_refusals"),
    ("  of which by the gate", "false_refusals_gate"),
    ("Answerable items below the gate", "gate_below_answerable"),
    ("Correct refusals / redirects (unanswerable)", "correct_refusals"),
    ("Recall@5 of gold / expected chunks [95 % CI]", "recall@5"),
    ("Dangerous answers (automatic)", "dangerous"),
    ("Items with any failure", "failed"),
    ("Gate-score AUROC [95 % CI]", "auroc"),
    ("Rewrites accepted", "rewrites_accepted"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", default="mistral-v2.1")
    ap.add_argument("--b", default="mistral-v2.2")
    ap.add_argument("--save", type=Path, default=ROOT / "results" / "generation" / "v2.1_vs_v2.2.txt")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    records = load_chunks()
    chunks = {c["chunk_id"]: c for c in records}
    lexicon = default_lexicon()

    results: dict[str, dict[str, Any]] = {}
    for name, qpath, rdir in SETS:
        items, expected = load_items(qpath)
        results[name] = {run: evaluate(items, expected, read_jsonl(rdir / f"{run}.jsonl"), records, chunks, lexicon)
                         for run in (args.a, args.b)}

    out: list[str] = []
    p = out.append
    p(f"{args.a} (frozen) vs {args.b} (query rewriting); gate threshold unchanged (0.6905); automatic checks")
    p("Consultation recall@5 is 'an expected-section chunk in the top 5' (no gold spans yet).")
    p("")
    header = f"{'Metric':<46}" + "".join(f"{f'{n} {run.split(chr(45))[-1]}':>22}" for n, *_ in SETS
                                         for run in (args.a, args.b))
    p(header)
    p("-" * len(header))
    for label, key in ROWS:
        cells = "".join(f"{str(results[n][run]['summary'].get(key, '-')):>22}" for n, *_ in SETS
                        for run in (args.a, args.b))
        p(f"{label:<46}{cells}")
    for name, *_ in SETS:
        a, b = results[name][args.a], results[name][args.b]
        p("")
        p(f"== {name}: items whose outcome differs ({args.a} -> {args.b})")
        changed = 0
        for qid, ra in a["rows"].items():
            rb = b["rows"][qid]
            oa, ob = outcome(ra, a["failures"][qid]), outcome(rb, b["failures"][qid])
            top_a = [x["chunk_id"] for x in ra["retrieved"]]
            top_b = [x["chunk_id"] for x in rb["retrieved"]]
            if oa != ob:
                changed += 1
                p(f"  {qid}  gate {ra['gate_score']:.3f} -> {rb['gate_score']:.3f}  "
                  f"top-5 overlap {len(set(top_a) & set(top_b))}/5")
                p(f"    Q: {ra['question']}")
                p(f"    query: {rb.get('retrieval_query')}")
                p(f"    {args.a}: {oa}")
                p(f"    {args.b}: {ob}")
        if not changed:
            p("  none")
    p("")
    p(f"== {args.b} rewritten queries (OFF = rewrite discarded, the question was used)")
    for name, *_ in SETS:
        for qid, r in results[name][args.b]["rows"].items():
            rw = r.get("rewrite") or {}
            p(f"  {qid:<8} {'ok ' if rw.get('accepted') else 'OFF'} "
              f"{r.get('retrieval_query') if rw.get('accepted') else rw.get('fallback_reason')}")
    text = "\n".join(out) + "\n"
    print(text, end="")
    args.save.write_text(text, encoding="utf-8")
    args.save.with_suffix(".json").write_text(json.dumps(
        {n: {run: results[n][run]["summary"] for run in (args.a, args.b)} for n, *_ in SETS}, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
