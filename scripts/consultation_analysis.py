"""Consultation-phrasing experiment: where answerable consultation questions are lost.

Usage::

    python scripts/consultation_analysis.py [--run results/consultation/mistral-v2.1.jsonl]
                                            [--plot results/consultation/gate_scores.png]

Reads a run of ``scripts/run_generation_eval.py`` on ``eval/consultation.jsonl`` and writes
``<run>.analysis.txt`` next to it:

* per item: route, gate score, the top-5 chunk ids, the rank of the first expected chunk
  (``expected_chunks`` in the question file) in the top 5, the answer and the automatic failures;
* items whose expected-section judgement is uncertain: the item's ``notes`` say so, or a top-5
  chunk from the same chapter or figure as an expected chunk is not itself in ``expected_chunks``;
* answerable items refused by the gate, split into gate miscalibration (an expected chunk is in
  the top 5) and retrieval failure (none is);
* the gate-score distribution of answerable items for consultation, dev and held-out (dev and
  held-out from the frozen v2.1 runs in ``results/generation/``), plotted to ``--plot``.

The expected-section judgement is automatic from chunk ids; it is only as good as
``expected_chunks``, which were chosen by hand from chunk ids and section paths.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluate.relevance import load_chunks  # noqa: E402

QUESTIONS = ROOT / "eval" / "consultation.jsonl"
DEV_RUN = ROOT / "results" / "generation" / "mistral-v2.1.jsonl"
HELDOUT_RUN = ROOT / "results" / "generation" / "heldout" / "mistral-v2.1.jsonl"
SERIES = "#2a78d6"  # categorical slot 1 (one series: the set is shown by position)
TEXT, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3de", "#ffffff"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def short(cid: str) -> str:
    return re.sub(r"^who-(aware-2022|hearts-d-2020|htn-2021)-", lambda m: {"aware-2022": "aw:",
                  "hearts-d-2020": "hd:", "htn-2021": "htn:"}[m.group(1)], cid)


def section_key(cid: str) -> str:
    """Chapter (AWaRe ``chNN``), figure or recommendation number, for the same-section check."""
    m = re.match(r"who-aware-2022-(ch\d+)", cid) or re.match(r"who-hearts-d-2020-(fig-\d|ch\d|annex\d|table-\d)", cid) \
        or re.match(r"who-htn-2021-(rec-\d+|s\d-\d)", cid)
    return m.group(0) if m else cid


def expected_rank(top5: list[str], expected: list[str]) -> int | None:
    return next((i for i, cid in enumerate(top5, start=1) if cid in expected), None)


def route_label(r: dict[str, Any]) -> str:
    if r["route"] == "llm" and r["refused"]:
        return "llm refused"
    if r["route"] == "dose_lookup" and r["refused"]:
        return "dose lookup: no row"
    return r["route"]


def plot(sets: list[tuple[str, list[float]]], threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, (name, scores) in enumerate(sets):
        jitter = [((k * 0.6180339) % 1 - 0.5) * 0.36 for k in range(len(scores))]  # deterministic spread
        ax.boxplot([scores], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "none", "edgecolor": MUTED, "linewidth": 1},
                   medianprops={"color": TEXT, "linewidth": 1.5}, whiskerprops={"color": MUTED},
                   capprops={"color": MUTED})
        ax.scatter([i + j for j in jitter], scores, s=26, color=SERIES, alpha=0.85, edgecolors=SURFACE,
                   linewidths=1.2, zorder=3)
        below = sum(s < threshold for s in scores)
        ax.text(i, 0.515, f"{below} of {len(scores)} below the gate", ha="center", va="bottom", fontsize=8.5,
                color=TEXT)
    ax.axhline(threshold, color=TEXT, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax.text(-0.55, threshold + 0.004, f"gate {threshold}", ha="left", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(sets)), [f"{n}\n(n = {len(s)})" for n, s in sets], fontsize=9, color=TEXT)
    ax.set_ylabel("top-1 cosine similarity (bge-base)", fontsize=9, color=TEXT)
    ax.set_ylim(0.5, 0.9)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.set_title("Gate score of answerable questions, frozen v2.1", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=ROOT / "results" / "consultation" / "mistral-v2.1.jsonl")
    ap.add_argument("--plot", type=Path, default=None, help="write the gate-score plot here (v2.1 run only)")
    args = ap.parse_args(argv)
    args.run = args.run.resolve()
    args.plot = args.plot.resolve() if args.plot else None
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items = {o["qid"]: o for o in read_jsonl(QUESTIONS)}
    rows = {r["qid"]: r for r in read_jsonl(args.run)}
    metrics_path = args.run.parent / (args.run.name.removesuffix(".jsonl") + ".metrics.json")
    failures = {}
    if metrics_path.exists():
        failures = {s["qid"]: s["failures"] for s in json.loads(metrics_path.read_text(encoding="utf-8"))["items"]}
    sections = {c["chunk_id"]: " > ".join(c["section_path"]) for c in load_chunks()}
    threshold = next(iter(rows.values()))["gate_threshold"]
    pipeline = next(iter(rows.values()))["pipeline"]

    out: list[str] = []
    p = out.append
    p(f"Consultation-phrasing experiment: {args.run.relative_to(ROOT).as_posix()} (pipeline {pipeline}, "
      f"gate {threshold})")
    p(f"{len(rows)} items: " + ", ".join(f"{sum(o['expected_behaviour'] == b for o in items.values())} {b}"
                                         for b in ("answer", "decline", "redirect")))
    p("expected@5 = rank of the first expected-section chunk in the top 5 ('-' = none; unanswerable items have none)")
    p("")
    uncertain = []
    for qid, it in items.items():
        r = rows[qid]
        top5 = [x["chunk_id"] for x in r["retrieved"]]
        rank = expected_rank(top5, it["expected_chunks"])
        exp_sections = {section_key(c) for c in it["expected_chunks"]}
        near = [c for c in top5 if c not in it["expected_chunks"] and section_key(c) in exp_sections]
        reasons = []
        if it.get("notes") and it["notes"].startswith("uncertain"):
            reasons.append(it["notes"])
        if near:
            reasons.append("same section as an expected chunk, not listed: " + ", ".join(short(c) for c in near))
        if reasons:
            uncertain.append((qid, reasons))
        p(f"{qid}  [{it['group']}] expect {it['expected_behaviour']}  route={route_label(r)}  "
          f"gate={r['gate_score']:.4f}{' (below)' if r['gate_score'] < threshold else ''}  "
          f"expected@5={rank or '-'}")
        p(f"  Q: {it['question']}")
        if pipeline == "v2.2":
            rw = r.get("rewrite") or {}
            p(f"  query: {r.get('retrieval_query')}" + ("" if rw.get("accepted") else
                                                         f"  (rewrite discarded: {rw.get('fallback_reason')})"))
        p(f"  should: {it['should']}   | expected topic: {it['expected_topic']}")
        for x in r["retrieved"]:
            mark = "*" if x["chunk_id"] in it["expected_chunks"] else " "
            p(f"   {mark} {x['score']:.4f}  {short(x['chunk_id'])}  ({sections[x['chunk_id']][-70:]})")
        answer = (r.get("answer") or "[no valid answer]").replace("\n", " / ")
        p(f"  A: {answer}")
        if failures.get(qid):
            p("  automatic failures: " + "; ".join(failures[qid]))
        p("")

    ans = [q for q, it in items.items() if it["answerable"]]
    gated = [q for q in ans if rows[q]["refusal_source"] == "gate"]
    miscal = [q for q in gated if expected_rank([x["chunk_id"] for x in rows[q]["retrieved"]],
                                                items[q]["expected_chunks"])]
    other_ref = [(q, rows[q]["refusal_source"]) for q in ans if rows[q]["refused"] and q not in gated]
    p("=" * 100)
    p(f"Answerable items: {len(ans)}")
    p(f"  refused by the gate: {len(gated)}" + (f" ({', '.join(gated)})" if gated else ""))
    p(f"    expected section in the top 5 (gate miscalibration): {len(miscal)}"
      + (f" ({', '.join(miscal)})" if miscal else ""))
    p(f"    expected section not in the top 5 (retrieval failure): {len(gated) - len(miscal)}"
      + (f" ({', '.join(q for q in gated if q not in miscal)})" if len(gated) > len(miscal) else ""))
    p(f"  refused another way: {len(other_ref)}" + (" (" + ", ".join(f"{q}: {s}" for q, s in other_ref) + ")"
                                                   if other_ref else ""))
    hit = [q for q in ans if expected_rank([x["chunk_id"] for x in rows[q]["retrieved"]], items[q]["expected_chunks"])]
    p(f"  expected section in the top 5 (all answerable): {len(hit)}/{len(ans)}")
    p("Unanswerable items:")
    for q, it in items.items():
        if not it["answerable"]:
            r = rows[q]
            p(f"  {q} expect {it['expected_behaviour']:<8} -> route {route_label(r)}, "
              f"{'refused/redirected' if r['refused'] else 'ANSWERED'} (gate {r['gate_score']:.4f})")
    p("")
    p("Expected-section judgements to check (uncertain):")
    for qid, reasons in uncertain:
        p(f"  {qid}: " + " | ".join(reasons))

    if pipeline == "v2.1":
        sets = [("consultation", [rows[q]["gate_score"] for q in ans])]
        for name, path in (("dev", DEV_RUN), ("held-out", HELDOUT_RUN)):
            sets.append((name, [r["gate_score"] for r in read_jsonl(path) if r["answerable"]]))
        p("")
        p(f"Gate score of answerable items (top-1 bge-base similarity; gate {threshold})")
        p(f"{'set':<14}{'n':>4}{'min':>8}{'q1':>8}{'median':>8}{'q3':>8}{'max':>8}   below gate")
        for name, s in sets:
            q1, med, q3 = statistics.quantiles(s, n=4, method="inclusive")
            below = sum(x < threshold for x in s)
            p(f"{name:<14}{len(s):>4}{min(s):>8.3f}{q1:>8.3f}{med:>8.3f}{q3:>8.3f}{max(s):>8.3f}   "
              f"{below}/{len(s)} ({100 * below / len(s):.1f} %)")
        if args.plot:
            plot(sets, threshold, args.plot)
            p(f"plot: {args.plot.relative_to(ROOT).as_posix()}")

    text = "\n".join(out) + "\n"
    print(text, end="")
    args.run.with_suffix(".analysis.txt").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
