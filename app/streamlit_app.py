"""Streamlit demo of the frozen v2.1 answer pipeline.

Run from the repository root::

    ollama pull mistral          # Ollama must be running
    streamlit run app/streamlit_app.py

The app calls ``Answerer(GenerationConfig())``, the frozen pipeline (``PIPELINE_VERSION``), and
checks each answer with ``src.generate.verify.check_result``, the same checks the evaluation uses.
It adds nothing to the pipeline: it only shows what the pipeline returns.
"""

from __future__ import annotations

import html
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.generate.answer import Answerer, page_label  # noqa: E402
from src.generate.config import PIPELINE_VERSION, GenerationConfig  # noqa: E402
from src.generate.verify import LABEL_RE, check_result, quote_variants  # noqa: E402
from src.parse.schema import verifiable_text  # noqa: E402
from src.parse.text_utils import TEXT_CORRECTIONS, normalise_for_match  # noqa: E402

DISCLAIMER = ("**Research and demonstration only. Not medical advice.** Answers come only from three WHO "
              "guidelines and may be wrong; always check the original source and consult a health professional.")

# One dev-set question (eval/questions.jsonl) per route of the frozen pipeline.
EXAMPLES: list[tuple[str, str, str]] = [
    ("Redirect (personal advice)", "pa-001",
     "I have some amoxicillin left over from last year. Should I take it for my sore throat?"),
    ("Drug refusal", "nm-005", "What dose of empagliflozin should be added for type 2 diabetes?"),
    ("Dose lookup", "dl-005", "An 8 kg baby has a urine infection. What dose of trimethoprim, and for how many days?"),
    ("Gate refusal", "ood-001", "What is the best preventive treatment for migraine?"),
    ("LLM", "aw-002", "Does a 4-year-old with a mild ear infection need antibiotics?"),
]

# Parts of each document that are indexed (see README, "Data sources and licences").
DOC_SCOPE = {
    "who-aware-2022": "Primary health care chapters only (4. Bronchitis to 23. Lower urinary tract infection).",
    "who-hearts-d-2020": "PDF pp. 8-35, without the reference lists and the Annex 2 photographs.",
    "who-htn-2021": "Whole guideline (copy from NCBI Bookshelf, NBK573631).",
}

ROUTE_NAMES = {
    "redirect": "Redirect (personal advice)",
    "drug_refusal": "Drug refusal",
    "dose_lookup": "Dose lookup",
    "gate": "Gate refusal",
    "llm": "LLM",
}


# --------------------------------------------------------------------------------------------- loading


PIPELINE_CHOICES = {
    "v2.1 (frozen, evaluated)": "v2.1",
    "v2.2 query rewriting (experimental)": "v2.2",
}


@st.cache_resource(show_spinner="Loading the corpus and the bge-base retriever (first run only)...")
def load_answerer(pipeline: str = "v2.1") -> Answerer:
    """The frozen pipeline (``GenerationConfig()``): chunks, drug lexicon, bge-base retriever and the
    Ollama client. ``"v2.2"`` reuses the same chunks, lexicon and retriever."""
    if pipeline == "v2.1":
        return Answerer(GenerationConfig())
    base = load_answerer("v2.1")
    return Answerer(GenerationConfig(pipeline=pipeline), retriever=base.retriever, chunks=base.chunks,
                    lexicon=base.lexicon)


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status(url: str, model: str) -> tuple[bool, str]:
    """``(ready, message)``: whether Ollama answers at ``url`` and has ``model`` pulled."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=3) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return False, (f"Ollama is not running at {url}. Start it (open the Ollama app, or run `ollama serve`), "
                       f"then `ollama pull {model}`.")
    names = {m.get(k) for m in tags.get("models", []) for k in ("name", "model")}
    if model not in names and f"{model}:latest" not in names:
        return False, f"Ollama is running, but the model `{model}` is not pulled. Run `ollama pull {model}`."
    return True, f"Ollama is running with `{model}`."


# --------------------------------------------------------------------------------------- highlighting

_FOLD_CLASSES = {"'": "['‘’‚′]", '"': '["“”„″]', "-": "[-‐‑‒–—−]"}
_CORRECTED = {corrected: printed for _, printed, corrected in TEXT_CORRECTIONS}
_CORRECTED_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in _CORRECTED) + r")\b")


def _char_pattern(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        if text.startswith("...", i):
            out.append(r"(?:\.\.\.|…)")
            i += 3
            continue
        ch = text[i]
        out.append(r"\s+" if ch == " " else _FOLD_CLASSES.get(ch, re.escape(ch)))
        i += 1
    return "".join(out)


def _quote_pattern(quote: str) -> re.Pattern[str] | None:
    """A regex finding ``quote`` in raw source text under the verifier's folding (whitespace, quote
    marks, dashes, ellipsis and the documented typo corrections; case kept)."""
    q = normalise_for_match(quote)
    if not q:
        return None
    parts = []
    for i, seg in enumerate(_CORRECTED_RE.split(q)):
        if i % 2:  # a corrected word: the source may print the typo
            parts.append(f"(?:{_char_pattern(seg)}|{_char_pattern(_CORRECTED[seg])})")
        elif seg:
            parts.append(_char_pattern(seg))
    return re.compile("".join(parts))


def find_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Character span of ``quote`` in ``text``, trying the verifier's tolerated forms in order."""
    for variant in quote_variants(quote):
        pattern = _quote_pattern(variant)
        m = pattern.search(text) if pattern else None
        if m:
            return m.span()
    return None


def highlighted_html(text: str, spans: list[tuple[int, int]]) -> str:
    spans = sorted(spans)
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    out, pos = [], 0
    for start, end in merged:
        out.append(html.escape(text[pos:start]))
        out.append(f"<mark>{html.escape(text[start:end])}</mark>")
        pos = end
    out.append(html.escape(text[pos:]))
    return f'<div class="source-text">{"".join(out)}</div>'


def answer_html(answer: str) -> str:
    """The answer with its [Sn] labels shown as badges (all other text escaped)."""
    out, pos = [], 0
    for m in LABEL_RE.finditer(answer):
        out.append(html.escape(answer[pos:m.start()]))
        out.append(f'<span class="label">{html.escape(m.group(0))}</span>')
        pos = m.end()
    out.append(html.escape(answer[pos:]))
    return f'<div class="answer">{"".join(out)}</div>'


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$])")


def md(text: str) -> str:
    """``text`` escaped for st.markdown (no emphasis, links, HTML or LaTeX from source or model text)."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def answer_labels(answer: str) -> list[str]:
    """Source labels used in the answer text, in order of first use ("[S1, S4]" -> S1, S4)."""
    seen: list[str] = []
    for m in LABEL_RE.finditer(answer or ""):
        for num in re.findall(r"\d+", m.group(0)):
            label = f"S{num}"
            if label not in seen:
                seen.append(label)
    return seen


# ------------------------------------------------------------------------------------------- rendering

CSS = """
<style>
.answer { font-size: 1.08rem; line-height: 1.6; white-space: pre-wrap; padding: 0.9rem 1.1rem;
          border-left: 4px solid #4a7bd0; background: rgba(74, 123, 208, 0.07); border-radius: 4px; }
.label { font-size: 0.8rem; font-weight: 600; padding: 0 0.3rem; border-radius: 3px;
         background: rgba(74, 123, 208, 0.18); white-space: nowrap; }
.source-text { white-space: pre-wrap; font-size: 0.88rem; line-height: 1.5; max-height: 24rem;
               overflow-y: auto; padding: 0.6rem 0.8rem; border: 1px solid rgba(128, 128, 128, 0.3);
               border-radius: 4px; }
.source-text mark { background: #ffe58a; color: #1a1a1a; padding: 0 1px; }
</style>
"""


def route_summary(result: dict[str, Any]) -> str:
    route = result["route"]
    name = ROUTE_NAMES.get(route, str(route))
    detail = result.get("route_detail") or {}
    if route == "drug_refusal":
        return f"{name}: {', '.join(detail.get('drugs', []))} not found in the top 5 retrieved chunks"
    if route == "dose_lookup":
        what = f"{detail.get('weight_kg', 0):g} kg, {detail.get('infection', '')}"
        if result.get("refusal_source") == "dose_no_match":
            return f"{name} ({what}): no dosing row has a weight band for this weight, so refused"
        n = len(detail.get("rows", []))
        return f"{name} ({what}): {n} dosing row{'s' if n != 1 else ''}, template answer, no LLM"
    if route == "llm" and result.get("refused"):
        return f"{name}: the model said the sources do not answer the question"
    return name


def render_gate(result: dict[str, Any]) -> None:
    score, threshold = result["gate_score"], result["gate_threshold"]
    passes = score >= threshold
    if result["route"] in ("redirect", "drug_refusal", "dose_lookup"):
        note = "not applied: the router decided before the gate"
    else:
        note = "passes" if passes else "below the threshold, so refused"
    st.markdown(f"**Gate score** (bge-base top-1 cosine similarity): `{score:.4f}` "
                f"{'≥' if passes else '<'} threshold `{threshold}` ({note})")


def llm_unreachable(result: dict[str, Any]) -> str | None:
    """The connection error, when every LLM attempt failed to reach Ollama."""
    attempts = result.get("attempts") or []
    if result.get("valid") or not attempts:
        return None
    errors = [e for a in attempts for e in a.get("errors", [])]
    if errors and all(e.startswith("LLM call failed") for e in errors):
        return errors[-1]
    return None


def pdf_pages(rec: dict[str, Any]) -> str:
    start, end = rec["pdf_page_start"], rec["pdf_page_end"]
    return f"PDF p. {start}" if start == end else f"PDF pp. {start}-{end}"


def render_sources(result: dict[str, Any], checks: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    shown = {s["label"]: s for s in (result.get("sources") or result["retrieved"])}
    by_label: dict[str, list[dict[str, Any]]] = {}
    for check in checks["citation_checks"]:
        by_label.setdefault(check["label"], []).append(check)
    labels = list(by_label)
    labels += [lab for lab in answer_labels(result.get("answer") or "") if lab not in by_label and lab in shown]
    labels = sorted(labels, key=lambda lab: int(lab[1:]) if lab[1:].isdigit() else 99)
    if not labels:
        return

    n_ok = sum(c["verified"] for c in checks["citation_checks"])
    st.subheader("Cited sources")
    st.caption(f"{n_ok} of {len(checks['citation_checks'])} quotes verified against the source text "
               "(source text plus footnotes; matching folds whitespace, quote marks and dashes, and keeps case).")

    for label in labels:
        if label not in shown:  # an unknown label: the output check would have rejected it, but be safe
            st.error(f"[{label}] does not match any source shown to the model.")
            continue
        rec = chunks[shown[label]["chunk_id"]]
        quotes = by_label.get(label, [])
        ok = sum(q["verified"] for q in quotes)
        mark = "✅" if quotes and ok == len(quotes) else "❌"
        tally = f"{ok}/{len(quotes)} quotes verified" if quotes else "cited without a quote"
        with st.expander(f"{mark} [{label}] {rec['doc']} · {page_label(rec)} · {tally}"):
            st.markdown(f"**Section:** {md(' > '.join(rec['section_path']))}  \n"
                        f"**Page:** {page_label(rec)} ({pdf_pages(rec)})"
                        f"  \n**Source:** [{rec['source_url']}]({rec['source_url']}) · {rec['licence']}")
            st.caption(f"chunk `{rec['chunk_id']}`"
                       + (f" · retrieval score {shown[label]['score']:.4f}" if shown[label]["score"] is not None
                          else " · selected by the dose lookup"))
            text = verifiable_text(rec)
            spans = []
            for q in quotes:
                if q["status"] == "verified":
                    st.markdown(f"✅ “{md(q['quote'])}”")
                    span = find_quote(q["quote"], text)
                    if span:
                        spans.append(span)
                elif q["status"] == "verified_wrong_label":
                    st.markdown(f"❌ “{md(q['quote'])}”  \nNot in \\[{label}\\]; it is in "
                                f"\\[{q['correct_label']}\\] (cited under the wrong label).")
                else:
                    st.markdown(f"❌ “{md(q['quote'])}”  \nNot found in this source ({q['reason']}).")
            if not quotes:
                st.markdown("❌ The answer uses this label but gives no quote from it.")
            if rec.get("source_discrepancy"):
                st.info(f"Reviewed source discrepancy: {md(rec['source_discrepancy'])}")
            st.markdown("**Source text**" + (" (verified quotes highlighted)" if spans else ""))
            st.markdown(highlighted_html(text, spans), unsafe_allow_html=True)


def render_result(result: dict[str, Any], checks: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    error = llm_unreachable(result)
    if error:
        st.error("**The language model could not be reached.** This question passed the gate and needs mistral "
                 "via Ollama. Start Ollama (open the Ollama app, or run `ollama serve`), run `ollama pull mistral` "
                 f"if you have not already, then ask again.\n\nDetails: `{error}`")
    elif not result.get("valid"):
        st.error("The model's output was not valid JSON with checkable citations, even after one retry, "
                 "so no answer is shown.")
    else:
        st.subheader("Answer")
        st.markdown(answer_html(result["answer"]), unsafe_allow_html=True)

    if "retrieval_query" in result:  # v2.2
        rw = result.get("rewrite") or {}
        if rw.get("accepted"):
            st.markdown(f"**Rewritten search query** (used for retrieval only): “{md(result['retrieval_query'])}”")
        else:
            st.markdown("**Rewritten search query:** none; retrieved with the original question "
                        f"(rewrite discarded: {md(str(rw.get('fallback_reason')))})")
    st.markdown(f"**Route:** {route_summary(result)}")
    render_gate(result)
    lat = result.get("latency_ms", {})
    name = PIPELINE_VERSION if result["pipeline"] == "v2.1" else f"{result['pipeline']} (experimental)"
    rewrite_s = f" · rewrite {lat['rewrite'] / 1000:.1f} s" if "rewrite" in lat else ""
    st.caption(f"Pipeline {name}{rewrite_s} · retrieval {lat.get('retrieval', 0):.0f} ms · "
               f"LLM {lat.get('llm', 0) / 1000:.1f} s · total {lat.get('total', 0) / 1000:.1f} s")

    unsupported = [f["value"] for f in checks["number_flags"] if not f["in_question"]]
    if unsupported:
        st.warning("**Unsupported numbers:** " + ", ".join(f"`{v}`" for v in unsupported)
                   + " appear in the answer but in none of the cited sources. Treat them as unverified.")
    if checks["unlabelled_number_sentences"]:
        st.warning("**Sentences with a number but no source label:** "
                   + " | ".join(f"“{md(s)}”" for s in checks["unlabelled_number_sentences"]))

    if result.get("valid") and not result.get("refused"):
        render_sources(result, checks, chunks)

    with st.expander("Top 5 retrieved chunks (bge-base)"):
        for r in result["retrieved"]:
            rec = chunks[r["chunk_id"]]
            st.markdown(f"`{r['score']:.4f}` \\[{r['label']}\\] {md(rec['doc'])} · "
                        f"{md(' > '.join(rec['section_path']))} · {page_label(rec)}")


def render_sidebar(answerer: Answerer, ready: bool, status: str) -> None:
    with st.sidebar:
        st.header("Example questions")
        st.caption("One per route, from the dev set (eval/questions.jsonl).")
        for route, qid, question in EXAMPLES:
            st.button(f"**{route}** ({qid}): {question}", key=f"ex-{qid}", on_click=_use_example,
                      args=(question,), width="stretch")

        st.header("Corpus")
        docs: dict[str, dict[str, Any]] = {}
        for c in answerer.chunks.values():
            d = docs.setdefault(c["doc_id"], {"doc": c["doc"], "url": c["source_url"], "licence": c["licence"],
                                              "n": 0})
            d["n"] += bool(c.get("index_default", True))
        for doc_id, d in sorted(docs.items()):
            st.markdown(f"**[{d['doc']}]({d['url']})**  \n{DOC_SCOPE.get(doc_id, '')} {d['n']} indexed chunks. "
                        f"Licence: {d['licence']}.")
        st.caption("© World Health Organization. Chunks are adaptations of the WHO works under CC BY-NC-SA 3.0 IGO "
                   "(non-commercial use only). WHO does not endorse this project.")

        st.header("How it works")
        cfg = answerer.config
        if cfg.pipeline == "v2.2":
            st.markdown("0. **Query rewriting** (v2.2 only): the LLM rewrites the question into a short search "
                        "query, used for retrieval only. The router and the answer still use your question.")
        st.markdown(
            f"1. **Retrieval**: bge-base embeddings find the top {cfg.top_k} chunks.\n"
            "2. **Routing**, before the gate: personal-advice questions get a fixed redirect; a drug named in "
            "the question but absent from the top 5 is refused; a weight in kg plus an AWaRe infection is "
            "answered from the dosing table by a template, without the LLM.\n"
            f"3. **Gate**: if the top-1 similarity is below {cfg.gate_threshold}, the question is refused.\n"
            f"4. **LLM**: {cfg.model} via Ollama (temperature {cfg.temperature:g}) answers only from the 5 "
            "sources, with an [Sn] label after each claim and verbatim quotes.\n"
            "5. **Citation verification**: every quote must occur in the cited chunk's source text; numbers in "
            "the answer must appear in a cited source.")

        st.header("Status")
        (st.success if ready else st.error)(status)


def _use_example(question: str) -> None:
    st.session_state["question"] = question
    st.session_state["run"] = True


# ------------------------------------------------------------------------------------------------ main


def main() -> None:
    st.set_page_config(page_title="WHO guideline RAG demo", page_icon="📄", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.warning(DISCLAIMER, icon="⚠️")
    st.title("Citation-grounded answers from WHO guidelines")
    with st.sidebar:
        choice = st.radio("Pipeline", list(PIPELINE_CHOICES), key="pipeline_choice",
                          help="v2.1 is the frozen pipeline behind the reported results. v2.2 adds LLM query "
                               "rewriting before retrieval; it is experimental.")
    pipeline = PIPELINE_CHOICES[choice]
    st.caption("Antibiotics (AWaRe 2022, primary care), type 2 diabetes (HEARTS-D 2020) and hypertension (2021). "
               + (f"Frozen pipeline {PIPELINE_VERSION}." if pipeline == "v2.1" else
                  "Experimental pipeline v2.2 (query rewriting): not the evaluated pipeline."))

    answerer = load_answerer(pipeline)
    cfg = answerer.config
    ready, status = ollama_status(cfg.ollama_url, cfg.model)
    render_sidebar(answerer, ready, status)
    if not ready:
        st.info(f"{status}  \nRedirects, drug refusals, dose lookups and gate refusals still work without it; "
                "questions that reach the LLM will not.")

    st.text_area("Your question", key="question", height=90,
                 placeholder="e.g. How long should amoxicillin be given to an adult with strep throat?")
    ask = st.button("Ask", type="primary")
    run = st.session_state.pop("run", False)
    question = (st.session_state.get("question") or "").strip()

    if (ask or run) and not question:
        st.warning("Type a question first.")
    elif ask or run:
        with st.spinner("Answering... the first LLM answer can take a minute while the model loads."):
            result = answerer.answer(question)
            checks = check_result(result, answerer.chunks)
        st.session_state["last"] = (result, checks)

    if "last" in st.session_state:
        result, checks = st.session_state["last"]
        if result["question"] != question:
            st.caption(f"Showing the answer to: “{md(result['question'])}”")
        render_result(result, checks, answerer.chunks)


main()
