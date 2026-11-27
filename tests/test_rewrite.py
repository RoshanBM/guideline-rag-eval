"""v2.2 query rewriting (fake LLM and retriever): only retrieval uses the rewritten query, the router
and the answer prompt use the original question, bad rewrites fall back to the question, and v2.1
is unchanged."""

from __future__ import annotations

import json

import pytest

from src.evaluate.relevance import load_chunks
from src.generate.answer import REWRITE_SYSTEM_PROMPT, Answerer, check_rewrite
from src.generate.config import PIPELINES, REDIRECT_MESSAGE, GenerationConfig
from src.generate.llm import ChatResult, OllamaError
from src.generate.router import build_lexicon

FIG1 = "who-hearts-d-2020-fig-1"


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict]:
    return {c["chunk_id"]: c for c in load_chunks()}


@pytest.fixture(scope="module")
def lexicon(chunks):
    return build_lexicon(list(chunks.values()))


class RecordingRetriever:
    name = "fake"

    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, query, k):
        self.queries.append(query)
        return self.hits[:k]


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, format=None):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(reply, {})


ANSWER = json.dumps({"answer": "Metformin first [S1].",
                     "citations": [{"label": "S1", "quote": "METFORMIN"}], "refused": False})


def rw(query: str) -> str:
    return json.dumps({"query": query})


def test_v22_is_an_option_and_v21_stays_the_default():
    assert "v2.2" in PIPELINES and GenerationConfig().pipeline == "v2.1"


def test_v22_retrieves_with_the_rewrite_and_answers_the_original_question(chunks):
    q = "New diabetic, sugars still high after a month of diet changes. What do I prescribe?"
    query = "type 2 diabetes adult first medication after diet fails"
    llm = FakeLLM([rw(query), ANSWER])
    retriever = RecordingRetriever([(FIG1, 0.9)])
    r = Answerer(GenerationConfig(pipeline="v2.2"), retriever, llm, chunks).answer(q)
    assert retriever.queries == [query]
    assert llm.calls[0][0]["content"] == REWRITE_SYSTEM_PROMPT and q in llm.calls[0][1]["content"]
    assert llm.calls[1][1]["content"].startswith(f"Question: {q}\n")  # answer prompt: the original question
    assert query not in llm.calls[1][1]["content"]
    assert r["retrieval_query"] == query and r["rewrite"]["accepted"] and r["rewrite"]["raw"] == rw(query)
    assert r["route"] == "llm" and "rewrite" in r["latency_ms"]


def test_v22_router_reads_the_original_question(chunks):
    llm = FakeLLM([rw("hypertension medication stop when blood pressure low")])
    r = Answerer(GenerationConfig(pipeline="v2.2"), RecordingRetriever([(FIG1, 0.9)]), llm, chunks).answer(
        "My home readings have been low. Can I skip my amlodipine for a few days?")
    assert r["route"] == "redirect" and r["answer"] == REDIRECT_MESSAGE and len(llm.calls) == 1


def test_v22_falls_back_to_the_question_when_the_rewrite_is_bad_or_the_llm_is_down(chunks):
    q = "Should all my diabetic patients be on aspirin?"
    for reply, reason in [(rw("aspirin 75 mg daily for diabetes"), "adds numbers"),
                          (rw("diabetes aspirin or metformin"), "adds drugs"),
                          ("not json", "not valid JSON"),
                          (OllamaError("cannot reach Ollama"), "LLM call failed")]:
        retriever = RecordingRetriever([(FIG1, 0.9)])
        a = Answerer(GenerationConfig(pipeline="v2.2"), retriever, FakeLLM([reply, ANSWER]), chunks)
        r = a.answer(q)
        assert retriever.queries == [q] and r["retrieval_query"] == q
        assert not r["rewrite"]["accepted"] and reason in r["rewrite"]["fallback_reason"]


def test_check_rewrite(lexicon):
    q = "Man with a water infection. How many days of trimethoprim?"
    assert check_rewrite(rw("lower urinary tract infection adult man trimethoprim duration"), q, lexicon) == (
        "lower urinary tract infection adult man trimethoprim duration", None)
    assert check_rewrite(rw("  spaced   out  "), q, lexicon) == ("spaced out", None)
    assert "too long" in check_rewrite(rw(" ".join(["word"] * 41)), q, lexicon)[1]
    assert "adds numbers" in check_rewrite(rw("trimethoprim 7 days men"), q, lexicon)[1]
    assert "adds drugs" in check_rewrite(rw("nitrofurantoin or trimethoprim for men"), q, lexicon)[1]
    assert check_rewrite(rw(""), q, lexicon)[0] is None
    # "type 2 diabetes" and "HbA1c" are names, not added numbers; "7.0" is
    d = "How do I know if a diabetic is well controlled without an HbA1c test?"
    assert check_rewrite(rw("type 2 diabetes glycaemic control monitoring without HbA1c"), d, lexicon)[1] is None
    assert "adds numbers not in the question: 7.0" in check_rewrite(rw("diabetes control fasting glucose 7.0"), d, lexicon)[1]
    # numbers and drugs from the question may stay
    assert check_rewrite(rw("child 9 kg acute otitis media amoxicillin dose"),
                         "Child weighs 9 kg and the ear infection needs treating. How much amoxicillin?",
                         lexicon)[1] is None


def test_v21_result_is_unchanged_by_the_v22_code(chunks):
    llm = FakeLLM([ANSWER])
    retriever = RecordingRetriever([(FIG1, 0.9)])
    r = Answerer(GenerationConfig(), retriever, llm, chunks).answer("What tablet first?", rewrite={"query": "x"})
    assert retriever.queries == ["What tablet first?"] and len(llm.calls) == 1
    assert "rewrite" not in r and "retrieval_query" not in r and "rewrite" not in r["latency_ms"]
