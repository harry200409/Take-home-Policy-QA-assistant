from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editions import parse_doc_meta
from policy_qa import HybridRetriever, Passage, answer_question, tokenize

REG = "IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf"
POL = "StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf"


def make_retriever(passages: list[Passage]) -> HybridRetriever:
    """Create a BM25 retriever with a constant semantic score."""
    retriever = object.__new__(HybridRetriever)
    retriever.passages = passages
    retriever.doc_metas = [
        parse_doc_meta(doc) for doc in sorted({passage.doc for passage in passages})
    ]
    retriever._doc_array = np.array([passage.doc for passage in passages])
    retriever._regulator_docs = {
        meta.doc for meta in retriever.doc_metas if meta.is_regulator
    }
    retriever._bm25 = BM25Okapi([tokenize(passage.text) for passage in passages])
    retriever._vectors = np.ones((len(passages), 2), dtype=np.float32)
    retriever._embed_query = lambda query: np.ones(2, dtype=np.float32)
    return retriever


class FakeLLM:
    def __init__(
        self,
        result: dict[str, object] | None = None,
        error: Exception | None = None,
    ):
        self.result = result
        self.error = error
        self.called = False

    def generate(
        self,
        question: dict[str, object],
        passages: list[Passage],
        notes: list[str] | None = None,
    ) -> dict[str, object]:
        self.called = True
        if self.error:
            raise self.error
        if self.result is None:
            raise AssertionError("A model result is required.")
        return self.result


def corpus() -> list[Passage]:
    passages = [
        Passage("E1", POL, 1, "room rent hospital cashless claim policy cover free look")
    ]
    passages += [
        Passage(
            f"E{i + 2}",
            POL,
            i + 2,
            f"policy hospital cover room rent filler {i}",
        )
        for i in range(10)
    ]
    passages.append(
        Passage("E20", REG, 6, "free look period thirty days cancel policy regulation")
    )
    passages.append(
        Passage("E21", POL, 20, "The claim settlement ratio is a reported metric.")
    )
    return passages


class BehaviourTests(unittest.TestCase):
    def test_general_question_always_includes_regulator_page(self) -> None:
        selected = make_retriever(corpus()).retrieve(
            "How long is the free look period to cancel?", top_k=6
        )

        self.assertIn(REG, [passage.doc for passage in selected])

    def test_retriever_allows_three_chunks_per_page(self) -> None:
        passages = [
            Passage(f"E{index}", POL, 6, f"room rent limit evidence {index}")
            for index in range(1, 5)
        ]
        retriever = make_retriever(passages)
        retriever._bm25.get_scores = lambda tokens: np.array(
            [4, 3, 2, 1], dtype=np.float32
        )

        selected = retriever.retrieve(
            "room rent", top_k=4, allowed_docs={POL}
        )

        self.assertEqual(len(selected), 3)
        self.assertEqual({passage.page for passage in selected}, {6})

    def test_refusal_without_evidence_is_kept(self) -> None:
        question = {"id": "x", "question": "Best claim settlement ratio?"}
        llm = FakeLLM(
            {"answer": "The documents don't cover this.", "evidence": []}
        )

        answer, _ = answer_question(question, make_retriever(corpus()), llm)

        self.assertTrue(llm.called)
        self.assertEqual(answer["answer"], "The documents don't cover this.")
        self.assertEqual(answer["citations"], [])

    def test_uncited_claim_is_not_returned(self) -> None:
        question = {"id": "x", "question": "How long is the free look period?"}
        llm = FakeLLM({"answer": "It is 15 days.", "evidence": []})

        answer, _ = answer_question(question, make_retriever(corpus()), llm)

        self.assertIn("could not verify", answer["answer"])
        self.assertEqual(answer["citations"], [])

    def test_model_failure_keeps_retrieved_passages_in_trace(self) -> None:
        question = {"id": "x", "question": "How long is the free look period?"}

        answer, trace = answer_question(
            question,
            make_retriever(corpus()),
            FakeLLM(error=ValueError("boom")),
        )

        self.assertTrue(answer["answer"].startswith("Unable to answer"))
        self.assertGreater(len(trace["passages"]), 0)


if __name__ == "__main__":
    unittest.main()
