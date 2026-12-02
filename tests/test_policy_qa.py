from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editions import parse_doc_meta
from policy_qa import (
    HybridRetriever,
    OllamaClient,
    Passage,
    answer_question,
    load_passages,
    split_page,
)


class FakeRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self.query = ""

    def retrieve(self, query: str) -> list[Passage]:
        self.query = query
        return self.passages


class ScopedFakeRetriever(FakeRetriever):
    supports_scope = True

    def __init__(self, passages: list[Passage]) -> None:
        super().__init__(passages)
        self.doc_metas = [parse_doc_meta(doc) for doc in {p.doc for p in passages}]

    def retrieve(
        self, query: str, allowed_docs: set[str] | None = None
    ) -> list[Passage]:
        self.query = query
        if allowed_docs is None:
            return self.passages
        return [passage for passage in self.passages if passage.doc in allowed_docs]


class FakeLLM:
    def __init__(self, result: dict[str, object] | None = None) -> None:
        self.question: dict[str, object] = {}
        self.passages: list[Passage] = []
        self.notes: list[str] = []
        self.result = result

    def generate(
        self,
        question: dict[str, object],
        passages: list[Passage],
        notes: list[str] | None = None,
    ) -> dict[str, object]:
        self.question = question
        self.passages = passages
        self.notes = notes or []
        if self.result is not None:
            return self.result
        return {"answer": "Supported answer.", "evidence": ["E1", "unknown"]}


class EmptyEvidenceLLM:
    def generate(
        self, question: dict[str, object], passages: list[Passage]
    ) -> dict[str, object]:
        return {"answer": "Unsupported answer.", "evidence": []}


class LastPassageLLM:
    def __init__(self) -> None:
        self.passages: list[Passage] = []

    def generate(
        self, question: dict[str, object], passages: list[Passage]
    ) -> dict[str, object]:
        self.passages = passages
        return {"answer": "Supported answer.", "evidence": [passages[-1].passage_id]}


class PolicyQATests(unittest.TestCase):
    def test_retriever_prioritizes_regulations_then_diversifies(self) -> None:
        passages = [
            Passage(f"E{index + 1}", doc, page, "query evidence")
            for index, (doc, page) in enumerate(
                [
                    ("IRDAI_Health-Circular.pdf", 1),
                    ("IRDAI_Health-Circular.pdf", 2),
                    ("IRDAI_Health-Circular.pdf", 3),
                    ("IRDAI_Health-Circular.pdf", 4),
                    ("Acme_Product.pdf", 1),
                    ("Acme_Product.pdf", 2),
                    ("Acme_Product.pdf", 3),
                    ("Acme_Product.pdf", 4),
                    ("Other_Product.pdf", 1),
                    ("Other_Product.pdf", 2),
                    ("Other_Product.pdf", 3),
                    ("Other_Product.pdf", 4),
                ]
            )
        ]

        class FakeEmbedding:
            def embed(self, texts: list[str], batch_size: int = 32) -> object:
                return iter([[1.0, 0.0] for _ in texts])

        fastembed = types.ModuleType("fastembed")
        fastembed.TextEmbedding = lambda model_name: FakeEmbedding()
        with patch.dict(sys.modules, {"fastembed": fastembed}):
            retriever = HybridRetriever(passages)

        lexical_scores = np.array(
            [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            dtype=np.float32,
        )
        with (
            patch.object(retriever._bm25, "get_scores", return_value=lexical_scores),
            patch.object(
                retriever,
                "_embed_query",
                return_value=np.array([1.0, 0.0], dtype=np.float32),
            ),
        ):
            selected = retriever.retrieve("query", top_k=8)
            scoped = retriever.retrieve(
                "query", top_k=8, allowed_docs={"Acme_Product.pdf"}
            )
            empty = retriever.retrieve("query", top_k=0)

        self.assertEqual([p.doc for p in selected[:4]], ["IRDAI_Health-Circular.pdf"] * 4)
        self.assertEqual([p.doc for p in selected[4:7]], ["Acme_Product.pdf"] * 3)
        self.assertEqual([p.doc for p in selected[7:]], ["Other_Product.pdf"])
        self.assertEqual([p.doc for p in scoped], ["Acme_Product.pdf"] * 4)
        self.assertEqual(empty, [])

    def test_cli_writes_failures_without_building_index_when_model_missing(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            questions_path = temp_path / "questions.jsonl"
            out_path = temp_path / "answers.jsonl"
            trace_path = temp_path / "trace.jsonl"
            questions_path.write_text(
                json.dumps({"id": "q1", "question": "Question?"}) + "\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.pop("LLM_MODEL", None)

            result = subprocess.run(
                [
                    sys.executable,
                    str(project_dir / "run.py"),
                    "--corpus",
                    str(temp_path / "missing-corpus"),
                    "--questions",
                    str(questions_path),
                    "--out",
                    str(out_path),
                    "--trace",
                    str(trace_path),
                ],
                cwd=project_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            answers = [json.loads(line) for line in out_path.read_text().splitlines()]
            traces = [json.loads(line) for line in trace_path.read_text().splitlines()]

        self.assertEqual(result.returncode, 1)
        self.assertIn("LLM_MODEL is not set.", result.stderr)
        self.assertEqual(answers[0]["id"], "q1")
        self.assertEqual(answers[0]["citations"], [])
        self.assertEqual(traces[0]["passages"], [])

    def test_load_passages_preserves_page_and_pdf_citation_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus = Path(temp_dir)
            (corpus / "text").mkdir()
            (corpus / "pdf").mkdir()
            (corpus / "pdf" / "Example.PDF").touch()
            (corpus / "text" / "Example.txt").write_text(
                "--- page 2 ---\nPage two text.\n--- page 5 ---\nPage five text.",
                encoding="utf-8",
            )

            passages = load_passages(corpus)

        self.assertEqual(
            [(passage.doc, passage.page, passage.text) for passage in passages],
            [
                ("Example.PDF", 2, "Page two text."),
                ("Example.PDF", 5, "Page five text."),
            ],
        )

    def test_split_page_bounds_long_chunks_with_overlap(self) -> None:
        text = "word " * 500

        chunks = split_page(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1800 for chunk in chunks))
        self.assertTrue(set(chunks[0].split()[-20:]) & set(chunks[1].split()[:20]))

    def test_answer_uses_only_model_selected_valid_evidence_and_no_gold_labels(self) -> None:
        passage = Passage("E1", "Policy.pdf", 4, "Policy evidence.")
        retriever = FakeRetriever([passage])
        llm = FakeLLM()
        question = {
            "id": "q1",
            "question": "What does this policy cover?",
            "answer": "REFERENCE ANSWER",
            "sources": [{"doc": "Secret.pdf", "page": 99}],
        }

        answer, trace = answer_question(question, retriever, llm)

        self.assertNotIn("REFERENCE ANSWER", retriever.query)
        self.assertNotIn("Secret.pdf", retriever.query)
        self.assertEqual(answer["citations"], [{"doc": "Policy.pdf", "page": 4}])
        self.assertEqual(trace["passages"][0]["text"], "Policy evidence.")

    def test_model_receives_limited_passages_and_cites_selected_evidence(self) -> None:
        passages = [
            Passage(f"E{index}", "Policy.pdf", index, f"Evidence {index}.")
            for index in range(1, 7)
        ]
        llm = LastPassageLLM()

        answer, trace = answer_question(
            {"id": "q1", "question": "What does this policy cover?"},
            FakeRetriever(passages),
            llm,
        )

        self.assertEqual(
            [p.passage_id for p in llm.passages],
            ["E1", "E2", "E3", "E4", "E5", "E6"],
        )
        self.assertEqual(answer["citations"], [{"doc": "Policy.pdf", "page": 6}])
        self.assertEqual(len(trace["passages"]), 6)
        self.assertTrue(trace["passages"][5]["used"])

    def test_answer_without_usable_evidence_does_not_claim_not_covered(self) -> None:
        passage = Passage("E1", "Policy.pdf", 4, "Policy evidence.")
        retriever = FakeRetriever([passage])

        answer, trace = answer_question(
            {"id": "q1", "question": "What does this policy cover?"},
            retriever,
            EmptyEvidenceLLM(),
        )

        self.assertEqual(
            answer["answer"],
            "I could not verify an answer from the supplied policy documents.",
        )
        self.assertEqual(answer["citations"], [])
        self.assertFalse(trace["passages"][0]["used"])

    def test_room_rent_percentage_is_passed_as_a_model_hint(self) -> None:
        passage = Passage(
            "E1",
            "Policy.pdf",
            6,
            "Room Rent Criteria: Up to 1% of sum insured per day.",
        )
        llm = FakeLLM()

        answer, _ = answer_question(
            {
                "id": "q1",
                "question": "With a 5 lakh sum insured, what room rent limit applies?",
            },
            FakeRetriever([passage]),
            llm,
        )

        self.assertEqual(answer["citations"], [{"doc": passage.doc, "page": 6}])
        self.assertEqual(len(llm.notes), 1)
        self.assertIn(
            "1% of a sum insured of 500,000 is 5,000 per day",
            llm.notes[0],
        )
        self.assertIn("₹5,000 per day", answer["answer"])

        unsupported, _ = answer_question(
            {
                "id": "q2",
                "question": "With a 5 lakh sum insured, what room rent limit applies?",
            },
            FakeRetriever([passage]),
            FakeLLM({"answer": "It has a room-rent limit.", "evidence": []}),
        )
        self.assertNotIn("5,000", unsupported["answer"])

    def test_model_orders_regulatory_passages_only_for_general_questions(self) -> None:
        policy = Passage(
            "E1",
            "StarHealth_Assure_policy-wording.pdf",
            1,
            "Policy evidence.",
        )
        regulation = Passage("E2", "IRDAI_Health-Circular.pdf", 1, "Regulatory evidence.")
        retriever = ScopedFakeRetriever([policy, regulation])
        general_llm = FakeLLM()
        product_llm = FakeLLM()

        answer_question(
            {"id": "q1", "question": "What is the general rule in these documents?"},
            retriever,
            general_llm,
        )
        answer_question(
            {"id": "q2", "question": "What does my Star Health Assure policy say?"},
            retriever,
            product_llm,
        )

        self.assertEqual(general_llm.passages[0], regulation)
        self.assertEqual(product_llm.passages[0], policy)

    def test_ollama_prompt_does_not_send_reference_answers_or_sources(self) -> None:
        client = OllamaClient("http://localhost:11434", "test-model")
        passage = Passage("E1", "Policy.pdf", 4, "Policy evidence.")
        response = Mock()
        response.json.return_value = {
            "message": {
                "content": json.dumps({"answer": "Supported.", "evidence": ["E1"]})
            }
        }

        with patch("policy_qa.requests.post", return_value=response) as post:
            client.generate(
                {
                    "id": "q1",
                    "question": "What is covered?",
                    "answer": "REFERENCE ANSWER",
                    "sources": [{"doc": "Secret.pdf", "page": 99}],
                },
                [passage],
            )

        body = post.call_args.kwargs["json"]
        prompt = body["messages"][1]["content"]
        system_prompt = body["messages"][0]["content"]
        self.assertEqual(
            body["options"],
            {"temperature": 0, "num_ctx": 6144, "num_predict": 300},
        )
        self.assertNotIn("REFERENCE ANSWER", prompt)
        self.assertNotIn("Secret.pdf", prompt)
        self.assertIn("What is covered?", prompt)
        self.assertLess(prompt.index("Evidence:"), prompt.index("Customer question:"))
        self.assertIn("Never answer 'Yes' to 'both'", system_prompt)
        self.assertIn("cite the supporting passage from each edition", system_prompt)
        self.assertIn("Never answer yes.", prompt)
        self.assertTrue(
            prompt.endswith(
                "Do not include passage IDs in the answer. Reply with JSON only."
            )
        )


if __name__ == "__main__":
    unittest.main()
