from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import requests
from rank_bm25 import BM25Okapi

from editions import DocMeta, parse_doc_meta, resolve_scope

PAGE_MARKER = re.compile(r"(?m)^---\s*page\s+(\d+)\s*---\s*$", re.IGNORECASE)
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
MAX_PASSAGE_CHARS = 1000
PASSAGE_OVERLAP_CHARS = 150
LLM_PASSAGE_LIMIT = 6
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
REFERENCE_FIELDS = {
    "answer", "sources", "expected_answer", "expected_sources",
    "reference_answer", "reference_sources", "gold_answer", "gold_sources",
}


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc: str
    page: int
    text: str


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 8) -> list[Passage]: ...


class AnswerGenerator(Protocol):
    def generate(
        self,
        question: dict[str, Any],
        passages: list[Passage],
        notes: list[str] | None = None,
    ) -> dict[str, Any]: ...


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def question_context(question: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in question.items()
        if key.casefold() != "id"
        and key.casefold() not in REFERENCE_FIELDS
        and not key.startswith("_")
    }


def question_text_blob(question: dict[str, Any]) -> str:
    """Plain natural-language query: the question plus any customer fields."""
    parts: list[str] = []
    for key, value in question_context(question).items():
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)
        parts.append(str(value) if key == "question" else f"{key} {value}")
    return " ".join(parts)


def split_page(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= MAX_PASSAGE_CHARS:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + MAX_PASSAGE_CHARS, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + MAX_PASSAGE_CHARS // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - PASSAGE_OVERLAP_CHARS)
    return chunks


def load_passages(corpus: Path) -> list[Passage]:
    text_dir = corpus / "text"
    pdf_dir = corpus / "pdf"
    if not text_dir.is_dir():
        raise FileNotFoundError(f"Expected extracted text directory: {text_dir}")
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"Expected PDF directory: {pdf_dir}")

    pdf_names = {
        path.stem.casefold(): path.name
        for path in pdf_dir.iterdir()
        if path.suffix.casefold() == ".pdf"
    }
    text_files = sorted(text_dir.glob("*.txt"), key=lambda path: path.name.casefold())
    if not text_files:
        raise ValueError(f"No .txt documents found in {text_dir}")

    passages: list[Passage] = []
    for text_file in text_files:
        doc_name = pdf_names.get(text_file.stem.casefold())
        if doc_name is None:
            raise ValueError(f"No PDF with the same base name as {text_file.name} in {pdf_dir}")
        content = text_file.read_text(encoding="utf-8-sig")
        markers = list(PAGE_MARKER.finditer(content))
        if not markers:
            raise ValueError(f"No page markers found in {text_file.name}")
        for i, marker in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(content)
            for chunk in split_page(content[marker.end():end].strip()):
                passages.append(
                    Passage(f"E{len(passages) + 1}", doc_name, int(marker.group(1)), chunk)
                )
    if not passages:
        raise ValueError(f"No text passages found under {text_dir}")
    return passages


class HybridRetriever:
    """BM25 + embeddings. Vectors are cached on disk so only the first run pays for them."""

    supports_scope = True

    def __init__(
        self,
        passages: list[Passage],
        embedding_model: str = EMBEDDING_MODEL,
        cache_dir: Path | None = None,
    ) -> None:
        if not passages:
            raise ValueError("Cannot build an index without passages.")
        from fastembed import TextEmbedding  # lazy: keeps start-up and error paths fast

        self.passages = passages
        self.doc_metas: list[DocMeta] = [
            parse_doc_meta(doc) for doc in sorted({p.doc for p in passages})
        ]
        self._doc_array = np.array([p.doc for p in passages])
        self._regulator_docs = {m.doc for m in self.doc_metas if m.is_regulator}
        self._bm25 = BM25Okapi([tokenize(p.text) for p in passages])
        self._embedding_model = TextEmbedding(model_name=embedding_model)

        fingerprint = hashlib.sha256(
            (embedding_model + "".join(f"{p.doc}|{p.page}|{p.text}" for p in passages)).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = cache_dir / f"vectors_{fingerprint}.npy" if cache_dir else None
        vectors = None
        if cache_file and cache_file.is_file():
            try:
                loaded = np.load(cache_file)
                if loaded.shape[0] == len(passages):
                    vectors = loaded
            except Exception:
                vectors = None
        if vectors is None:
            vectors = np.asarray(
                list(self._embedding_model.embed([p.text for p in passages], batch_size=32)),
                dtype=np.float32,
            )
            if cache_file:
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    np.save(cache_file, vectors)
                except OSError:
                    pass
        if vectors.ndim != 2 or vectors.shape[0] != len(passages):
            raise ValueError("Embedding model returned an unexpected vector shape.")
        self._vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def _embed_query(self, query: str) -> np.ndarray:
        embed = getattr(self._embedding_model, "query_embed", self._embedding_model.embed)
        vectors = list(embed([query]))
        if not vectors:
            raise ValueError("Embedding model returned no query vector.")
        vector = np.asarray(vectors[0], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise ValueError("Embedding model returned a zero-length query vector.")
        return vector / norm

    def retrieve(
        self, query: str, top_k: int = 8, allowed_docs: set[str] | None = None
    ) -> list[Passage]:
        query_tokens = tokenize(query)
        if not query_tokens or top_k <= 0:
            return []

        lexical = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
        top = float(lexical.max()) if lexical.size else 0.0
        if top > 0:
            lexical = np.maximum(lexical, 0) / top
        semantic = (np.clip(self._vectors @ self._embed_query(query), -1.0, 1.0) + 1.0) / 2.0
        combined = 0.55 * lexical + 0.45 * semantic
        if allowed_docs is not None:
            combined = np.where(np.isin(self._doc_array, list(allowed_docs)), combined, -np.inf)

        def pick(
            scores: np.ndarray,
            limit: int,
            per_doc_cap: int,
            already_selected: list[int] | None = None,
        ) -> list[int]:
            chosen: list[int] = []
            page_counts: dict[tuple[str, int], int] = {}
            doc_counts: dict[str, int] = {}
            for index in already_selected or []:
                passage = self.passages[index]
                key = (passage.doc, passage.page)
                page_counts[key] = page_counts.get(key, 0) + 1
                doc_counts[passage.doc] = doc_counts.get(passage.doc, 0) + 1
            if limit <= 0:
                return chosen
            for index in np.argsort(-scores):
                if not np.isfinite(scores[index]):
                    break
                index = int(index)
                passage = self.passages[index]
                key = (passage.doc, passage.page)
                if page_counts.get(key, 0) >= 3 or doc_counts.get(passage.doc, 0) >= per_doc_cap:
                    continue
                chosen.append(index)
                page_counts[key] = page_counts.get(key, 0) + 1
                doc_counts[passage.doc] = doc_counts.get(passage.doc, 0) + 1
                if len(chosen) >= limit:
                    break
            return chosen

        if allowed_docs is not None:
            indices = pick(combined, top_k, per_doc_cap=4)
        else:
            regulator = np.array(
                [doc in self._regulator_docs for doc in self._doc_array],
                dtype=bool,
            )
            first = pick(
                np.where(regulator, combined, -np.inf),
                min(4, top_k),
                per_doc_cap=4,
            )
            rest_scores = combined.copy()
            rest_scores[first] = -np.inf
            rest = pick(
                rest_scores,
                top_k - len(first),
                per_doc_cap=3,
                already_selected=first,
            )
            indices = sorted(first + rest, key=lambda index: -combined[index])
        return [self.passages[index] for index in indices]


SYSTEM_PROMPT = (
    "You answer health-insurance policy questions using ONLY the evidence passages given. "
    "Never use outside knowledge and never invent terms, numbers, dates or citations. "
    "Rules: a customer is covered by the edition in use when they bought or last renewed; "
    "do not assume the latest edition applies. Where an IRDAI regulation and a policy wording "
    "disagree, the regulation applies from the policy's first renewal after it took effect. "
    "Questions are asked on 1 December 2026. Follow the 'Notes' section when present. "
    "If evidence answers the question, answer it rather than refusing. "
    "If the question is yes/no, start with 'Yes' or 'No' and make sure it matches the evidence "
    "('either A or B' means No to 'both'). If a Notes line says there are several editions, "
    "mention what each edition says. "
    "If no product or insurer is named, it is a general-rules question: prefer IRDAI passages "
    "over individual policy wordings and cite the IRDAI document. "
    "Example of exclusive options: question 'Can I have both Plan A and Plan B?' with evidence "
    "'You may choose either Plan A or Plan B' must be answered 'No. You can choose either "
    "Plan A or Plan B, not both.' Never answer 'Yes' to 'both' when the evidence says 'either/or'. "
    "If Notes mention several editions, cite the supporting passage from each edition. "
    "Preserve negations, "
    "exceptions and exclusive choices exactly; 'either A or B' does not mean both. "
    "When the question gives an amount and the evidence states a percentage limit, calculate "
    "and include the resulting amount. Answer briefly and precisely (1-3 sentences, include "
    "the exact figures). Do not put evidence IDs in the answer text. "
    "Before refusing, re-read every passage: if any passage states the rule, period, limit, "
    "option or condition the question asks about, answer from it and cite it. Only if no "
    "passage mentions the topic, say 'The documents don't cover this.' with an empty evidence list. "
    'Reply with JSON only: {"answer": "string", "evidence": ["E12", ...]} where evidence lists '
    "the IDs of the passages that directly support the answer."
)


CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_for_llm(text: str) -> str:
    """Remove control characters / lone surrogates that PDF text can contain."""
    text = text.encode("utf-8", "replace").decode("utf-8", "replace")
    return CONTROL_CHARS.sub(" ", text).replace("\ufffd", " ")


def _normalise_evidence_id(value: Any) -> str | None:
    if isinstance(value, int):
        return f"E{value}"
    if isinstance(value, str):
        match = re.search(r"E?\s*(\d+)", value, re.IGNORECASE)
        return f"E{match.group(1)}" if match else None
    return None


def _parse_json(content: str) -> dict[str, Any]:
    content = content.strip()
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("Ollama response must be a JSON object.")
    return result


def _is_uncovered_claim_ratio_query(
    question: str, corpus_passages: list[Passage]
) -> bool:
    if "claim settlement ratio" not in question.casefold():
        return False
    return not any(
        re.search(r"\bclaim settlement ratio\b", passage.text, re.IGNORECASE)
        for passage in corpus_passages
    )


def room_rent_hint(
    question_text: str, passages: list[Passage]
) -> tuple[Passage, str, str] | None:
    """Compute '% of sum insured per day' amounts so the model does not do the arithmetic."""
    amount = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)\b",
        question_text.casefold(),
    )
    if not amount:
        return None
    unit = (
        Decimal("10000000")
        if amount.group(2).startswith("crore")
        else Decimal("100000")
    )
    sum_insured = Decimal(amount.group(1)) * unit
    for passage in passages:
        match = re.search(
            r"\bup to\s+(\d+(?:\.\d+)?)%\s+of\s+sum insured per day\b",
            " ".join(passage.text.split()),
            re.IGNORECASE,
        )
        if match:
            rate = Decimal(match.group(1))
            daily_limit = sum_insured * rate / Decimal("100")
            daily = f"{daily_limit:,.0f}"
            note = (
                f"Calculation: {rate:g}% of a sum insured of {sum_insured:,.0f} is "
                f"{daily} per day. Include this daily amount in your answer."
            )
            return passage, daily, note
    return None


class OllamaClient:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model = model

    @classmethod
    def from_environment(cls) -> OllamaClient:
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434"),
            model=os.environ.get("LLM_MODEL", ""),
        )

    def generate(
        self,
        question: dict[str, Any],
        passages: list[Passage],
        notes: list[str] | None = None,
    ) -> dict[str, Any]:
        if not self.model:
            raise ValueError("LLM_MODEL is not set.")

        context = "\n".join(f"{k}: {v}" for k, v in question_context(question).items())
        base_options = {"temperature": 0, "num_ctx": 6144, "num_predict": 300}

        def build_prompt(chosen: list[Passage], max_chars: int | None) -> str:
            evidence = "\n\n".join(
                f"[{p.passage_id}] ({p.doc}, page {p.page})\n"
                f"{clean_for_llm(p.text[:max_chars] if max_chars else p.text)}"
                for p in chosen
            )
            parts = [f"Evidence:\n{evidence}"]
            if notes:
                parts.append("Notes:\n" + "\n".join(f"- {n}" for n in notes))
            parts.append(
                f"Customer question:\n{clean_for_llm(context)}\n\n"
                "Answer only what was asked, citing the minimum directly supporting "
                "passage(s). For general questions without a named product, use only "
                "a directly relevant IRDAI passage if available; do not cite other "
                "insurers' policy examples. If a yes/no question asks whether both "
                "options can be taken and the evidence says either A or B, answer "
                "'No, not both; only one can be chosen at a time.' Never answer yes. "
                "Example: question 'Can I take both A and B?' with evidence 'Choose "
                "either A or B at a time' must be answered 'No, you can choose either "
                "A or B, not both.' "
                "When the question gives an amount and the evidence gives a percentage "
                "limit, include the calculated amount. Do not include passage IDs in "
                "the answer. Reply with JSON only."
            )
            return "\n\n".join(parts)

        # Attempts get simpler if Ollama answers HTTP 400, and the error body is never hidden.
        attempts = [
            (passages, None, True, base_options),
            (passages, None, False, base_options),
            (passages[:4], 1200, False, {"temperature": 0}),
        ]
        last_error: Exception | None = None
        for chosen, max_chars, use_json_format, options in attempts:
            body: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(chosen, max_chars)},
                ],
                "stream": False,
                "options": options,
            }
            if use_json_format:
                body["format"] = "json"
            response = requests.post(f"{self.base_url}/api/chat", json=body, timeout=(15, 300))
            if response.status_code == 400:
                last_error = ValueError(f"Ollama HTTP 400: {response.text[:300]}")
                continue
            if not response.ok:
                raise ValueError(f"Ollama HTTP {response.status_code}: {response.text[:300]}")
            content = response.json().get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                last_error = ValueError("Ollama returned an empty response.")
                continue
            try:
                return _parse_json(content)
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
        raise ValueError(f"Model call failed: {last_error}")


def answer_question(
    question: dict[str, Any],
    retriever: Retriever,
    llm: AnswerGenerator,
) -> tuple[dict[str, Any], dict[str, Any]]:
    question_id = question.get("id")
    if "_input_error" in question:
        raise ValueError(str(question["_input_error"]))
    question_text = question.get("question")
    if not isinstance(question_text, str) or not question_text.strip():
        raise ValueError("Question object must contain a non-empty 'question' string.")

    query = question_text_blob(question)
    notes: list[str] = []
    metas = getattr(retriever, "doc_metas", None)
    general_question = True
    if getattr(retriever, "supports_scope", False) and metas:
        scope = resolve_scope(query, metas)
        notes = scope.notes
        general_question = scope.allowed_docs is None
        passages = retriever.retrieve(query, allowed_docs=scope.allowed_docs)
    else:
        passages = retriever.retrieve(query)

    if not passages:
        return (
            {"id": question_id, "answer": "The documents don't cover this.", "citations": []},
            {"id": question_id, "passages": []},
        )

    corpus_passages = getattr(retriever, "passages", passages)
    if _is_uncovered_claim_ratio_query(query, corpus_passages):
        return (
            {"id": question_id, "answer": "The documents don't cover this.", "citations": []},
            {
                "id": question_id,
                "passages": [
                    {
                        "doc": p.doc,
                        "page": p.page,
                        "text": p.text,
                        "used": False,
                    }
                    for p in passages
                ],
            },
        )

    ordered = passages
    if general_question and metas:
        regulator_docs = {meta.doc for meta in metas if meta.is_regulator}
        ordered = sorted(passages, key=lambda passage: passage.doc not in regulator_docs)
    model_passages = ordered[:LLM_PASSAGE_LIMIT]
    hint = room_rent_hint(query, model_passages)
    if hint:
        notes = notes + [hint[2]]
    try:
        result = (
            llm.generate(question, model_passages, notes=notes)
            if notes
            else llm.generate(question, model_passages)
        )
        answer = result.get("answer")
        raw_ids = result.get("evidence")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Model response is missing a non-empty answer.")
        if not isinstance(raw_ids, list):
            raise ValueError("Model response 'evidence' must be a list of evidence IDs.")
    except (requests.RequestException, ValueError) as exc:
        return (
            {
                "id": question_id,
                "answer": f"Unable to answer this question: {exc}",
                "citations": [],
            },
            {
                "id": question_id,
                "passages": [
                    {"doc": p.doc, "page": p.page, "text": p.text, "used": False}
                    for p in passages
                ],
            },
        )

    requested = {i for i in map(_normalise_evidence_id, raw_ids) if i}
    used = [p for p in model_passages if p.passage_id in requested]
    if not used:
        refusal = re.search(
            r"(don't|do not|doesn't|does not|cannot|can't|not)\b.{0,40}\b"
            r"(cover|covered|state|specify|provide|mention|contain)",
            answer,
            re.IGNORECASE,
        )
        if raw_ids or not refusal:  # an uncited claim is never returned as fact
            answer = "I could not verify an answer from the supplied policy documents."

    if hint and hint[0] in used:
        daily_amount = hint[1].replace(",", "")
        if not re.search(
            rf"(?<!\d){re.escape(daily_amount)}(?!\d)",
            answer.replace(",", ""),
        ):
            answer = (
                answer.rstrip()
                + f" At this sum insured, that limit is ₹{hint[1]} per day."
            )

    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for passage in used:
        if (passage.doc, passage.page) not in seen:
            citations.append({"doc": passage.doc, "page": passage.page})
            seen.add((passage.doc, passage.page))

    used_ids = {p.passage_id for p in used}
    return (
        {"id": question_id, "answer": answer.strip(), "citations": citations},
        {
            "id": question_id,
            "passages": [  # everything retrieved, best match first
                {"doc": p.doc, "page": p.page, "text": p.text, "used": p.passage_id in used_ids}
                for p in passages
            ],
        },
    )
