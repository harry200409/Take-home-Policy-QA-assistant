from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from policy_qa import HybridRetriever, OllamaClient, answer_question, load_passages


def read_questions(path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("Each question must be a JSON object.")
                questions.append(value)
            except (json.JSONDecodeError, ValueError) as exc:
                questions.append(
                    {
                        "id": f"line-{line_number}",
                        "_input_error": f"Invalid question on line {line_number}: {exc}",
                    }
                )
    return questions


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def error_rows(
    questions: list[dict[str, Any]], message: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    answers = [
        {
            "id": question.get("id"),
            "answer": message,
            "citations": [],
        }
        for question in questions
    ]
    traces = [{"id": question.get("id"), "passages": []} for question in questions]
    return answers, traces


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Answer policy questions using the supplied corpus and local Ollama."
    )
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    args = parser.parse_args()

    try:
        questions = read_questions(args.questions)
    except OSError as exc:
        parser.error(f"Could not read questions file: {exc}")

    llm = OllamaClient.from_environment()
    if not llm.model:
        message = "LLM_MODEL is not set."
        print(message, file=sys.stderr)
        answers, traces = error_rows(questions, message)
        write_jsonl(args.out, answers)
        write_jsonl(args.trace, traces)
        return 1

    try:
        passages = load_passages(args.corpus)
        retriever = HybridRetriever(
            passages, cache_dir=Path(__file__).resolve().parent / ".cache"
        )
    except Exception as exc:
        message = f"Unable to build the document index: {exc}"
        print(message, file=sys.stderr)
        answers, traces = error_rows(questions, message)
        write_jsonl(args.out, answers)
        write_jsonl(args.trace, traces)
        return 1

    answers: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []

    for question in questions:
        question_id = question.get("id")
        try:
            answer, trace = answer_question(question, retriever, llm)
        except Exception as exc:
            message = f"Unable to answer this question: {exc}"
            print(f"Question {question_id!r}: {message}", file=sys.stderr)
            answer = {
                "id": question_id,
                "answer": message,
                "citations": [],
            }
            trace = {"id": question_id, "passages": []}
        answers.append(answer)
        traces.append(trace)

    write_jsonl(args.out, answers)
    write_jsonl(args.trace, traces)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())