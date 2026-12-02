# Policy Q&A assistant

Answers health-insurance questions using only the supplied policy documents and
cites the source PDF and page. Runs on Python 3.12/Windows with local Ollama;
no paid API is used.

## Run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LLM_BASE_URL = "http://localhost:11434"
$env:LLM_MODEL = "gemma3:4b"
.\.venv\Scripts\python.exe run.py --corpus .\corpus --questions .\questions_practice.jsonl --out .\answers.jsonl --trace .\trace.jsonl
```

The exercise corpus and questions are supplied separately and are not included
in this repository. On first run, the app downloads its CPU embedding model,
builds the index from `corpus/text/`, and caches vectors in `.cache/`.

## Design and limitations

- Pages are split into overlapping passages. Retrieval combines BM25 and CPU
  embeddings, limits repeated pages/documents, and prioritizes IRDAI passages
  for general questions.
- Product and edition are selected deterministically from the product name,
  UIN filing year, and purchase/renewal date. Without a date, matching editions
  are both searched. IRDAI rules take effect at the policy's first renewal
  after the rule takes effect.
- The model sees at most six passages and returns evidence IDs; the app maps
  those IDs to PDF/page citations and declines unsupported uncited claims. A
  corpus-wide claim-settlement-ratio guard refuses when the metric is absent.
- `room_rent_hint` calculates a percentage limit from the supplied sum insured;
  the amount is added only when the supporting passage was cited.
- With more time, I would improve table extraction, cross-reference following,
  answer/evidence entailment checks, and evaluation-set size.

## Validation

All 21 unit tests pass (`python -m unittest discover -s tests`). Tested on CPU
with `gemma3:4b` on Windows: six practice questions took 350 seconds (~58 seconds
each); earlier runs took 209 and 361 seconds, so roughly 35–60 seconds per
question. Normally there is one model call; HTTP 400, empty responses, or
malformed JSON can trigger retries, up to three attempts.

In a six-question `gemma3:1b` comparison (187 seconds), p01, p02, and p05
returned invalid evidence-list errors; p03 returned only “30” with an unrelated
citation; p04 listed only one eligible room category. p06 refused correctly.
This is a small smoke test, not a broad evaluation. First-run and cached index
times were not recorded. Task time is estimated at 1.5 hours, not tracked.
