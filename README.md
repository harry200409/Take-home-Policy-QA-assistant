# Policy Q&A assistant

A small question-answering tool for a health insurance advisory desk. It answers
only from the supplied policy documents and cites the PDF and page for each answer.
Python 3.12 (see `.python-version`), CPU only, local Ollama model, no paid services.

**Built and tested with:** `gemma3:4b` through Ollama on a Windows laptop (no GPU).

## How to run
```powershell
pip install -r requirements.txt
$env:LLM_BASE_URL = "http://localhost:11434"
$env:LLM_MODEL = "gemma3:4b"
python run.py --corpus ./corpus --questions ./questions.jsonl --out ./answers.jsonl --trace ./trace.jsonl
```
The first run downloads a small embedding model (`bge-small-en-v1.5`), builds the index
from `corpus/text/` and caches the vectors in `.cache/`, so later runs start faster.

## Main choices and why
- **Page-based passages.** Each passage keeps its PDF name and page number, so every citation is a real page.
- **Hybrid search.** BM25 plus embeddings. When a question names no product, I make sure the best IRDAI pages are included, because those are usually general-rule questions.
- **Edition and date rules live in code, not in the prompt.** The product is detected from the question, the edition is chosen from the UIN filing year and the purchase/renewal date, and search is limited to that edition. A small model is unreliable at this kind of reasoning, so it only receives the result as a short note.
- **The model cannot invent citations.** It returns passage IDs and the code turns them into document and page. An answer with no cited evidence is replaced by "could not verify", except a clear refusal.
- **Two small guards.** A percentage-of-sum-insured amount is calculated in code and handed to the model as a hint, and a claim-settlement-ratio question is refused when that phrase appears nowhere in the corpus. Nothing is hard-coded to the practice answers; the model writes every answer.
- **Failures don't stop the run.** A failed question gets an answer saying what went wrong, and the trace still lists the passages found.


## Cost and speed
Normally 1 model call per question. HTTP 400, an empty reply or broken JSON triggers a retry, up to 3 attempts.
On CPU with `gemma3:4b`, the six practice questions took 209 to 361 seconds across runs, roughly 35 to 60 seconds each.
I did not record first-run versus cached index times.

## With more time
- Better table extraction, since room-rent and sum-insured tables are the hardest parts to read.
- Following references between documents.
- A check that each answer is really supported by its cited passages.
- A much larger set of test questions.

## Time spent
About 4-5 hours of focused work on the final version (estimated, not tracked).
