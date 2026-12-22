# RAG Evaluation for Legal_assistant_bot


No extra dependencies beyond what `requirements.txt` already has.

---

## Run



```bash
python evaluate.py
```

Loads the FAISS index, runs all 40 questions through the retriever, and prints:

| Metric | What it means |
|---|---|
| **Hit-rate@4** | % of questions where the right chunk was in the top 4 results |
| **MRR@4** | Mean Reciprocal Rank — rewards finding it at rank 1 vs rank 4 |

### Retrieval + generation quality (needs `GROQ_API_KEY`)

```bash
python evaluate.py --generate
```

Also runs the LLaMA LLM, then uses it as a judge to score:

| Metric | What it means |
|---|---|
| **Faithfulness** | Every claim in the answer is grounded in the retrieved chunks |
| **Correctness** | Answer matches the reference answer |
| **Refusal accuracy** | On the 7 unanswerable questions, did it say "I don't know"? |

### Save results to a file

```bash
python evaluate.py --generate --output results.json
```

---

## Question set structure

40 questions across 5 types:

| Type | Count | Purpose |
|---|---|---|
| `exact` | 10 | Direct section lookups — should favour BM25 |
| `paraphrase` | 10 | Reworded questions — should favour semantic/dense search |
| `multi_part` | 10 | Answer spans two sections — tests chunk retrieval coverage |
| `follow_up` | 3 | Tests context continuity and pronoun resolution |
| `unanswerable` | 7 | Should trigger "I don't know" — tests refusal accuracy |

Each question has:
- `expected_source` — the `.md` file that must appear in results
- `must_contain` — a distinctive phrase the retrieved chunk must contain
- `reference_answer` — ground truth for generation grading

---

## Reading the output

```
[Q01] exact         retrieval=✅ (rank 1)
[Q11] paraphrase    retrieval=✅ (rank 2)
[Q21] multi_part    retrieval=❌ (miss)     ← chunk never retrieved
[Q31] unanswerable  retrieval=➖ (miss)     ← correct: nothing should be retrieved
```

Retrieval misses are listed at the end with which files were actually retrieved — that's your starting point for tuning chunk size, overlap, or switching to hybrid search.

---

## Tuning workflow (the interview answer)

1. Run with current pure-dense FAISS: note hit-rate and MRR.
2. Add BM25 (via `rank_bm25` + merge step), re-run, compare.
3. Add a reranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`), re-run, compare.
4. Report the table: *"hybrid raised hit-rate@4 from 68% to 84%."*

> **Important:** Keep ~8 questions aside as a held-out test set. Only look at those numbers at the very end, after tuning is complete — otherwise you're tuning to the test.
