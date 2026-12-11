# Legal_assistant_bot
RAG-based legal document chatbot using FAISS and LLMs
## Evaluation

The assistant was evaluated on a hand-written set of 40 questions grounded in the project's legal documents: 35 answerable and 5 out-of-scope (IPC, GST, GDPR, etc.). Answerable questions include real-world scenarios, reasoning, comparisons of similar concepts, and multi-part questions that need information from more than one law.

**Pipeline under test:** MiniLM embeddings, FAISS (top-4 retrieval), and an LLM on Groq (`openai/gpt-oss-20b`) with a prompt that restricts answers to the retrieved context.

### Results

| Metric | Score |
|---|---|
| Retrieval hit-rate@4 | 97.1% (34/35) |
| MRR@4 | 0.833 |
| Answer correctness | 88.6% (31/35) |
| Faithfulness (answer grounded in retrieved text) | 74.3% (26/35) |
| Hallucination-free | 80.0% (28/35) |
| Refusal accuracy on out-of-scope questions | 100% (5/5) |

| Question type | n | Retrieval | Correctness |
|---|---|---|---|
| Scenario | 10 | 100% | 90% |
| Reasoning | 15 | 100% | 93% |
| Compare | 6 | 100% | 83% |
| Multi-part | 4 | 75% | 75% |

### Findings

- **Retrieval is strong.** The right document was retrieved for 34 of 35 answerable questions. The one miss was a maternity-dismissal question, which pulled the family-law file instead of the labour-law file.
- **Faithfulness is the weak spot.** In several answers the model added general legal knowledge that the short source documents do not contain (for example, that minors lack capacity to contract). The answers were correct but not fully grounded.
- **Over-cautious refusals.** In 3 cases the model said "I don't know" where the documents only partly answered the question, rather than giving the partial answer.
- **Refusal behaviour is reliable.** All 5 out-of-scope questions were declined correctly.

**Next steps:** tighten the prompt to forbid outside knowledge, add a reranker, and add BM25 hybrid search for multi-document questions.

### Limitations

- The question set is small and written by the author, so results are directional rather than a measure of real-world accuracy.
- Correctness and faithfulness are scored by an LLM judge that is the same model as the generator, which can favour its own style. Some judgments were spot-checked by hand.

### Reproduce

```bash
python evaluate.py
```

This reads `eval_questions.json`, runs retrieval and generation for each question, and writes per-question results to `eval_results.json`. A `GROQ_API_KEY` in `.env` is required. Progress is cached in `eval_cache.json`, so an interrupted run resumes where it stopped.
