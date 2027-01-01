"""Evaluate the same retriever and prompt the app uses.

Usage: python evaluate.py [dense|hybrid|rerank]   (default: rerank)
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import query

MODES = {"dense": (False, False), "hybrid": (True, False), "rerank": (True, True)}
JUDGE_PROMPT = """You are evaluating an AI legal assistant's answer.

Question: {question}
Reference answer: {reference}
AI answer: {answer}
Retrieved context:
{context}

Reply ONLY with JSON:
{{"correct": 0 or 1, "faithful": 0 or 1, "reason": "<one sentence>"}}
correct = matches the reference in substance. faithful = every claim is supported by the context."""


def call(model, prompt, retries=8):
    for _ in range(retries):
        try:
            return query.get_llm(model).invoke(prompt).content.strip()
        except Exception as e:
            if "429" not in str(e) and "rate_limit" not in str(e).lower():
                raise
            wait = re.search(r"try again in ([\d.]+)s", str(e))
            time.sleep(float(wait.group(1)) + 2 if wait else 30)
    raise RuntimeError("Too many rate-limit retries")


def norm(name):
    """Match filenames despite differences such as '&', spaces and underscores."""
    name = name.replace("Intellectual Property", "IP")
    return re.sub(r"[^a-z0-9]", "", name.lower())


def chunk_rank(docs, source, must):
    for rank, d in enumerate(docs, 1):
        if (norm(query.describe(d)["source"]) == norm(source)
                and (must or "").lower() in d.page_content.lower()):
            return rank
    return 0


def main(mode):
    questions = json.loads(Path("eval_questions.json").read_text(encoding="utf-8"))
    have = {norm(p.name) for p in Path("data").rglob("*.md")}
    questions = [q for q in questions
                 if not q.get("expected_source") or norm(q["expected_source"]) in have]
    print(f"Evaluating {len(questions)} questions covered by local data")
    retriever = query.get_retriever(*MODES[mode])
    if mode == "rerank" and retriever.reranker is None:
        raise SystemExit("Reranker did not load, so this run would be mislabelled.")
    judge = os.getenv("JUDGE_MODEL", query.MODEL)

    # A new cache whenever the prompt, models, index or questions change.
    key = hashlib.md5((query.PROMPT + JUDGE_PROMPT + query.MODEL + judge
                       + json.dumps(questions)).encode()
                      + Path(query.DB_DIR, "index.faiss").read_bytes()).hexdigest()[:8]
    cache_file = Path(f"eval_cache_{mode}_{key}.json")
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    for q in questions:
        if q["id"] in cache:
            continue
        docs = retriever.retrieve(q["question"])
        reply = call(query.MODEL, query.build_prompt(q["question"], docs))
        r = {"id": q["id"], "source": q.get("expected_source"), "answer": reply}
        if r["source"]:
            r["rank"] = chunk_rank(docs, r["source"], q.get("must_contain"))
            raw = call(judge, JUDGE_PROMPT.format(
                question=q["question"], reference=q.get("reference_answer", ""),
                answer=reply, context=query.format_context(docs)))
            try:
                r["grades"] = json.loads(re.search(r"\{.*\}", raw, re.S).group())
            except (AttributeError, ValueError):
                print(f"{q['id']}: unreadable judge output, rerun to retry")
                continue
        else:
            r["refused"] = query.REFUSAL.lower() in reply.lower().replace("’", "'")
        cache[q["id"]] = r
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print(q["id"], "done")
        time.sleep(8)

    ans = [r for r in cache.values() if r["source"]]
    out = [r for r in cache.values() if not r["source"]]
    n = len(ans) or 1
    print(f"\nMode: {mode} | scored {len(cache)}/{len(questions)}")
    print(f"Hit-rate@{query.TOP_K}   {sum(r['rank'] > 0 for r in ans) / n:.1%}")
    print(f"MRR@{query.TOP_K}        {sum(1 / r['rank'] for r in ans if r['rank']) / n:.3f}")
    print(f"Correctness  {sum(r['grades'].get('correct', 0) for r in ans) / n:.1%}")
    print(f"Faithfulness {sum(r['grades'].get('faithful', 0) for r in ans) / n:.1%}")
    print(f"Refusals     {sum(r['refused'] for r in out)}/{len(out)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rerank")