"""
evaluate.py - Real RAG evaluation for Legal_assistant_bot
Retrieval (FAISS) + generation (Groq) + LLM-judge scoring.
Rate-limit safe: retries on 429 and resumes from eval_cache.json.

Run:  python evaluate.py
Fresh start: delete eval_cache.json
"""
import warnings
warnings.filterwarnings("ignore")

import os, json, time, re
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

K         = 4
DB_DIR    = "faiss_index"
MODEL     = "openai/gpt-oss-20b"
QUESTIONS = "eval_questions.json"
CACHE     = "eval_cache.json"
PAUSE     = 8        # seconds between questions (keeps under 8000 TPM)

questions = json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))
print(f"Loaded {len(questions)} questions")

cache = json.loads(Path(CACHE).read_text(encoding="utf-8")) if Path(CACHE).exists() else {}
if cache:
    print(f"Resuming: {len(cache)} questions already done")

print("Loading FAISS index...")
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
embeddings  = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)
retriever   = vectorstore.as_retriever(search_kwargs={"k": K})

groq_key = os.environ.get("GROQ_API_KEY", "")
if not groq_key:
    raise SystemExit("GROQ_API_KEY not set in .env")
from langchain_groq import ChatGroq
llm = ChatGroq(model_name=MODEL, temperature=0, api_key=groq_key)
print(f"Ready ({MODEL})\n")

RAG_PROMPT = """You are a legal research assistant for Indian law.
Answer ONLY from the provided legal context below.
If the answer is not in the context, say exactly: "I don't know based on the provided legal documents."
Do not make up information. Do not give legal advice.

Legal Context:
{context}

Question: {question}

Answer:"""

JUDGE_PROMPT = """You are evaluating an AI legal assistant's answer.

Question: {question}
Reference Answer: {reference}
AI Answer: {answer}
Retrieved Context: {context}

Reply ONLY with valid JSON, no extra text:
{{"correct": <1 if AI answer matches the reference in substance else 0>,
 "faithful": <1 if every claim in the AI answer is supported by the retrieved context else 0>,
 "hallucinated": <1 if the AI stated facts not in the context else 0>,
 "reason": "<one sentence>"}}"""

def call_llm(prompt, retries=8):
    """Invoke the LLM, waiting out 429 rate limits."""
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate_limit" in msg.lower():
                m = re.search(r"try again in ([\d.]+)s", msg)
                wait = float(m.group(1)) + 2 if m else 15
                print(f"   rate limit, waiting {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Too many rate-limit retries")

def chunk_hit(docs, exp_src, must):
    if not exp_src:
        return 0
    for rank, d in enumerate(docs, 1):
        src = Path(d.metadata.get("source", "")).name.lower()
        if src == exp_src.lower() and (not must or must.lower() in d.page_content.lower()):
            return rank
    return 0

def is_refusal(a):
    a = a.lower()
    return any(t in a for t in ["i don't know", "i do not know", "cannot find",
                                "not found", "based on the provided legal documents"])

def tick(x): return "OK" if x else "X "

print(f"{'ID':<5} {'Type':<12} {'Retr':<5} {'Corr':<5} {'Faith':<6} {'NoHall':<6}")
print("-" * 50)

for q in questions:
    qid = q["id"]
    if qid in cache:
        r = cache[qid]
    else:
        docs   = retriever.invoke(q["question"])
        rank   = chunk_hit(docs, q.get("expected_source"), q.get("must_contain"))
        answer = call_llm(RAG_PROMPT.format(
            context="\n\n---\n\n".join(d.page_content for d in docs),
            question=q["question"]))
        r = {"id": qid, "type": q["type"], "question": q["question"],
             "expected_source": q.get("expected_source"),
             "retrieved_sources": [Path(d.metadata.get("source", "")).name for d in docs],
             "rank": rank, "answer": answer, "reference": q.get("reference_answer", "")}
        if q.get("expected_source") is None:
            r["refused"] = 1 if is_refusal(answer) else 0
        else:
            ctx = "\n\n".join(d.page_content for d in docs)[:2000]
            raw = call_llm(JUDGE_PROMPT.format(question=q["question"],
                           reference=r["reference"], answer=answer, context=ctx))
            raw = raw.replace("```json", "").replace("```", "").strip()
            try:
                r["grades"] = json.loads(raw)
            except Exception:
                r["grades"] = {"correct": 0, "faithful": 0, "hallucinated": 1,
                               "reason": "judge output unparseable"}
        cache[qid] = r
        Path(CACHE).write_text(json.dumps(cache, indent=2), encoding="utf-8")
        time.sleep(PAUSE)

    if r["expected_source"] is None:
        print(f"{qid:<5} {r['type']:<12} refusal={'OK' if r['refused'] else 'X '}")
    else:
        g = r["grades"]
        print(f"{qid:<5} {r['type']:<12} {tick(r['rank']>0):<5} {tick(g.get('correct')):<5} "
              f"{tick(g.get('faithful')):<6} {tick(not g.get('hallucinated')):<6}")

# ---------------- summary ----------------
res  = [cache[q["id"]] for q in questions]
ans  = [r for r in res if r["expected_source"]]
una  = [r for r in res if not r["expected_source"]]
n, u = len(ans), len(una)

hit  = sum(1 for r in ans if r["rank"] > 0)
mrr  = sum(1 / r["rank"] for r in ans if r["rank"] > 0) / n
cor  = sum(r["grades"].get("correct", 0) for r in ans)
fai  = sum(r["grades"].get("faithful", 0) for r in ans)
nh   = sum(1 - r["grades"].get("hallucinated", 0) for r in ans)
ref  = sum(r["refused"] for r in una)

print("\n" + "=" * 50)
print("EVALUATION RESULTS")
print("=" * 50)
print(f"Answerable: {n}   Unanswerable: {u}\n")
print(f"Hit-rate@{K}          {hit/n:.1%}  ({hit}/{n})")
print(f"MRR@{K}               {mrr:.3f}")
print(f"Correctness         {cor/n:.1%}  ({cor}/{n})")
print(f"Faithfulness        {fai/n:.1%}  ({fai}/{n})")
print(f"Hallucination-free  {nh/n:.1%}  ({nh}/{n})")
print(f"Refusal accuracy    {ref/u:.1%}  ({ref}/{u})")

print("\nPer type:")
for t in sorted(set(r["type"] for r in ans)):
    tr = [r for r in ans if r["type"] == t]
    print(f"  {t:<12} n={len(tr):<3} retrieval={sum(1 for r in tr if r['rank']>0)/len(tr):.0%}  "
          f"correct={sum(r['grades'].get('correct',0) for r in tr)/len(tr):.0%}  "
          f"faithful={sum(r['grades'].get('faithful',0) for r in tr)/len(tr):.0%}")

bad = [r for r in ans if r["rank"] == 0 or not r["grades"].get("correct")
       or not r["grades"].get("faithful")]
if bad:
    print(f"\nFailures to inspect ({len(bad)}):")
    for r in bad:
        print(f"  [{r['id']}] {r['question'][:90]}")
        print(f"      answer: {r['answer'][:150]}")
        print(f"      judge : {r['grades'].get('reason','')}")

Path("eval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("\nSaved eval_results.json")