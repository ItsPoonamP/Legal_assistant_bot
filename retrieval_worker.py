"""
retrieval_worker.py  –  subprocess worker for evaluate.py
==========================================================
evaluate.py launches this as a child process to isolate the numpy/FAISS
imports. It reads JSON lines from stdin and writes JSON lines to stdout.

Protocol
--------
IN  (one JSON object per line):
  {"question": "...", "k": 4, "db_dir": "faiss_index"}

OUT (one JSON object per line):
  {"chunks": [{"source": "ipc.md", "text": "..."}, ...]}
  or on error:
  {"error": "message"}

evaluate.py never imports numpy itself, so the DLL crash is avoided.
"""

import sys
import json
from pathlib import Path


def main():
    # Imports are intentionally inside main() so the import error surfaces
    # as a JSON error response rather than crashing with a traceback.
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except Exception as e:
        # Fatal — write one error line and exit so the parent knows immediately
        print(json.dumps({"error": f"Import failed: {e}"}), flush=True)
        sys.exit(1)

    embeddings = None
    vectorstore = None
    current_db_dir = None

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as e:
            print(json.dumps({"error": f"Bad JSON: {e}"}), flush=True)
            continue

        question = req.get("question", "")
        k        = req.get("k", 4)
        db_dir   = req.get("db_dir", "faiss_index")

        # Lazy-load / reload when db_dir changes
        try:
            if vectorstore is None or db_dir != current_db_dir:
                if embeddings is None:
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2"
                    )
                vectorstore = FAISS.load_local(
                    db_dir, embeddings, allow_dangerous_deserialization=True
                )
                current_db_dir = db_dir

            retriever = vectorstore.as_retriever(search_kwargs={"k": k})
            docs = retriever.invoke(question)

            chunks = [
                {
                    "source": Path(doc.metadata.get("source", "")).name,
                    "text":   doc.page_content,
                }
                for doc in docs
            ]
            print(json.dumps({"chunks": chunks}), flush=True)

        except Exception as e:
            print(json.dumps({"error": str(e)}), flush=True)


if __name__ == "__main__":
    main()