"""Build the FAISS index with section-aware chunks. Run after changing data/."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
DB_DIR = "faiss_index"


def split_markdown(text: str, source: str) -> list[Document]:
    by_header = MarkdownHeaderTextSplitter(
        [("#", "title"), ("##", "h2"), ("###", "h3")], strip_headers=True)
    by_size = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = []
    for part in by_size.split_documents(by_header.split_text(text)):
        section = " > ".join(part.metadata[k] for k in ("title", "h2", "h3") if k in part.metadata)
        # The heading path goes into the text so that search can match on it.
        chunks.append(Document(page_content=f"{section}\n{part.page_content}".strip(),
                               metadata={"source": source, "section": section}))
    return chunks


def main():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    chunks = [c for path in sorted(DATA_DIR.rglob("*.md"))
              for c in split_markdown(path.read_text(encoding="utf-8"), path.name)]
    if not chunks:
        raise ValueError("No markdown files found in data/")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    FAISS.from_documents(chunks, embeddings).save_local(DB_DIR)
    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    main()