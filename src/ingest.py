# ─── src/ingest.py ───────────────────────────────────────────
# Converts a PDF → text chunks → FAISS vector index on disk.

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL, INDEX_DIR


def get_embeddings():
    """Load sentence-transformer embeddings (cached after first run)."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def ingest_pdf(pdf_path: str) -> int:
    """
    Ingest a single PDF into the FAISS index.
    Returns the number of chunks indexed.
    """
    print(f"📄 Loading: {pdf_path}")
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()

    # Tag each chunk with source filename + page number
    for doc in documents:
        doc.metadata["source"] = os.path.basename(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"✂️  Split into {len(chunks)} chunks")

    embeddings = get_embeddings()

    # Merge into existing index if it exists, else create fresh
    if os.path.exists(INDEX_DIR):
        print("🔄 Updating existing index...")
        vectorstore = FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(chunks)
    else:
        print("🆕 Creating new index...")
        os.makedirs(INDEX_DIR, exist_ok=True)
        vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(INDEX_DIR)
    print(f"✅ Indexed {len(chunks)} chunks → saved to {INDEX_DIR}")
    return len(chunks)


def load_index():
    """Load and return the persisted FAISS index."""
    if not os.path.exists(INDEX_DIR):
        raise FileNotFoundError(
            f"No index found at '{INDEX_DIR}'. "
            "Please upload and ingest a PDF first."
        )
    embeddings = get_embeddings()
    return FAISS.load_local(
        INDEX_DIR, embeddings, allow_dangerous_deserialization=True
    )


if __name__ == "__main__":
    # Quick CLI test: python src/ingest.py path/to/file.pdf
    if len(sys.argv) < 2:
        print("Usage: python src/ingest.py <path_to_pdf>")
        sys.exit(1)
    ingest_pdf(sys.argv[1])
