"""
ingestion/doc_index.py

Builds and queries a LlamaIndex vector index backed by ChromaDB.

Flow:
  1. Load documents from data/docs/ (PDFs, txt, etc. - LlamaIndex auto-detects type)
  2. Chunk them into smaller pieces (so embeddings capture focused meaning)
  3. Embed each chunk locally (HuggingFace model - free, runs on your GPU/CPU)
  4. Store vectors in ChromaDB (persisted to disk, so you don't re-embed every run)

TODO (you): once you drop real PDFs into data/docs/, just re-run build_index() -
no code changes needed. LlamaIndex's SimpleDirectoryReader handles .pdf and .txt
transparently.
"""

import os
import chromadb
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "docs")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
COLLECTION_NAME = "company_docs"

# Local embedding model - free, no API key needed. Runs once per chunk at
# ingestion time, and once per query at retrieval time.
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")


def build_index():
    """Reads all files in data/docs/, chunks + embeds them, stores in ChromaDB.
    Run this once after adding/updating documents."""
    documents = SimpleDirectoryReader(DATA_DIR).load_data()
    print(f"Loaded {len(documents)} document(s) from {DATA_DIR}")

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context
    )
    print(f"Indexed into ChromaDB collection '{COLLECTION_NAME}' at {CHROMA_DIR}")
    return index


def load_index():
    """Loads an already-built index from ChromaDB (no re-embedding)."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    return VectorStoreIndex.from_vector_store(vector_store)


def query_docs(question: str, top_k: int = 3):
    """Retrieve top_k relevant chunks for a question. Returns list of
    (text, score, metadata) - this is what the 'grade' node in our LangGraph
    will later evaluate for relevance."""
    index = load_index()
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(question)
    results = [
        {"text": n.node.get_content(), "score": n.score, "source": n.node.metadata.get("file_name")}
        for n in nodes
    ]
    return results


if __name__ == "__main__":
    # Quick manual test: build the index, then run a sample query.
    build_index()
    print("\n--- Test query ---")
    results = query_docs("What are TCS's key risk factors?")
    for r in results:
        print(f"\n[score={r['score']:.3f}] source={r['source']}")
        print(r["text"][:200], "...")
