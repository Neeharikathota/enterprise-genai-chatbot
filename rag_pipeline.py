"""
rag_pipeline.py
===============
The complete RAG (Retrieval-Augmented Generation) pipeline.

WHAT IS RAG?
RAG = "Don't hallucinate — go FIND the answer first, then generate."
Instead of asking an LLM to answer from memory, we:
  1. Store all enterprise documents as vector embeddings in FAISS.
  2. When a user asks a question, we convert it to a vector too.
  3. We find the most similar document chunks (retrieval).
  4. We feed those chunks as context to the LLM prompt (augmented generation).

This file handles steps 1–3. The LLM call happens in agents.py.
"""

import os
import json
import time
import pickle
import logging
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Optional

# ─────────────────────────────────────────────
# LOGGING SETUP
# WHY: Every enterprise system needs audit-grade logs.
# We log to both console and a rotating file.
# ─────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/rag_pipeline.log", mode="a")
    ]
)
logger = logging.getLogger("RAGPipeline")


# ─────────────────────────────────────────────
# CONFIGURATION
# WHY: Centralise all tunable parameters so
# they can be versioned and changed without
# touching core logic (LLMOps best practice).
# ─────────────────────────────────────────────
RAG_CONFIG = {
    "embedding_model": "all-MiniLM-L6-v2",   # Fast, 384-dim, good for enterprise text
    "chunk_size": 300,                          # Characters per chunk
    "chunk_overlap": 50,                        # Overlap to avoid losing context at boundaries
    "top_k": 5,                                 # Number of chunks to retrieve
    "index_path": "models/faiss_index.bin",     # Where FAISS index is saved
    "metadata_path": "models/chunk_metadata.pkl",
    "min_confidence_threshold": 0.25,           # Below this → "low confidence" response
    "active_statuses": ["Active"],              # Only index Active documents
}


class DocumentChunker:
    """
    STEP 1: CHUNKING
    ================
    WHY CHUNK?
    - LLMs have a context window limit. You can't feed 2000 documents at once.
    - Smaller, focused chunks improve retrieval precision.
    - Overlap ensures that sentences split across chunk boundaries aren't lost.

    HOW IT WORKS:
    - We slide a window of `chunk_size` characters across the text.
    - Each step moves forward by (chunk_size - overlap) characters.
    - Each chunk carries metadata (record_id, domain, title, etc.)
      so we know WHERE the answer came from.

    WHAT CAN GO WRONG:
    - Chunk too small → loses context, poor embeddings.
    - Chunk too large → dilutes the embedding signal.
    - No overlap → sentences at boundaries are split and lost.
    """

    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Split a single document's text into overlapping chunks.
        Returns a list of chunk dicts, each with text + metadata.
        """
        chunks = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if len(chunk_text) > 20:  # Skip tiny fragments
                chunk = {
                    "text": chunk_text,
                    "chunk_index": len(chunks),
                    **metadata  # Attach all document metadata to this chunk
                }
                chunks.append(chunk)

            start += step

        return chunks

    def chunk_dataframe(self, df: pd.DataFrame) -> List[Dict]:
        """
        Process the full DataFrame, chunking every row's content column.
        Also applies pre-filtering: skip non-Active documents.
        """
        all_chunks = []
        skipped = 0

        for _, row in df.iterrows():
            # METADATA FILTERING: only index Active documents
            if row.get("status") not in RAG_CONFIG["active_statuses"]:
                skipped += 1
                continue

            metadata = {
                "record_id": row["record_id"],
                "domain": row["domain"],
                "title": row["title"],
                "owner": row["owner"],
                "status": row["status"],
                "risk_level": row["risk_level"],
                "region": row["region"],
                "created_date": row["created_date"],
                "tags": row["tags"],
            }

            chunks = self.chunk_text(str(row["content"]), metadata)
            all_chunks.extend(chunks)

        logger.info(f"Chunking complete: {len(all_chunks)} chunks from {len(df)-skipped} active docs "
                    f"({skipped} skipped — non-Active status)")
        return all_chunks


class EmbeddingEngine:
    """
    STEP 2: EMBEDDINGS
    ==================
    WHY EMBEDDINGS?
    - Computers can't compare text directly. We convert text → numbers (vectors).
    - Similar texts produce vectors that are "close" in vector space.
    - We use cosine similarity to measure this closeness.

    MODEL: all-MiniLM-L6-v2
    - 384-dimensional output (small = fast)
    - Trained on 1B+ sentence pairs
    - Strong on short enterprise text snippets
    - Runs fully LOCAL — no API calls needed

    HOW IT WORKS:
    - Input: a string like "What is AML compliance?"
    - Output: a 384-float vector like [0.12, -0.43, 0.88, ...]
    - The model is a transformer (BERT-based) fine-tuned for semantic similarity.

    WHAT CAN GO WRONG:
    - Domain mismatch: MiniLM wasn't trained on healthcare-specific jargon.
      Fix: fine-tune on domain data (advanced step).
    - Embedding drift: if you change the model, re-index everything.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.dimension}")

    def embed(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Convert a list of strings into a 2D numpy array of embeddings.
        Shape: (len(texts), embedding_dimension)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True  # L2-normalize for cosine similarity via dot product
        )
        return embeddings.astype(np.float32)  # FAISS needs float32


class FAISSVectorStore:
    """
    STEP 3: VECTOR STORE (FAISS)
    ============================
    WHY FAISS?
    - We need to search millions of vectors in milliseconds.
    - FAISS (Facebook AI Similarity Search) uses approximate nearest-neighbour
      algorithms (IVF, HNSW) that are orders of magnitude faster than brute-force.
    - It runs 100% locally — no Pinecone/Weaviate subscription needed.

    HOW IT WORKS:
    - We build an index of all chunk embeddings.
    - At query time, FAISS returns the top-K most similar chunk indices.
    - We then look up those indices in our metadata store to get the actual text.

    INDEX TYPE USED: IndexFlatIP (Inner Product = cosine similarity for normalized vectors)
    - "Flat" = exact search (no approximation). Good for <500K vectors.
    - For scale: switch to IndexIVFFlat or HNSW.

    WHAT CAN GO WRONG:
    - Stale index: documents updated but index not rebuilt → outdated answers.
    - Fix: implement incremental indexing or scheduled rebuild jobs.
    """

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product for cosine sim
        self.metadata_store: List[Dict] = []        # Parallel list of chunk metadata

    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """Add a batch of embeddings + their metadata to the store."""
        assert embeddings.shape[0] == len(metadata), "Embeddings/metadata count mismatch"
        self.index.add(embeddings)
        self.metadata_store.extend(metadata)
        logger.info(f"FAISS index now contains {self.index.ntotal} vectors")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for the top-K most similar chunks.

        Returns:
            List of (chunk_metadata_dict, similarity_score) tuples.
            Scores are cosine similarities in range [-1, 1] (higher = more similar).
        """
        # query_embedding must be shape (1, dimension)
        query_vec = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for empty slots
                chunk = self.metadata_store[idx].copy()
                chunk["similarity_score"] = float(score)
                results.append(chunk)

        return results

    def save(self, index_path: str, metadata_path: str):
        """Persist index and metadata to disk."""
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(self.index, index_path)
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata_store, f)
        logger.info(f"Saved FAISS index → {index_path}")
        logger.info(f"Saved metadata   → {metadata_path}")

    def load(self, index_path: str, metadata_path: str):
        """Load previously saved index and metadata from disk."""
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            self.metadata_store = pickle.load(f)
        logger.info(f"Loaded FAISS index ({self.index.ntotal} vectors) from {index_path}")


class RAGPipeline:
    """
    ORCHESTRATOR: Brings all steps together.

    FULL FLOW:
    [CSV] → Chunker → EmbeddingEngine → FAISSVectorStore
                                              ↓
    [User Query] → Embed Query → FAISS Search → Top-K Chunks
                                              ↓
                            Prompt Construction → LLM → Answer

    This class handles everything up to prompt construction.
    The LLM call is handled by the agents layer (agents.py).
    """

    def __init__(self):
        self.chunker = DocumentChunker(
            chunk_size=RAG_CONFIG["chunk_size"],
            chunk_overlap=RAG_CONFIG["chunk_overlap"]
        )
        self.embedder = EmbeddingEngine(RAG_CONFIG["embedding_model"])
        self.vector_store = FAISSVectorStore(self.embedder.dimension)
        self.is_indexed = False

    def build_index(self, csv_path: str = "data/enterprise_knowledge_base.csv", force_rebuild: bool = False):
        """
        INGEST → CHUNK → EMBED → INDEX

        If a saved index exists and force_rebuild=False, we reload it.
        This avoids re-embedding 2000 docs on every app restart (saves ~30s).

        WHY THIS MATTERS IN PRODUCTION:
        - Indexing is expensive (CPU/GPU time).
        - In production, you'd trigger a rebuild only when documents change.
        - This pattern is the basis of "incremental indexing" in enterprise RAG.
        """
        index_path = RAG_CONFIG["index_path"]
        metadata_path = RAG_CONFIG["metadata_path"]

        # ── Try loading existing index ──────────────────────────
        if not force_rebuild and os.path.exists(index_path) and os.path.exists(metadata_path):
            logger.info("Found existing FAISS index. Loading from disk (skip rebuild).")
            self.vector_store.load(index_path, metadata_path)
            self.is_indexed = True
            return

        # ── Full rebuild ────────────────────────────────────────
        logger.info(f"Building RAG index from: {csv_path}")
        start_time = time.time()

        # 1. Load CSV
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded dataset: {len(df)} rows")

        # 2. Chunk documents
        chunks = self.chunker.chunk_dataframe(df)
        logger.info(f"Total chunks created: {len(chunks)}")

        # 3. Embed all chunks
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed(texts)
        logger.info(f"Embeddings shape: {embeddings.shape}")

        # 4. Add to FAISS
        self.vector_store.add_embeddings(embeddings, chunks)

        # 5. Save to disk
        self.vector_store.save(index_path, metadata_path)

        elapsed = time.time() - start_time
        logger.info(f"Index built in {elapsed:.1f}s")
        self.is_indexed = True

    def retrieve(self, query: str, top_k: int = None, domain_filter: str = None) -> Dict:
        """
        RETRIEVAL: Convert query → embedding → FAISS search → Top-K chunks.

        METADATA FILTERING:
        - domain_filter: restrict results to a specific domain (BFSI / Healthcare / Government)
        - In production you'd filter on risk_level, region, status, etc. too.

        RE-RANKING (simple):
        - We apply a keyword boost: if the query term appears verbatim in the chunk text,
          we add +0.05 to its score. This is a lightweight re-ranker.
        - Full re-ranking would use a Cross-Encoder model (e.g., ms-marco-MiniLM).

        RETURNS:
        {
          "query": str,
          "retrieved_chunks": List[Dict],  ← the actual context
          "avg_confidence": float,
          "retrieval_time_ms": float
        }
        """
        if not self.is_indexed:
            raise RuntimeError("Index not built. Call build_index() first.")

        k = top_k or RAG_CONFIG["top_k"]
        start = time.time()

        # 1. Embed the query
        query_embedding = self.embedder.embed([query])[0]

        # 2. Fetch more than needed so we can filter/rerank
        fetch_k = k * 3 if domain_filter else k
        raw_results = self.vector_store.search(query_embedding, top_k=fetch_k)

        # 3. METADATA FILTER
        if domain_filter and domain_filter.upper() != "ALL":
            raw_results = [r for r in raw_results if r.get("domain", "").upper() == domain_filter.upper()]

        # 4. LIGHTWEIGHT RE-RANKING: keyword boost
        query_lower = query.lower()
        query_keywords = set(query_lower.split())
        for chunk in raw_results:
            text_lower = chunk["text"].lower()
            keyword_hits = sum(1 for kw in query_keywords if kw in text_lower and len(kw) > 3)
            chunk["similarity_score"] += keyword_hits * 0.02  # small boost per keyword hit
            chunk["keyword_hits"] = keyword_hits

        # 5. Sort by boosted score and take top_k
        raw_results.sort(key=lambda x: x["similarity_score"], reverse=True)
        top_results = raw_results[:k]

        elapsed_ms = (time.time() - start) * 1000
        avg_confidence = np.mean([r["similarity_score"] for r in top_results]) if top_results else 0.0

        logger.info(f"Retrieval: query='{query[:60]}...' | top_k={k} | "
                    f"avg_score={avg_confidence:.3f} | {elapsed_ms:.1f}ms")

        return {
            "query": query,
            "retrieved_chunks": top_results,
            "avg_confidence": float(avg_confidence),
            "retrieval_time_ms": round(elapsed_ms, 2),
            "domain_filter": domain_filter or "ALL",
            "num_results": len(top_results)
        }

    def build_prompt(self, query: str, retrieved_chunks: List[Dict], system_role: str = "assistant") -> str:
        """
        PROMPT CONSTRUCTION
        ===================
        WHY THIS MATTERS:
        - The LLM's output quality is directly determined by how we frame the context.
        - We use a structured prompt with:
          1. A SYSTEM instruction that constrains the model to only use provided context.
          2. NUMBERED CONTEXT BLOCKS with source metadata.
          3. A clear QUESTION.
          4. An instruction to cite sources and flag low confidence.

        HALLUCINATION PREVENTION:
        - "Only use the context provided below. If the answer is not in the context, say so."
        - This is the most critical anti-hallucination instruction in RAG.

        WHAT CAN GO WRONG:
        - Context window overflow: too many chunks → truncate or summarise.
        - Irrelevant context: low similarity scores → the LLM will fabricate.
          Fix: set a minimum confidence threshold and return "I don't know" below it.
        """
        context_blocks = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            score = chunk.get("similarity_score", 0)
            block = (
                f"[SOURCE {i}] Domain: {chunk.get('domain','N/A')} | "
                f"Title: {chunk.get('title','N/A')} | "
                f"Risk: {chunk.get('risk_level','N/A')} | "
                f"Score: {score:.3f}\n"
                f"{chunk['text']}"
            )
            context_blocks.append(block)

        context_str = "\n\n---\n\n".join(context_blocks)

        prompt = f"""You are an Enterprise AI Assistant specialising in BFSI, Healthcare, and Government policies and SOPs.

INSTRUCTIONS:
- Answer ONLY using the context provided below.
- If the answer is not present in the context, respond: "I don't have sufficient information in the knowledge base to answer this question."
- Cite the source number (e.g. [SOURCE 1]) when you use information from it.
- Be concise, professional, and factually accurate.
- Do NOT speculate or hallucinate.

CONTEXT:
{context_str}

QUESTION: {query}

ANSWER:"""

        return prompt

    def get_stats(self) -> Dict:
        """Return pipeline statistics for the observability dashboard."""
        return {
            "total_vectors": self.vector_store.index.ntotal if self.is_indexed else 0,
            "embedding_model": RAG_CONFIG["embedding_model"],
            "embedding_dimension": self.embedder.dimension,
            "chunk_size": RAG_CONFIG["chunk_size"],
            "chunk_overlap": RAG_CONFIG["chunk_overlap"],
            "top_k": RAG_CONFIG["top_k"],
            "is_indexed": self.is_indexed
        }


# ─────────────────────────────────────────────
# ENTRY POINT — standalone test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Run data generator first if CSV doesn't exist
    if not os.path.exists("data/enterprise_knowledge_base.csv"):
        from data_generator import generate_dataset
        generate_dataset()

    pipeline = RAGPipeline()
    pipeline.build_index()

    # Test retrieval
    result = pipeline.retrieve("What are the AML transaction monitoring thresholds?", domain_filter="BFSI")
    print(f"\nQuery: {result['query']}")
    print(f"Confidence: {result['avg_confidence']:.3f}")
    print(f"Results: {result['num_results']}")
    for chunk in result["retrieved_chunks"]:
        print(f"  [{chunk['domain']}] {chunk['title']} | score={chunk['similarity_score']:.3f}")
        print(f"  {chunk['text'][:120]}...")
