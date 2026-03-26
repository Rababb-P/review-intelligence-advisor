"""
Embedding and vector store indexing for review chunks.

Usage:
    python src/embed.py                          # Index with base model
    python src/embed.py --model ./models/finetuned-review-encoder  # Use fine-tuned
    python src/embed.py --reset                  # Clear and re-index
"""

import json
import os
import argparse
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = "review_chunks"
BATCH_SIZE = 64


def get_chroma_client() -> chromadb.ClientAPI:
    """Initialize persistent ChromaDB client."""
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def load_model(model_path: str) -> SentenceTransformer:
    """Load a sentence-transformer model (base or fine-tuned)."""
    print(f"Loading embedding model: {model_path}")
    model = SentenceTransformer(model_path)
    print(f"  Embedding dimension: {model.get_sentence_embedding_dimension()}")
    return model


def index_reviews(
    input_path: str = "data/reviews_processed.json",
    model_path: str | None = None,
    reset: bool = False,
) -> None:
    """
    Embed review chunks and store in ChromaDB with metadata.

    Metadata filters available after indexing:
    - product_title: filter by specific product
    - product_type: filter by category (Outerwear, Footwear, etc.)
    - rating: filter by star rating (1-5)
    - sentiment: filter by positive/neutral/negative
    - verified: filter by verified purchase
    """
    model_path = model_path or DEFAULT_MODEL
    model = load_model(model_path)
    client = get_chroma_client()

    # Reset collection if requested
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Deleted existing collection")
        except ValueError:
            pass

    # Create or get collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # Use cosine similarity
    )

    # Load processed reviews
    with open(input_path) as f:
        chunks = json.load(f)

    print(f"Indexing {len(chunks)} review chunks...")

    # Process in batches for efficiency
    for i in tqdm(range(0, len(chunks), BATCH_SIZE)):
        batch = chunks[i : i + BATCH_SIZE]

        texts = [chunk["text"] for chunk in batch]
        ids = [chunk["chunk_id"] for chunk in batch]

        # Embed the batch
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        # Prepare metadata (ChromaDB only supports str, int, float, bool)
        metadatas = []
        for chunk in batch:
            metadatas.append({
                "product_id": chunk["product_id"],
                "product_title": chunk["product_title"],
                "product_type": chunk["product_type"],
                "rating": chunk["rating"],
                "sentiment": chunk["sentiment"],
                "author": chunk["author"],
                "verified": chunk["verified"],
                "body": chunk["body"],  # Store raw body for display
                "created_at": chunk.get("created_at", ""),
            })

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    print(f"Indexed {collection.count()} chunks in ChromaDB")
    print(f"Persisted to {CHROMA_PERSIST_DIR}")


def query_reviews(
    query: str,
    model_path: str | None = None,
    top_k: int = 5,
    product_filter: str | None = None,
    rating_min: int | None = None,
    rating_max: int | None = None,
    sentiment_filter: str | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant review chunks for a query.

    Args:
        query: Natural language merchant query
        model_path: Path to embedding model (base or fine-tuned)
        top_k: Number of results to return
        product_filter: Filter by product title (exact match)
        rating_min: Minimum star rating
        rating_max: Maximum star rating
        sentiment_filter: Filter by sentiment (positive/neutral/negative)

    Returns:
        List of dicts with keys: chunk_id, body, product_title, rating,
        sentiment, author, distance (lower = more relevant)
    """
    model_path = model_path or DEFAULT_MODEL
    model = load_model(model_path)
    client = get_chroma_client()
    collection = client.get_collection(COLLECTION_NAME)

    # Encode the query
    query_embedding = model.encode([query]).tolist()

    # Build metadata filter
    where_clauses = []
    if product_filter:
        where_clauses.append({"product_title": {"$eq": product_filter}})
    if rating_min is not None:
        where_clauses.append({"rating": {"$gte": rating_min}})
    if rating_max is not None:
        where_clauses.append({"rating": {"$lte": rating_max}})
    if sentiment_filter:
        where_clauses.append({"sentiment": {"$eq": sentiment_filter}})

    where = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    # Query ChromaDB
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where,
        include=["metadatas", "distances", "documents"],
    )

    # Format results
    formatted = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        formatted.append({
            "chunk_id": results["ids"][0][i],
            "body": meta["body"],
            "product_title": meta["product_title"],
            "product_type": meta["product_type"],
            "rating": meta["rating"],
            "sentiment": meta["sentiment"],
            "author": meta["author"],
            "verified": meta["verified"],
            "distance": results["distances"][0][i],
        })

    return formatted


def get_indexed_products() -> list[str]:
    """Return a list of all product titles in the index."""
    client = get_chroma_client()
    try:
        collection = client.get_collection(COLLECTION_NAME)
        # Get all unique product titles from metadata
        all_meta = collection.get(include=["metadatas"])
        products = sorted(set(m["product_title"] for m in all_meta["metadatas"]))
        return products
    except Exception:
        return []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed and index reviews")
    parser.add_argument("--input", default="data/reviews_processed.json")
    parser.add_argument("--model", default=None, help="Model path (default: env var)")
    parser.add_argument("--reset", action="store_true", help="Clear existing index")
    parser.add_argument("--test-query", type=str, help="Run a test query after indexing")
    args = parser.parse_args()

    index_reviews(args.input, args.model, args.reset)

    if args.test_query:
        print(f"\nTest query: '{args.test_query}'")
        results = query_reviews(args.test_query, model_path=args.model)
        for i, r in enumerate(results):
            print(f"\n  [{i+1}] ({r['rating']}★, dist={r['distance']:.3f}) "
                  f"{r['product_title']}")
            print(f"      {r['body'][:120]}...")
