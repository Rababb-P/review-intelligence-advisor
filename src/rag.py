"""
End-to-end RAG pipeline: query → retrieve → generate.

Usage:
    python src/rag.py "What are customers complaining about with my jackets?"
    python src/rag.py "What do people love about the Trail Runner Sneakers?" --product "Trail Runner Sneakers"
"""

import os
import argparse

import anthropic
from dotenv import load_dotenv

from embed import query_reviews, get_indexed_products
from prompts import SYSTEM_PROMPT, build_rag_prompt

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
TOP_K = int(os.getenv("TOP_K", "5"))


def generate_insight(
    query: str,
    model_path: str | None = None,
    top_k: int = TOP_K,
    product_filter: str | None = None,
    rating_min: int | None = None,
    rating_max: int | None = None,
    sentiment_filter: str | None = None,
) -> dict:
    """
    Full RAG pipeline: retrieve relevant reviews, then generate an insight.

    Args:
        query: Merchant's natural language question
        model_path: Embedding model path (base or fine-tuned)
        top_k: Number of reviews to retrieve
        product_filter: Optional product name filter
        rating_min: Optional minimum rating filter
        rating_max: Optional maximum rating filter
        sentiment_filter: Optional sentiment filter

    Returns:
        Dict with keys:
        - query: original query
        - answer: generated insight text
        - retrieved_reviews: list of retrieved review dicts
        - model_used: which LLM generated the answer
    """
    # Step 1: Retrieve relevant reviews
    retrieved = query_reviews(
        query=query,
        model_path=model_path,
        top_k=top_k,
        product_filter=product_filter,
        rating_min=rating_min,
        rating_max=rating_max,
        sentiment_filter=sentiment_filter,
    )

    if not retrieved:
        return {
            "query": query,
            "answer": "No relevant reviews found matching your query and filters. "
                      "Try broadening your search or removing filters.",
            "retrieved_reviews": [],
            "model_used": LLM_MODEL,
        }

    # Step 2: Build the RAG prompt
    user_prompt = build_rag_prompt(query, retrieved)

    # Step 3: Generate insight with Claude
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    answer = response.content[0].text

    return {
        "query": query,
        "answer": answer,
        "retrieved_reviews": retrieved,
        "model_used": LLM_MODEL,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG pipeline")
    parser.add_argument("query", type=str, help="Merchant question")
    parser.add_argument("--model", default=None, help="Embedding model path")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--product", type=str, default=None)
    parser.add_argument("--rating-min", type=int, default=None)
    parser.add_argument("--rating-max", type=int, default=None)
    parser.add_argument("--sentiment", type=str, default=None)
    args = parser.parse_args()

    print(f"Query: {args.query}")
    print(f"Filters: product={args.product}, rating_min={args.rating_min}, "
          f"rating_max={args.rating_max}, sentiment={args.sentiment}")
    print("-" * 60)

    result = generate_insight(
        query=args.query,
        model_path=args.model,
        top_k=args.top_k,
        product_filter=args.product,
        rating_min=args.rating_min,
        rating_max=args.rating_max,
        sentiment_filter=args.sentiment,
    )

    print(f"\n📊 RETRIEVED {len(result['retrieved_reviews'])} REVIEWS:")
    for i, r in enumerate(result["retrieved_reviews"], 1):
        print(f"  [{i}] {r['product_title']} ({r['rating']}★) — {r['body'][:80]}...")

    print(f"\n💡 GENERATED INSIGHT:\n")
    print(result["answer"])
