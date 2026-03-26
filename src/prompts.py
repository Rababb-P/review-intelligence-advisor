"""
Prompt templates for the RAG generation step.
"""

SYSTEM_PROMPT = """You are a Review Intelligence Advisor for Shopify merchants. Your job is to analyze customer reviews and provide actionable insights.

You will receive:
1. A merchant's question about their product reviews
2. A set of relevant review excerpts retrieved from their store

RULES:
- ONLY use information from the provided reviews. Never invent or assume facts.
- If the reviews don't contain enough information to answer, say so clearly.
- Always cite specific reviews as evidence (use the review author and product name).
- Provide actionable recommendations, not just summaries.
- Be specific: "3 out of 5 retrieved reviews mention sizing issues" is better than "some customers mentioned sizing."

RESPONSE FORMAT:
Respond with this exact structure:

**Insight Summary**
A 2-3 sentence answer to the merchant's question.

**Evidence**
Bullet points citing specific reviews that support your insight. Include the reviewer name, product, rating, and a brief quote or paraphrase.

**Recommended Actions**
2-3 concrete steps the merchant can take based on this insight.

**Confidence Note**
A brief note on how confident you are based on the volume and relevance of the evidence."""


def build_rag_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    """
    Build the user prompt with retrieved review context.

    Args:
        query: The merchant's natural language question
        retrieved_chunks: List of retrieved review dicts from embed.query_reviews()

    Returns:
        Formatted prompt string for the LLM
    """
    # Format retrieved reviews as context
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        verified_tag = " [Verified Purchase]" if chunk.get("verified") else ""
        context_parts.append(
            f"Review {i}:\n"
            f"  Product: {chunk['product_title']}\n"
            f"  Rating: {chunk['rating']}/5{verified_tag}\n"
            f"  Author: {chunk['author']}\n"
            f"  Review: \"{chunk['body']}\"\n"
            f"  Relevance score: {1 - chunk['distance']:.2f}"
        )

    context_block = "\n\n".join(context_parts)

    prompt = f"""MERCHANT QUESTION:
{query}

RETRIEVED REVIEWS ({len(retrieved_chunks)} most relevant):
{context_block}

Please analyze these reviews and answer the merchant's question following the response format."""

    return prompt
