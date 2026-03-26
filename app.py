"""
Streamlit UI for the Review Intelligence Advisor.

Usage:
    streamlit run app.py
"""

import streamlit as st
import sys
sys.path.insert(0, "src")

from rag import generate_insight
from embed import get_indexed_products


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Review Intelligence Advisor",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Review Intelligence Advisor")
st.markdown(
    "Ask questions about your product reviews and get actionable, "
    "evidence-backed insights."
)

# ---------------------------------------------------------------------------
# Sidebar: filters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Filters")

    products = get_indexed_products()
    product_filter = st.selectbox(
        "Product",
        options=["All products"] + products,
        index=0,
    )
    if product_filter == "All products":
        product_filter = None

    rating_range = st.slider("Rating range", 1, 5, (1, 5))
    rating_min = rating_range[0] if rating_range[0] > 1 else None
    rating_max = rating_range[1] if rating_range[1] < 5 else None

    sentiment_filter = st.selectbox(
        "Sentiment",
        options=["All", "positive", "neutral", "negative"],
        index=0,
    )
    if sentiment_filter == "All":
        sentiment_filter = None

    top_k = st.slider("Number of reviews to retrieve", 3, 15, 5)

    st.divider()
    st.header("Model")
    use_finetuned = st.toggle("Use fine-tuned embeddings", value=False)
    model_path = "./models/finetuned-review-encoder" if use_finetuned else None

    st.divider()
    st.caption("Built for Shopify Applied ML Internship portfolio")

# ---------------------------------------------------------------------------
# Main: query input + results
# ---------------------------------------------------------------------------

# Example queries for quick testing
examples = [
    "What are the top complaints about my outerwear?",
    "What do customers love most about the Trail Runner Sneakers?",
    "Are there any recurring sizing issues across products?",
    "What features are customers requesting?",
    "How do verified buyers rate products compared to unverified?",
]

st.markdown("**Try an example:**")
cols = st.columns(len(examples))
for i, example in enumerate(examples):
    if cols[i].button(example[:30] + "...", key=f"example_{i}"):
        st.session_state["query"] = example

query = st.text_input(
    "Ask a question about your reviews",
    value=st.session_state.get("query", ""),
    placeholder="e.g., What sizing issues are customers reporting?",
)

if query:
    with st.spinner("Retrieving relevant reviews and generating insight..."):
        result = generate_insight(
            query=query,
            model_path=model_path,
            top_k=top_k,
            product_filter=product_filter,
            rating_min=rating_min,
            rating_max=rating_max,
            sentiment_filter=sentiment_filter,
        )

    # Display generated insight
    st.markdown("---")
    st.subheader("💡 Insight")
    st.markdown(result["answer"])

    # Display retrieved reviews
    st.markdown("---")
    st.subheader(f"📄 Retrieved reviews ({len(result['retrieved_reviews'])})")

    for i, review in enumerate(result["retrieved_reviews"]):
        relevance_pct = (1 - review["distance"]) * 100
        with st.expander(
            f"{'⭐' * review['rating']} — {review['product_title']} "
            f"by {review['author']} "
            f"(relevance: {relevance_pct:.0f}%)",
            expanded=(i < 3),
        ):
            st.markdown(f"> {review['body']}")
            col1, col2, col3 = st.columns(3)
            col1.metric("Rating", f"{review['rating']}/5")
            col2.metric("Sentiment", review["sentiment"].title())
            col3.metric(
                "Verified",
                "Yes" if review["verified"] else "No",
            )
