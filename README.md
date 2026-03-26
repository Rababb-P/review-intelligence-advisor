# 🔍 Review Intelligence Advisor

A RAG-powered tool that lets Shopify merchants query their product reviews in natural language and receive actionable, evidence-backed insights.

**Problem**: Merchants sit on hundreds of reviews but have no way to ask questions across them. Analysis is manual, slow, and incomplete.

**Solution**: Fine-tuned retrieval embeddings + LLM generation = a merchant types *"What sizing issues are customers reporting?"* and gets a grounded answer citing specific reviews, with concrete recommendations.

## Architecture

```
Merchant query → Fine-tuned bi-encoder → ChromaDB vector retrieval
                                              ↓
                     Retrieved reviews → RAG prompt → Claude → Structured insight
```

## Key ML contribution

Off-the-shelf embedding models miss domain-specific nuances in e-commerce reviews. A merchant asking about "sizing issues" should match reviews mentioning "runs small" or "had to size up" — connections that generic models often miss.

I fine-tuned a sentence-transformer (`all-MiniLM-L6-v2`) using contrastive learning (`MultipleNegativesRankingLoss`) on ~200 (query, relevant review, irrelevant review) triplets. See the [fine-tuning notebook](notebooks/finetuning_and_eval.ipynb) for the full process, evaluation, and ablation experiments.

## Quick start

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/review-intelligence-advisor.git
cd review-intelligence-advisor
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your API keys

# Generate demo data + preprocess
python src/ingest.py --mode synthetic --n-reviews 500

# Embed and index reviews
python src/embed.py --reset

# Run the UI
streamlit run app.py
```

## Project structure

```
├── notebooks/
│   └── finetuning_and_eval.ipynb   ← ML showcase (start here)
├── src/
│   ├── ingest.py                   ← Shopify API + synthetic data + preprocessing
│   ├── embed.py                    ← Embedding + ChromaDB indexing + retrieval
│   ├── rag.py                      ← End-to-end RAG pipeline
│   └── prompts.py                  ← LLM prompt templates
├── app.py                          ← Streamlit demo UI
├── data/                           ← Generated data (gitignored)
├── models/                         ← Fine-tuned model weights (gitignored)
└── results/                        ← Evaluation outputs
```

## Example queries

| Query | What it does |
|-------|-------------|
| "What are the top complaints about my outerwear?" | Retrieves negative outerwear reviews, synthesizes themes |
| "What do customers love about the Trail Runner Sneakers?" | Filters to one product, surfaces positive patterns |
| "Are there recurring sizing issues?" | Finds sizing-related reviews across all products |
| "What features are customers requesting?" | Identifies feature requests and suggestions |

## Evaluation

| Metric | Base model | Fine-tuned | Improvement |
|--------|-----------|------------|-------------|
| Triplet accuracy | TBD | TBD | TBD |
| MRR | TBD | TBD | TBD |
| Avg faithfulness | TBD | TBD | TBD |

## Future work

- **Scale to real stores**: Connect to Judge.me/Yotpo APIs for production review data
- **Cross-encoder re-ranking**: Add a second-stage ranker for precision on top of recall
- **Hybrid search**: Combine BM25 lexical matching with dense retrieval
- **Multi-language support**: Extend to non-English reviews
- **Shopify app packaging**: Wrap as an embedded app with OAuth and Polaris UI
- **Automated insight alerts**: Periodic review analysis surfaced as merchant notifications

## Tech stack

- **Retrieval**: sentence-transformers, ChromaDB
- **Generation**: Claude (Anthropic API)
- **Data**: Shopify Admin API, synthetic data generation
- **UI**: Streamlit
- **Evaluation**: scikit-learn, matplotlib, LLM-as-judge

---

Built as a portfolio project for Shopify's Applied Machine Learning Internship.
