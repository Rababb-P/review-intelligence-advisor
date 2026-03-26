"""
Data ingestion from Shopify Admin API + preprocessing pipeline.

Usage:
    python src/ingest.py --mode api       # Pull from Shopify store
    python src/ingest.py --mode synthetic  # Generate synthetic reviews for demo
"""

import json
import os
import argparse
from datetime import datetime, timedelta
import random
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ---------------------------------------------------------------------------
# Shopify API ingestion
# ---------------------------------------------------------------------------

SHOPIFY_STORE_URL = os.getenv("SHOPIFY_STORE_URL")
SHOPIFY_ACCESS_TOKEN = os.getenv("SHOPIFY_ACCESS_TOKEN")


def fetch_products() -> list[dict]:
    """Fetch all products from the Shopify store via REST Admin API."""
    url = f"https://{SHOPIFY_STORE_URL}/admin/api/2024-01/products.json"
    headers = {"X-Shopify-Access-Token": SHOPIFY_ACCESS_TOKEN}
    products = []
    params = {"limit": 250}

    while url:
        resp = requests.get(url, headers=headers, params=params)
        resp.raise_for_status()
        data = resp.json()
        products.extend(data.get("products", []))

        # Handle pagination via Link header
        link = resp.headers.get("Link", "")
        url = None
        if 'rel="next"' in link:
            for part in link.split(","):
                if 'rel="next"' in part:
                    url = part.split("<")[1].split(">")[0]
        params = {}  # Only use params on first request

    print(f"Fetched {len(products)} products from Shopify")
    return products


def fetch_reviews_for_product(product_id: int) -> list[dict]:
    """
    Fetch reviews for a product.

    NOTE: Shopify's native reviews are available through the ProductReview
    metafield or through review app APIs (Judge.me, Stamped, Yotpo).
    This uses the Judge.me public API as an example. Adjust for your setup.
    """
    # Judge.me API example — swap this for your review source
    url = f"https://judge.me/api/v1/reviews"
    params = {
        "shop_domain": SHOPIFY_STORE_URL,
        "product_id": product_id,
        "per_page": 100,
    }
    try:
        resp = requests.get(url, params=params)
        resp.raise_for_status()
        return resp.json().get("reviews", [])
    except Exception as e:
        print(f"  Could not fetch reviews for product {product_id}: {e}")
        return []


def pull_from_shopify(output_path: str = "data/reviews_raw.json"):
    """Full pipeline: fetch products + their reviews, save to JSON."""
    products = fetch_products()
    all_reviews = []

    for product in tqdm(products, desc="Fetching reviews"):
        reviews = fetch_reviews_for_product(product["id"])
        for review in reviews:
            all_reviews.append({
                "review_id": review.get("id"),
                "product_id": product["id"],
                "product_title": product["title"],
                "product_type": product.get("product_type", ""),
                "rating": review.get("rating", 0),
                "title": review.get("title", ""),
                "body": review.get("body", ""),
                "author": review.get("reviewer", {}).get("name", "Anonymous"),
                "verified": review.get("verified_buyer", False),
                "created_at": review.get("created_at", ""),
            })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_reviews, f, indent=2)

    print(f"Saved {len(all_reviews)} reviews to {output_path}")
    return all_reviews


# ---------------------------------------------------------------------------
# Synthetic data generation (for demo / development)
# ---------------------------------------------------------------------------

PRODUCT_CATALOG = [
    {"id": 1, "title": "Alpine Puffer Jacket", "type": "Outerwear"},
    {"id": 2, "title": "Merino Wool Beanie", "type": "Accessories"},
    {"id": 3, "title": "Trail Runner Sneakers", "type": "Footwear"},
    {"id": 4, "title": "Organic Cotton Tee", "type": "Tops"},
    {"id": 5, "title": "Stretch Denim Jeans", "type": "Bottoms"},
    {"id": 6, "title": "Waterproof Hiking Boots", "type": "Footwear"},
    {"id": 7, "title": "Cashmere Scarf", "type": "Accessories"},
    {"id": 8, "title": "Lightweight Rain Shell", "type": "Outerwear"},
    {"id": 9, "title": "Performance Joggers", "type": "Bottoms"},
    {"id": 10, "title": "Canvas Weekender Bag", "type": "Bags"},
    {"id": 11, "title": "Bamboo Fiber Socks (3-pack)", "type": "Accessories"},
    {"id": 12, "title": "Insulated Water Bottle", "type": "Gear"},
]

# Review templates organized by theme for varied generation
REVIEW_TEMPLATES = {
    "sizing_complaint": [
        "Runs really {size_dir}. I normally wear a {size} and had to {action}. {extra}",
        "The sizing is off — ordered my usual {size} and it was way too {size_dir}. {extra}",
        "Love the design but the fit is {size_dir}. Had to exchange for a {new_size}. {extra}",
        "Disappointed with the sizing. I'm {height} and {weight}, ordered {size} and it didn't fit at all. {extra}",
    ],
    "quality_praise": [
        "Incredible quality for the price. {detail} Highly recommend.",
        "This is my {nth} purchase and the quality is consistently {adj}. {detail}",
        "You can tell this is well-made. {detail} Worth every penny.",
        "Exceeded my expectations. {detail} Will definitely buy more from this brand.",
    ],
    "quality_complaint": [
        "Started falling apart after {timeframe}. {detail} Not worth the price.",
        "The {component} broke within {timeframe} of normal use. {detail}",
        "Quality doesn't match the price tag. {detail} Expected better.",
        "Returned this because {detail}. The quality control needs work.",
    ],
    "shipping_positive": [
        "Arrived faster than expected! {detail} Great packaging too.",
        "Quick shipping and the product was exactly as described. {detail}",
    ],
    "shipping_negative": [
        "Took {days} days to arrive and the packaging was {pkg_issue}. {detail}",
        "Shipping was painfully slow. {detail} Product was fine once it arrived.",
    ],
    "feature_request": [
        "Great product but I wish it had {feature}. That would make it perfect.",
        "Love it overall. Only suggestion: add {feature}. {detail}",
        "Would buy again if they added {feature}. Currently it's {rating_word}.",
    ],
    "comparison": [
        "Switched from {competitor} and this is {comparison}. {detail}",
        "Better than {competitor} in {aspect} but worse in {other_aspect}. {detail}",
    ],
    "general_positive": [
        "Love this! {detail} Already recommended to friends.",
        "Exactly what I was looking for. {detail}",
        "{detail} Can't say enough good things.",
    ],
    "general_negative": [
        "Not what I expected. {detail} Might return it.",
        "Disappointing overall. {detail}",
    ],
}


def _fill_sizing_template(template: str, product: dict) -> str:
    size_dir = random.choice(["small", "large", "tight", "loose"])
    sizes = ["XS", "S", "M", "L", "XL", "XXL"]
    size = random.choice(sizes)
    idx = sizes.index(size)
    action = "size up" if size_dir in ("small", "tight") else "size down"
    new_idx = min(idx + 1, len(sizes) - 1) if "up" in action else max(idx - 1, 0)
    extras = [
        "Otherwise the quality is great.",
        "The material feels nice though.",
        "Frustrating because the style is exactly what I wanted.",
        "Check the size chart carefully before ordering.",
        "",
    ]
    return template.format(
        size_dir=size_dir, size=size, action=action,
        new_size=sizes[new_idx],
        height=random.choice(["5'6\"", "5'8\"", "5'10\"", "6'0\"", "6'2\""]),
        weight=random.choice(["130lbs", "150lbs", "170lbs", "190lbs", "210lbs"]),
        extra=random.choice(extras),
    )


def _fill_quality_template(template: str, product: dict) -> str:
    details = {
        "Outerwear": ["The stitching is impeccable", "Zipper feels solid", "Keeps me warm in -10C", "The insulation bunched up after two washes"],
        "Footwear": ["Great arch support", "The sole wore down quickly", "Comfortable right out of the box", "Waterproofing held up in heavy rain"],
        "Accessories": ["The material is super soft", "Colors haven't faded after many washes", "The elastic lost its stretch", "Perfect weight for layering"],
        "Tops": ["Fabric is breathable and soft", "Held its shape after washing", "The collar stretched out", "True to the photos online"],
        "Bottoms": ["The stretch is perfect for movement", "Waistband is comfortable all day", "The hem came undone", "Pockets are deep enough for a phone"],
        "Bags": ["Zippers are smooth and sturdy", "Straps are comfortable on the shoulder", "The canvas feels durable", "Inner lining tore after a month"],
        "Gear": ["Keeps drinks cold for 24 hours", "The lid seal is tight", "Dents easily", "Easy to clean"],
    }
    detail = random.choice(details.get(product["type"], ["Great product overall"]))
    return template.format(
        detail=detail,
        nth=random.choice(["second", "third", "fourth"]),
        adj=random.choice(["excellent", "outstanding", "top-notch", "superb"]),
        timeframe=random.choice(["two weeks", "a month", "three months", "six months"]),
        component=random.choice(["zipper", "stitching", "sole", "strap", "buckle", "lining"]),
    )


def _fill_feature_template(template: str, product: dict) -> str:
    features = {
        "Outerwear": ["a removable hood", "more color options", "inner pockets", "thumb holes"],
        "Footwear": ["wider width options", "better ankle support", "reflective details", "a vegan option"],
        "Accessories": ["more sizes", "a gift box option", "matching items", "a care guide"],
        "Tops": ["longer lengths", "a V-neck option", "UPF protection", "more patterns"],
        "Bottoms": ["a belt loop", "zippered pockets", "more inseam lengths", "a reinforced knee"],
        "Bags": ["a laptop sleeve", "a trolley strap", "waterproof zippers", "a shoe compartment"],
        "Gear": ["a handle loop", "a straw lid", "more size options", "custom engraving"],
    }
    feature = random.choice(features.get(product["type"], ["more options"]))
    return template.format(
        feature=feature,
        detail=random.choice(["Otherwise love it.", "Still a solid buy.", ""]),
        rating_word=random.choice(["good but not great", "decent", "okay"]),
    )


def _fill_generic_template(template: str, product: dict) -> str:
    details = [
        f"The {product['title']} is exactly as pictured.",
        "Great everyday item.",
        "Bought this as a gift and they loved it.",
        "Been using it daily for a month now.",
        f"Perfect addition to my {product['type'].lower()} collection.",
        "The color is slightly different than the photos.",
        "Customer service was helpful when I had questions.",
    ]
    competitors = ["North Face", "Patagonia", "Nike", "Allbirds", "Everlane", "Uniqlo"]
    aspects = ["quality", "fit", "price", "durability", "style", "comfort"]
    return template.format(
        detail=random.choice(details),
        competitor=random.choice(competitors),
        comparison=random.choice(["much better", "about the same", "slightly better"]),
        aspect=random.choice(aspects),
        other_aspect=random.choice(aspects),
        days=random.randint(7, 21),
        pkg_issue=random.choice(["damaged", "crushed", "wet", "poorly wrapped"]),
    )


def generate_single_review(product: dict, review_id: int) -> dict:
    """Generate a single synthetic review for a product."""
    # Weight themes by how common they are
    theme_weights = {
        "sizing_complaint": 0.15,
        "quality_praise": 0.20,
        "quality_complaint": 0.10,
        "shipping_positive": 0.05,
        "shipping_negative": 0.05,
        "feature_request": 0.10,
        "comparison": 0.05,
        "general_positive": 0.20,
        "general_negative": 0.10,
    }
    theme = random.choices(
        list(theme_weights.keys()),
        weights=list(theme_weights.values()),
        k=1
    )[0]

    template = random.choice(REVIEW_TEMPLATES[theme])

    # Fill template based on theme
    if "sizing" in theme:
        body = _fill_sizing_template(template, product)
        rating = random.choice([2, 3, 3])
    elif "quality_praise" in theme:
        body = _fill_quality_template(template, product)
        rating = random.choice([4, 5, 5])
    elif "quality_complaint" in theme:
        body = _fill_quality_template(template, product)
        rating = random.choice([1, 2, 2])
    elif "shipping_positive" in theme:
        body = _fill_generic_template(template, product)
        rating = random.choice([4, 5])
    elif "shipping_negative" in theme:
        body = _fill_generic_template(template, product)
        rating = random.choice([2, 3])
    elif "feature" in theme:
        body = _fill_feature_template(template, product)
        rating = random.choice([3, 4])
    elif "comparison" in theme:
        body = _fill_generic_template(template, product)
        rating = random.choice([3, 4, 5])
    elif "positive" in theme:
        body = _fill_generic_template(template, product)
        rating = random.choice([4, 5, 5])
    else:
        body = _fill_generic_template(template, product)
        rating = random.choice([1, 2, 3])

    # Generate a plausible date in the last 12 months
    days_ago = random.randint(1, 365)
    created_at = (datetime.now() - timedelta(days=days_ago)).isoformat()

    first_names = [
        "Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey",
        "Riley", "Quinn", "Avery", "Cameron", "Jamie", "Drew",
        "Skyler", "Dana", "Reese", "Hayden", "Peyton", "Emery",
    ]

    return {
        "review_id": review_id,
        "product_id": product["id"],
        "product_title": product["title"],
        "product_type": product["type"],
        "rating": rating,
        "title": "",  # Many real reviews skip the title
        "body": body.strip(),
        "author": f"{random.choice(first_names)} {chr(random.randint(65, 90))}.",
        "verified": random.random() > 0.2,
        "created_at": created_at,
        "theme": theme,  # Keep for training data creation
    }


def generate_synthetic_reviews(
    n_reviews: int = 500,
    output_path: str = "data/reviews_raw.json",
):
    """Generate a synthetic review dataset for demo purposes."""
    reviews = []
    for i in tqdm(range(n_reviews), desc="Generating reviews"):
        product = random.choice(PRODUCT_CATALOG)
        review = generate_single_review(product, review_id=i + 1)
        reviews.append(review)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(reviews, f, indent=2)

    # Print summary
    print(f"\nGenerated {len(reviews)} synthetic reviews")
    print(f"Products: {len(set(r['product_title'] for r in reviews))}")
    print(f"Avg rating: {sum(r['rating'] for r in reviews) / len(reviews):.1f}")
    print(f"Rating distribution:")
    for star in range(1, 6):
        count = sum(1 for r in reviews if r["rating"] == star)
        print(f"  {star}★: {count} ({count / len(reviews) * 100:.0f}%)")
    print(f"Saved to {output_path}")

    return reviews


# ---------------------------------------------------------------------------
# Preprocessing: chunking + metadata enrichment
# ---------------------------------------------------------------------------

def preprocess_reviews(
    input_path: str = "data/reviews_raw.json",
    output_path: str = "data/reviews_processed.json",
) -> list[dict]:
    """
    Preprocess raw reviews into chunks ready for embedding.

    Each chunk gets:
    - The review text (body, possibly split if very long)
    - Product metadata (title, type)
    - Rating and sentiment label
    - Unique chunk ID for retrieval tracing
    """
    with open(input_path) as f:
        reviews = json.load(f)

    chunks = []
    for review in reviews:
        body = review.get("body", "").strip()
        if not body:
            continue

        # Determine sentiment from star rating
        rating = review.get("rating", 3)
        if rating >= 4:
            sentiment = "positive"
        elif rating <= 2:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Build the text chunk with product context baked in
        # This helps the embedding model understand what the review is about
        chunk_text = (
            f"Product: {review['product_title']} ({review['product_type']}). "
            f"Rating: {rating}/5. "
            f"Review: {body}"
        )

        chunk = {
            "chunk_id": f"review_{review['review_id']}",
            "text": chunk_text,
            "body": body,  # Keep raw body for display
            "product_id": review["product_id"],
            "product_title": review["product_title"],
            "product_type": review["product_type"],
            "rating": rating,
            "sentiment": sentiment,
            "author": review.get("author", "Anonymous"),
            "verified": review.get("verified", False),
            "created_at": review.get("created_at", ""),
        }
        chunks.append(chunk)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(chunks, f, indent=2)

    print(f"Preprocessed {len(chunks)} review chunks")
    print(f"Sentiment distribution: "
          f"positive={sum(1 for c in chunks if c['sentiment'] == 'positive')}, "
          f"neutral={sum(1 for c in chunks if c['sentiment'] == 'neutral')}, "
          f"negative={sum(1 for c in chunks if c['sentiment'] == 'negative')}")
    print(f"Saved to {output_path}")

    return chunks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest review data")
    parser.add_argument(
        "--mode",
        choices=["api", "synthetic"],
        default="synthetic",
        help="Data source: 'api' for Shopify store, 'synthetic' for demo data",
    )
    parser.add_argument("--n-reviews", type=int, default=500)
    parser.add_argument("--output", default="data/reviews_raw.json")
    args = parser.parse_args()

    if args.mode == "api":
        pull_from_shopify(args.output)
    else:
        generate_synthetic_reviews(args.n_reviews, args.output)

    # Always run preprocessing after ingestion
    preprocess_reviews(args.output, "data/reviews_processed.json")
