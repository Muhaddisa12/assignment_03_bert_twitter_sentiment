"""
generate_sample_dataset.py
---------------------------
Generates a SMALL synthetic tweet dataset purely so you can smoke-test the
full pipeline (train_bert.py -> app.py) in a couple of minutes before
running the real training job on the full Kaggle/Sentiment140 dataset.

This is NOT the dataset you submit. Your README must cite the real
dataset source (see README.md "Dataset" section).

Usage:
    python generate_sample_dataset.py --out dataset/sample_demo.csv --n 300
"""

import argparse
import random
import pandas as pd

POSITIVE_TEMPLATES = [
    "I love the new {thing}, it works really well!",
    "Amazing {thing}, best experience ever!",
    "Really happy with the {thing} today, great job team.",
    "This {thing} update made everything so much faster, thank you!",
    "Absolutely fantastic {thing}, exceeded my expectations.",
    "Great support from the {thing} team, very helpful!",
    "Can't stop smiling, the {thing} was perfect today.",
]

NEGATIVE_TEMPLATES = [
    "This {thing} is so slow and keeps crashing.",
    "Worst {thing} experience I've had, very disappointed.",
    "The {thing} broke again, so frustrating.",
    "I hate how the {thing} update ruined everything.",
    "Terrible {thing}, do not recommend at all.",
    "Nothing works, {thing} support ignored my ticket.",
    "Extremely annoyed with the {thing} today.",
]

NEUTRAL_TEMPLATES = [
    "The {thing} was okay, nothing special.",
    "Not sure how I feel about the new {thing} yet.",
    "The {thing} works as expected, no complaints.",
    "Just used the {thing}, seems average so far.",
    "The {thing} update was released today.",
    "Checking out the {thing}, will update later.",
    "{thing} is fine I guess, still deciding.",
]

THINGS = [
    "app", "delivery", "service", "phone", "update", "website", "flight",
    "game", "laptop", "coffee shop", "customer support", "software",
    "gadget", "subscription", "streaming service",
]


def build_dataset(n_per_class):
    rows = []
    for label, templates in [
        ("positive", POSITIVE_TEMPLATES),
        ("negative", NEGATIVE_TEMPLATES),
        ("neutral", NEUTRAL_TEMPLATES),
    ]:
        for _ in range(n_per_class):
            template = random.choice(templates)
            thing = random.choice(THINGS)
            rows.append({"text": template.format(thing=thing), "sentiment": label})
    random.shuffle(rows)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="dataset/sample_demo.csv")
    parser.add_argument("--n", type=int, default=300, help="Total rows (approx, split across 3 classes)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    n_per_class = max(1, args.n // 3)
    df = build_dataset(n_per_class)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    main()
