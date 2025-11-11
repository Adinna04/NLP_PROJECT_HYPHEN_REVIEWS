#simulated_qa

import pandas as pd
import numpy as np

REVIEWS_CSV = "hyphen_reviews_cleaned.csv"
SUMMARIES_CSV = "review_summaries.csv"
SENTIMENT_CSV = "hyphen_sentiment_results.csv"

df_reviews = pd.read_csv(REVIEWS_CSV, encoding="utf-8")
df_summaries = pd.read_csv(SUMMARIES_CSV, encoding="utf-8")
df_sentiment = pd.read_csv(SENTIMENT_CSV, encoding="utf-8")

text_col = None
for c in df_reviews.columns:
    if "review" in c.lower() or "text" in c.lower() or "clean" in c.lower():
        text_col = c
        break
if text_col is None:
    raise ValueError("No review/text column found in CSV.")

reviews = df_reviews[text_col].astype(str).tolist()


questions = [
    "Is the sunscreen effective and long-lasting?",
    "Does it cause any skin irritation or breakouts?",
    "Is it suitable for all skin types?",
    "Does it leave a white cast or greasy residue?",
    "Is the product value for money?",
]

def generate_answer(question, reviews, sentiment_df, top_n=5):
    question_keywords = {
        "effective": ["effective", "protect", "lasting", "sunburn", "spf"],
        "irritation": ["irritation", "breakout", "rash", "allergic", "redness"],
        "skin types": ["oily", "dry", "combination", "sensitive", "skin type"],
        "white cast": ["white cast", "greasy", "shiny", "residue", "oil"],
        "value": ["expensive", "cheap", "worth", "value", "price"],
    }

    q_key = None
    for k in question_keywords.keys():
        if k in question.lower():
            q_key = k
            break
    if q_key is None:
        q_key = list(question_keywords.keys())[0] 

    keywords = question_keywords[q_key]

    matched_reviews = [r for r in reviews if any(kw in r.lower() for kw in keywords)]

    if "vader_label" in sentiment_df.columns:
        sentiment_map = {
            r: sentiment_df[sentiment_df[text_col] == r]["vader_label"].values[0]
            for r in matched_reviews
            if r in sentiment_df[text_col].values
        }
        pos_count = sum(1 for s in sentiment_map.values() if s == "positive")
        neg_count = sum(1 for s in sentiment_map.values() if s == "negative")
    else:
        pos_count, neg_count = None, None

    if matched_reviews:
        sample_reviews = matched_reviews[:top_n]
        answer = f"Based on {len(matched_reviews)} reviews, key points:\n"
        for r in sample_reviews:
            answer += f" - {r}\n"
        if pos_count is not None and neg_count is not None:
            answer += f"Sentiment: {pos_count} positive, {neg_count} negative.\n"
    else:
        answer = "No specific mentions found in reviews."

    return answer

qa_pairs = []
for q in questions:
    ans = generate_answer(q, reviews, df_sentiment)
    qa_pairs.append((q, ans))
    print(f"\nQ: {q}\nA: {ans}")

qa_df = pd.DataFrame(qa_pairs, columns=["Question", "Answer"])
qa_df.to_csv("simulated_qa.csv", index=False, encoding="utf-8-sig")
print("\nSaved QA -> simulated_qa.csv")
