# sentiment_classical
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import spacy

CLEANED_CSV = "hyphen_reviews_cleaned.csv" 

nlp = spacy.load("en_core_web_sm")

print("Loading cleaned reviews...")
df = pd.read_csv(CLEANED_CSV, encoding="utf-8", on_bad_lines="skip")

text_col = next(
    (
        c
        for c in df.columns
        if "clean" in c.lower() or "review" in c.lower() or "text" in c.lower()
    ),
    None,
)
if text_col is None:
    raise ValueError("No review/text column found in CSV.")

df[text_col] = df[text_col].astype(str)
texts = df[text_col].tolist()
print(f"Loaded {len(texts)} reviews from column '{text_col}'\n")

print("Running lexicon-based scoring (VADER + TextBlob)...")
vader = SentimentIntensityAnalyzer()


def lexicon_scores(text):
    vs = vader.polarity_scores(text)
    tb = TextBlob(text).sentiment.polarity
    return vs["compound"], tb

df["vader_compound"], df["textblob_polarity"] = zip(*df[text_col].map(lexicon_scores))

def vader_label(compound):
    if compound > 0.05:
        return "positive"
    elif compound < -0.05:
        return "negative"
    else:
        return "neutral"


df["vader_label"] = df["vader_compound"].apply(vader_label)
print("\nLexicon label distribution (VADER):")
print(df["vader_label"].value_counts())

fig = plt.figure(figsize=(5, 4))
df["vader_label"].value_counts().plot(kind="pie", autopct="%1.1f%%", ylabel="")
plt.title("Sentiment distribution (VADER)")
plt.tight_layout()
plt.savefig("lexicon_sentiment_distribution.png")
plt.close()
print("Saved chart -> lexicon_sentiment_distribution.png\n")

print("Extracting sentence-level highlights...")
all_sentences = []
sentence_map = []

for i, doc in enumerate(nlp.pipe(df[text_col].astype(str), disable=[])):
    for sent in doc.sents:
        s = sent.text.strip()
        if s:
            all_sentences.append(s)
            sentence_map.append(i)

sent_scores = [vader.polarity_scores(s)["compound"] for s in all_sentences]
sent_df = pd.DataFrame(
    {
        "review_idx": sentence_map,
        "sentence": all_sentences,
        "vader_compound": sent_scores,
    }
)

top_pos = sent_df.sort_values("vader_compound", ascending=False).head(5)
top_neg = sent_df.sort_values("vader_compound").head(5)

print("\nTop 5 Positive Sentences:")
for s in top_pos["sentence"].values:
    print(" -", s)

print("\nTop 5 Negative Sentences:")
for s in top_neg["sentence"].values:
    print(" -", s)

print("\nScoring noun-chunks...")
phrase_scores = {}
for _, row in sent_df.iterrows():
    doc = nlp(row["sentence"])
    score = row["vader_compound"]
    for nc in doc.noun_chunks:
        phrase = nc.text.strip().lower()
        if len(phrase) < 2:
            continue
        phrase_scores.setdefault(phrase, []).append(score)

phrase_summary = [
    (p, np.mean(scores), len(scores)) for p, scores in phrase_scores.items()
]
phrase_summary = sorted(phrase_summary, key=lambda x: (x[2], abs(x[1])), reverse=True)

print("\nTop 10 phrases by frequency & score:")
for p, avg, freq in phrase_summary[:10]:
    print(f" - {p} — {avg:.3f} — {freq}")

df.to_csv("hyphen_sentiment_results.csv", index=False, encoding="utf-8")
sent_df.to_csv("sentences_with_scores.csv", index=False, encoding="utf-8")
print("\nSaved outputs: hyphen_sentiment_results.csv & sentences_with_scores.csv")
