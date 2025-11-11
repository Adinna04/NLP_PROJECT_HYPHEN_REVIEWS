# vector_semantics
import pandas as pd
import spacy
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

CLEANED_CSV = "hyphen_reviews_cleaned.csv"
df = pd.read_csv(CLEANED_CSV, encoding="utf-8", on_bad_lines="skip")

text_col = None
for c in df.columns:
    if "clean" in c.lower() or "review" in c.lower() or "text" in c.lower():
        text_col = c
        break
if text_col is None:
    raise ValueError("No review/text column found in CSV.")

nlp = spacy.load("en_core_web_sm")
corpus = []
for doc in nlp.pipe(df[text_col].astype(str), disable=["ner", "parser"]):
    tokens = [
        token.text.lower() for token in doc if token.is_alpha and not token.is_stop
    ]
    corpus.append(tokens)

print(f"Corpus prepared: {len(corpus)} reviews tokenized")

w2v_model = Word2Vec(
    sentences=corpus, vector_size=100, window=5, min_count=2, workers=4, sg=1
)
print(" Word2Vec model trained")

features = ["sunscreen", "texture", "fragrance", "effect", "packaging"]

print("\nTop 5 semantically similar words per feature:")
similar_words = {}

for feature in features:
    if feature in w2v_model.wv.key_to_index:
        sims = w2v_model.wv.most_similar(feature, topn=5)
        similar_words[feature] = sims
        print(f"\nFeature: {feature}")
        for word, score in sims:
            print(f" - {word} (similarity: {score:.3f})")
    else:
        print(f"\nFeature '{feature}' not in vocabulary!")

results = []
for f, sims in similar_words.items():
    for word, score in sims:
        results.append({"feature": f, "similar_word": word, "similarity": score})

pd.DataFrame(results).to_csv(
    "feature_similarity_results.csv", index=False, encoding="utf-8-sig"
)
print("\nSaved results -> feature_similarity_results.csv")
