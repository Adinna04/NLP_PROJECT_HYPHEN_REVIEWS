#ner_information_extraction
import pandas as pd
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

spacy.cli.download("en_core_web_sm")
nlp = spacy.load("en_core_web_sm")

print("🔹 Step 1: Reading Cleaned Review Data...")
df = pd.read_csv("hyphen_reviews_cleaned.csv", encoding="utf-8", on_bad_lines="skip")

text_col = None
for c in df.columns:
    if c.lower() in ["review", "reviews", "cleaned_review", "text", "comment"]:
        text_col = c
        break

if text_col is None:
    raise KeyError(
        "No suitable text column found. Please verify your CSV column names."
    )
else:
    print(f"Using column: {text_col}")

df[text_col] = df[text_col].astype(str)

print("\nPerforming Named Entity Recognition (NER)...")

all_entities = []

for doc in nlp.pipe(df[text_col], batch_size=20, disable=["parser", "tagger"]):
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    all_entities.append(entities)

df["entities"] = all_entities

print("\nSample Extracted Entities from First 5 Reviews:")
for i, ents in enumerate(df["entities"].head(5), 1):
    print(f"\nReview {i}: {ents}")

from collections import Counter

all_entity_labels = [label for ents in df["entities"] for (_, label) in ents]
entity_label_counts = Counter(all_entity_labels)

print("\nMost Common Entity Types:")
for label, count in entity_label_counts.most_common():
    print(f"{label}: {count}")

print("\nCreating Bag-of-Words and TF-IDF representations...")

bow_vectorizer = CountVectorizer(max_features=500)
bow_matrix = bow_vectorizer.fit_transform(df[text_col])
bow_df = pd.DataFrame(
    bow_matrix.toarray(), columns=bow_vectorizer.get_feature_names_out()
)
# TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=500)
tfidf_matrix = tfidf_vectorizer.fit_transform(df[text_col])
tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(), columns=tfidf_vectorizer.get_feature_names_out()
)

print("BoW and TF-IDF representations created successfully!")

print("\nBuilding Word2Vec model...")

sentences = [text.split() for text in df[text_col]]
w2v_model = Word2Vec(sentences, vector_size=100, window=5, min_count=2, sg=1)

try:
    print("\nWords most similar to 'good':")
    print(w2v_model.wv.most_similar("good", topn=5))
except KeyError:
    print("Word 'good' not found in vocabulary!")

print("\nComputing semantic similarity between first 5 reviews...")

def review_vector(words):
    words = [w for w in words if w in w2v_model.wv]
    if not words:
        return np.zeros(w2v_model.vector_size)
    return np.mean(w2v_model.wv[words], axis=0)


review_vectors = np.array([review_vector(text.split()) for text in df[text_col]])
similarity_matrix = cosine_similarity(review_vectors)

print("\nSemantic Similarity (first 5 reviews):")
print(similarity_matrix[:5, :5])

df.to_csv("phase2_entities_bow_tfidf.csv", index=False, encoding="utf-8")
bow_df.to_csv("bow_matrix.csv", index=False)
tfidf_df.to_csv("tfidf_matrix.csv", index=False)

print("\nResults saved as:")
print(" - phase2_entities_bow_tfidf.csv")
print(" - bow_matrix.csv")
print(" - tfidf_matrix.csv")

print(
    "\nPhase 2: Information Extraction & Semantic Representation Completed Successfully!"
)
