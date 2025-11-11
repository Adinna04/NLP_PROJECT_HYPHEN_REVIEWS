#Summarization

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
CLEANED_CSV = "hyphen_reviews_cleaned.csv"

print("🔹 Loading cleaned review data...")
df = pd.read_csv(CLEANED_CSV, encoding='utf-8', on_bad_lines='skip')
df.columns = df.columns.str.strip().str.replace("ï»¿", "") 

text_col = None
for c in df.columns:
    if any(keyword in c.lower() for keyword in ["review", "clean", "text", "comment"]):
        text_col = c
        break

if text_col is None:
    raise ValueError("No review/text column found in CSV. Please verify your file.")
else:
    print(f"Using text column: '{text_col}'")

df = df.dropna(subset=[text_col])
df = df[df[text_col].str.strip().astype(bool)]
reviews = df[text_col].astype(str).tolist()
print(f"Loaded {len(reviews)} reviews for summarization.")

vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
tfidf_matrix = vectorizer.fit_transform(reviews)
print("TF-IDF vectors created successfully.")

num_clusters = 5 
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
kmeans.fit(tfidf_matrix)
df["cluster"] = kmeans.labels_
print(f"Reviews clustered into {num_clusters} clusters.")

summaries = []
for cluster_id in range(num_clusters):
    cluster_indices = df[df["cluster"] == cluster_id].index.tolist()
    cluster_vectors = tfidf_matrix[cluster_indices]

    centroid = np.asarray(cluster_vectors.mean(axis=0)).reshape(1, -1)

    sims = cosine_similarity(cluster_vectors, centroid)

    best_idx = cluster_indices[sims.argmax()]
    summary_review = reviews[best_idx]
    summaries.append((cluster_id, summary_review))

    print(f"\nCluster {cluster_id} summary:")
    print(" -", summary_review)

summary_df = pd.DataFrame(summaries, columns=["cluster", "representative_review"])
summary_df.to_csv("review_summaries.csv", index=False, encoding="utf-8-sig")

print("\nSaved summaries -> review_summaries.csv")
print("Phase 6: Review Summarization Completed Successfully!")
