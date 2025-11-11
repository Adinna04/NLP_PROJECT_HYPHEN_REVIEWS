#syntactic_semantic_analysis
import pandas as pd
import nltk
from nltk import pos_tag, FreqDist
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng') 
nltk.download('punkt')
nltk.download('stopwords')

print("Step 1: Reading preprocessed data...")
df = pd.read_csv("hyphen_reviews_cleaned.csv", encoding='utf-8', on_bad_lines='skip')

text_col = None
for c in df.columns:
    if c.lower() in ['review', 'reviews', 'cleaned_review', 'text', 'comment']:
        text_col = c
        break

if text_col is None:
    raise KeyError("No column found for reviews! Please check your CSV column names.")
else:
    print(f"Using column: {text_col}")

df[text_col] = df[text_col].astype(str)

print("Step 2: Tokenizing and POS Tagging...")
df['tokens'] = df[text_col].apply(word_tokenize)
df['pos_tags'] = df['tokens'].apply(pos_tag)

print("POS tagging completed successfully!")

print("\nSample POS Tags for First 5 Reviews:")
for i, tags in enumerate(df['pos_tags'].head(5), 1):
    print(f"\nReview {i}:")
    print(tags)

all_tags = [tag for review in df['pos_tags'] for (word, tag) in review]
tag_fd = FreqDist(all_tags)

print("\nMost Common POS Tags (Overall):")
for tag, freq in tag_fd.most_common(10):
    print(f"{tag}: {freq}")

adjectives = [word for review in df['pos_tags'] for (word, tag) in review if tag in ['JJ', 'JJR', 'JJS']]
verbs = [word for review in df['pos_tags'] for (word, tag) in review if tag.startswith('VB')]

adj_fd = FreqDist(adjectives)
verb_fd = FreqDist(verbs)

print("\nTop 10 Adjectives used in Reviews:")
for word, freq in adj_fd.most_common(10):
    print(f"{word}: {freq}")

print("\nTop 10 Verbs used in Reviews:")
for word, freq in verb_fd.most_common(10):
    print(f"{word}: {freq}")

stop_words = set(stopwords.words('english'))
filtered_adj = [w for w in adjectives if w.lower() not in stop_words]
filtered_verbs = [w for w in verbs if w.lower() not in stop_words]

output = pd.DataFrame({
    'POS_Tag': list(tag_fd.keys()),
    'Frequency': list(tag_fd.values())
}).sort_values(by='Frequency', ascending=False)

output.to_csv("pos_tag_distribution.csv", index=False, encoding='utf-8')
print("\nPOS Tag distribution saved to pos_tag_distribution.csv")

print("\nPhase 2 Completed: Syntactic & Semantic Analysis Done!")
