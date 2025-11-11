import pandas as pd
import re
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
import nltk

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

print(" Step 1: Reading CSV File...")
df = pd.read_csv("hyphen_reviews_translated.csv")

print("Handling missing or corrupted data...")
df["Review"] = df["Review"].astype(str).fillna("")

def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text() 
    text = re.sub(r"http\S+|www\S+", "", text) 
    text = re.sub(
        r"[^a-zA-Z0-9\s.,!?']+", "", text
    )  
    text = text.lower()  
    return text


df["cleaned_review"] = df["Review"].apply(clean_text)

df = df.drop_duplicates(subset=["cleaned_review"])

print("Tokenizing reviews...")
df["word_tokens"] = df["cleaned_review"].apply(word_tokenize)
df["sent_tokens"] = df["cleaned_review"].apply(sent_tokenize)

stop_words = set(stopwords.words("english"))

def remove_stopwords(tokens):
    return [word for word in tokens if word.lower() not in stop_words]


df["filtered_tokens"] = df["word_tokens"].apply(remove_stopwords)

lemmatizer = WordNetLemmatizer()


def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(token) for token in tokens]


df["lemmatized_tokens"] = df["filtered_tokens"].apply(lemmatize_tokens)

df.to_csv("hyphen_reviews_cleaned.csv", index=False, encoding="utf-8")

print("\nData Cleaning & Normalization Completed!")
print("Cleaned file saved as: hyphen_reviews_cleaned.csv")
print(df[["Review", "cleaned_review", "lemmatized_tokens"]].head(5))
