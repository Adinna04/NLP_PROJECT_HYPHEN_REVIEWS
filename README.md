🧠 Product Review Analysis using NLP — Hyphen Sunscreen SPF 50
📘 Overview

This project performs a complete end-to-end Natural Language Processing (NLP) pipeline on customer reviews scraped from Hyphen’s product page
.
It extracts reviews, cleans and translates them, performs syntactic and semantic analysis, identifies sentiments, summarizes opinions, and generates simulated Q&A insights automatically.

⚙️ Project Workflow
🔹 Phase 1 — Data Scraping

Goal: Collect all product reviews from the website.

Tools: Selenium, BeautifulSoup, Pandas.

Process:

Opens the Hyphen sunscreen product page.

Repeatedly clicks the "Load More" button until all reviews are loaded.

Extracts each review’s text and saves it as hyphen_reviews.csv.

Output File: hyphen_reviews.csv

🔹 Phase 2 — Language Identification & Translation

Goal: Detect the language of each review and translate to English.

Tools: langdetect, googletrans.

Steps:

Detect language using langdetect.

Translate non-English reviews into English.

Append language codes and translated text.

Output File: hyphen_reviews_translated.csv

🔹 Phase 3 — Data Cleaning & Normalization

Goal: Clean and preprocess the reviews for NLP tasks.

Tools: BeautifulSoup, NLTK.

Tasks:

Remove HTML tags, URLs, and special symbols.

Tokenize into words and sentences.

Remove stopwords.

Lemmatize tokens to their root form.

Output File: hyphen_reviews_cleaned.csv

🔹 Phase 4 — Syntactic & Semantic Analysis

Goal: Understand sentence structure using POS tagging.

Tools: NLTK (POS Tagger, FreqDist).

Analysis Includes:

Part-of-Speech tagging for all tokens.

Frequency of different POS tags.

Extraction of most common adjectives and verbs.

Output File: pos_tag_distribution.csv

🔹 Phase 5 — Information Extraction (NER + Vectorization)

Goal: Identify entities and represent text numerically.

Tools: spaCy, TF-IDF, Bag-of-Words, Word2Vec.

Steps:

Perform Named Entity Recognition (NER) using spaCy.

Create Bag-of-Words and TF-IDF matrices.

Train a Word2Vec model to learn semantic relationships.

Calculate semantic similarity between reviews.

Output Files:

phase2_entities_bow_tfidf.csv

bow_matrix.csv

tfidf_matrix.csv

🔹 Phase 6 — Sentiment Analysis (Classical Approach)

Goal: Detect review sentiment using lexicon-based methods.

Tools: VADER, TextBlob, spaCy.

Steps:

Assign polarity scores and classify into positive, negative, neutral.

Generate sentiment distribution pie chart.

Identify top 5 positive and negative sentences.

Score and rank frequent noun phrases.

Output Files:

hyphen_sentiment_results.csv

sentences_with_scores.csv

lexicon_sentiment_distribution.png

🔹 Phase 7 — Review Summarization

Goal: Summarize reviews using clustering.

Tools: TF-IDF, KMeans, Cosine Similarity.

Method:

Represent reviews using TF-IDF vectors.

Cluster them into groups based on similarity.

Pick the most representative review per cluster (closest to centroid).

Output File: review_summaries.csv

🔹 Phase 8 — Simulated Q&A Generation

Goal: Automatically generate answers to common user queries.

Tools: Pandas, simple keyword matching, sentiment integration.

Process:

Predefined 5 common questions (e.g., “Does it cause breakouts?”).

Extract relevant reviews containing related keywords.

Combine them with sentiment data to create an AI-like answer summary.

Output File: simulated_qa.csv

📁 Output Files Summary
Phase	Output File	Description
1	hyphen_reviews.csv	Raw scraped reviews
2	hyphen_reviews_translated.csv	Language-tagged & translated reviews
3	hyphen_reviews_cleaned.csv	Cleaned, tokenized, lemmatized text
4	pos_tag_distribution.csv	POS tag frequency table
5	phase2_entities_bow_tfidf.csv	Named entities & vector features
5	bow_matrix.csv, tfidf_matrix.csv	Vector representations
6	hyphen_sentiment_results.csv	Sentiment labels for each review
6	sentences_with_scores.csv	Sentence-level sentiment scores
6	lexicon_sentiment_distribution.png	Sentiment chart
7	review_summaries.csv	Cluster-based representative summaries
8	simulated_qa.csv	Automated Q&A responses
🧩 Dependencies

Install all dependencies before running scripts:

pip install selenium beautifulsoup4 webdriver-manager pandas langdetect googletrans==4.0.0-rc1
pip install nltk spacy gensim scikit-learn textblob vaderSentiment matplotlib


Download required NLP models:

python -m spacy download en_core_web_sm

▶️ How to Run

Each phase can be executed independently in sequence:

python 1_scrape_reviews.py
python 2_language_translation.py
python 3_data_cleaning.py
python 4_syntactic_semantic_analysis.py
python 5_ner_information_extraction.py
python 6_sentiment_classical.py
python 7_summarization.py
python 8_simulated_qa.py


Alternatively, you can run them in one combined notebook or script (as you have written).

📊 Insights You Can Derive

Overall product sentiment (positive/negative ratio).

Key descriptive terms (adjectives, verbs).

Word similarity for important features.

Frequent phrases with high/low sentiment.

Cluster-based summaries of customer opinions.

Question–Answer insights from actual user feedback.

💡 Example Outputs

Top Positive Sentence:

“This sunscreen feels super light and non-greasy — perfect for daily use!”

Top Negative Sentence:

“It made my skin oily and left a slight white cast.”

Example Q&A:
Q: Is it suitable for all skin types?
A: Based on 35 reviews, most users mentioned that it works well on oily and combination skin. 22 positive, 4 negative sentiments detected.

🏁 Final Note

This project demonstrates a complete NLP pipeline — from raw data collection to advanced text analytics and summarization — applied to real-world product reviews.
It can be extended for any e-commerce platform, product comparison, or brand reputation analysis.