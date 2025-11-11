
#LANGUAGE IDENTIFICATION & TRANSLATION

import pandas as pd
from langdetect import detect, DetectorFactory
from googletrans import Translator
import time

DetectorFactory.seed = 0

data = pd.read_csv("hyphen_reviews.csv")

translator = Translator()

languages = []
translated_reviews = []

print(" Starting language identification and translation...\n")

for index, row in data.iterrows():
    review = str(row["Review"])
    try:

        lang = detect(review)
    except:
        lang = "unknown"

    languages.append(lang)


    if lang != "en" and lang != "unknown":
        try:
            translated = translator.translate(review, src=lang, dest="en").text
            print(f"Translated Review {index+1}: {lang} → en")
        except Exception as e:
            translated = review  
            print(f"Translation failed for Review {index+1}")
    else:
        translated = review

    translated_reviews.append(translated)
    time.sleep(0.5) 

data["Language"] = languages
data["Translated_Review"] = translated_reviews

data.to_csv("hyphen_reviews_translated.csv", index=False, encoding="utf-8")

print("\nLanguage detection and translation completed successfully!")
print("File saved as 'hyphen_reviews_translated.csv'")
