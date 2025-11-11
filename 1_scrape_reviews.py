#Data Scraping
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time
import random

URL = "https://letshyphen.com/products/all-i-need-sunscreen-spf-50"


def start_browser():
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    return driver


def click_load_more(driver, max_clicks=80):
    print("\n Loading more reviews...")
    click_count = 0
    while click_count < max_clicks:
        try:
            load_btn = driver.find_element(
                By.CSS_SELECTOR, "a.jdgm-paginate__load-more"
            )
            driver.execute_script("arguments[0].scrollIntoView(true);", load_btn)
            driver.execute_script("arguments[0].click();", load_btn)
            click_count += 1
            print(f"Clicked Load More ({click_count}) times...")
            time.sleep(random.uniform(1.5, 2.5))
        except Exception:
            print(" No more 'Load More' button found — probably all reviews loaded.")
            break
    print(f" Total Load More Clicks: {click_count}")
    return click_count


def extract_reviews(driver):
    soup = BeautifulSoup(driver.page_source, "html.parser")
    review_divs = soup.find_all("div", class_="jdgm-rev__body")
    reviews = [r.get_text(strip=True) for r in review_divs if r.get_text(strip=True)]
    print(f"\nTotal Reviews Extracted: {len(reviews)}")
    return reviews


def save_reviews(reviews, filename="hyphen_reviews.csv"):
    df = pd.DataFrame({"Review": reviews})
    df.drop_duplicates(subset="Review", inplace=True)
    df.to_csv(filename, index=False, encoding="utf-8")
    print(f"Saved {len(df)} unique reviews to '{filename}'")


def main():
    print("\nStarting Review Scraper for Hyphen Sunscreen...\n")
    driver = start_browser()
    driver.get(URL)
    print("Product page opened. Waiting for reviews to load...\n")
    time.sleep(5)

    click_load_more(driver, max_clicks=80)


    reviews = extract_reviews(driver)
    driver.quit()
    print("\nBrowser closed successfully.")
    save_reviews(reviews)

    print("\n PHASE 1 COMPLETE — Reviews collected successfully!\n")


if __name__ == "__main__":
    main()
