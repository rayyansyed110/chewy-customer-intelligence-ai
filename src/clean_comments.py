import re

import emoji
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

INPUT_PATH = "data/chewy_all_comments.csv"
OUTPUT_PATH = "data/cleaned_comments.csv"

SPAM_ONLY = {
    "nice",
    "wow",
    "cool",
    "lol",
    "lmao",
    "awesome",
    "great",
    "ok",
    "okay",
}
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text):
    text = str(text)
    text = URL_PATTERN.sub(" ", text)
    text = emoji.replace_emoji(text, replace="")
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def is_english(text):
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False


def is_spammy_short_comment(text):
    normalized = re.sub(r"[^a-zA-Z']+", " ", text).lower().strip()
    if not normalized:
        return True
    words = normalized.split()
    if len(words) < 3:
        return True
    return normalized in SPAM_ONLY


def main():
    df = pd.read_csv(INPUT_PATH)

    df = df.dropna(subset=["comment_text"]).copy()
    df["comment_text"] = df["comment_text"].astype(str).map(clean_text)
    df = df[df["comment_text"].str.strip().ne("")]
    df = df.drop_duplicates(subset=["comment_text"])
    df = df[~df["comment_text"].map(is_spammy_short_comment)]
    df = df[df["comment_text"].map(is_english)]
    df = df.reset_index(drop=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(df)} cleaned comments to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
