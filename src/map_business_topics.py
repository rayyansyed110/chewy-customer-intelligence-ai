import pandas as pd

TOPIC_RESULTS = "data/topic_results.csv"
TOPIC_INFO = "data/topic_info.csv"
SENTIMENT_RESULTS = "data/sentiment_results.csv"
EMOTION_RESULTS = "data/emotion_results.csv"

OUTPUT_LABELS = "data/topic_business_labels.csv"
OUTPUT_SUMMARY = "data/business_sentiment_summary.csv"
OUTPUT_TOPIC_LOOKUP = "data/topic_business_lookup.csv"


TOPIC_TO_BUSINESS = {
    -1: "General Conversation",
    0: "General Conversation",
    1: "Content & Creative",
    2: "Customer Service & Help",
    3: "Pet Care Education",
    4: "Pet Care Education",
    5: "Pet Food & Products",
    6: "Pet Pharmacy & Medication",
    7: "Brand Advocacy",
    8: "Pet Care Education",
    9: "Customer Service & Help",
    10: "Brand Advocacy",
    11: "Brand Advocacy",
    12: "Product Assembly & Setup",
    13: "Brand Advocacy",
    14: "Brand Advocacy",
    15: "Brand Advocacy",
    16: "Content & Creative",
    17: "Customer Service & Help",
    18: "Content & Creative",
    19: "Pet Pharmacy & Medication",
    20: "Pet Care Education",
    21: "Product Assembly & Setup",
    22: "Pet Care Education",
    23: "Content & Creative",
    24: "Brand Advocacy",
    25: "Brand Advocacy",
    26: "Brand Advocacy",
    27: "Customer Service & Help",
    28: "Website Experience",
    29: "Pet Care Education",
    30: "Brand Advocacy",
    31: "Pet Care Education",
    32: "Brand Advocacy",
}


def main():
    topic_df = pd.read_csv(TOPIC_RESULTS)
    topic_info = pd.read_csv(TOPIC_INFO)
    sentiment_df = pd.read_csv(SENTIMENT_RESULTS)
    emotion_df = pd.read_csv(EMOTION_RESULTS)

    merged = topic_df.merge(sentiment_df, on="comment_id", how="left", suffixes=("", "_sentiment"))
    merged = merged.merge(emotion_df[["comment_id", "emotion", "emotion_score"]], on="comment_id", how="left")

    merged["topic_label"] = merged["topic"].map(TOPIC_TO_BUSINESS).fillna("General Conversation")

    merged = merged.rename(columns={"comment_text": "comment"})

    label_cols = [
        "comment_id",
        "comment",
        "topic",
        "topic_label",
        "sentiment",
        "emotion",
        "sentiment_score",
        "emotion_score",
        "topic_prob",
        "video_title",
        "video_id",
    ]
    label_cols = [col for col in label_cols if col in merged.columns]

    labels_out = merged[label_cols].copy()
    labels_out = labels_out.rename(columns={"topic": "topic_id"})
    labels_out.to_csv(OUTPUT_LABELS, index=False)

    topic_lookup = topic_info[["Topic", "Count", "Name", "Representation"]].copy()
    topic_lookup["business_label"] = topic_lookup["Topic"].map(TOPIC_TO_BUSINESS).fillna("General Conversation")
    topic_lookup.to_csv(OUTPUT_TOPIC_LOOKUP, index=False)

    sentiment_pivot = (
        labels_out.pivot_table(
            index="topic_label",
            columns="sentiment",
            values="comment_id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )

    for sentiment_name in ["positive", "neutral", "negative"]:
        if sentiment_name not in sentiment_pivot.columns:
            sentiment_pivot[sentiment_name] = 0

    sentiment_pivot["total"] = sentiment_pivot[["positive", "neutral", "negative"]].sum(axis=1)
    sentiment_pivot = sentiment_pivot.rename(columns={"topic_label": "business_area"})
    sentiment_pivot = sentiment_pivot[["business_area", "positive", "neutral", "negative", "total"]]
    sentiment_pivot = sentiment_pivot.sort_values("total", ascending=False)
    sentiment_pivot.to_csv(OUTPUT_SUMMARY, index=False)

    print(f"Saved topic-business labels to {OUTPUT_LABELS}")
    print(f"Saved business sentiment summary to {OUTPUT_SUMMARY}")
    print(f"Saved topic lookup table to {OUTPUT_TOPIC_LOOKUP}")
    print("\nTop business areas by total comments:")
    print(sentiment_pivot.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
