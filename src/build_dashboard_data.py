import pandas as pd

LABELS_PATH = "data/topic_business_labels.csv"
OUT_COMMENTS = "data/dashboard_ready_comments.csv"
OUT_SENTIMENT = "data/business_sentiment_percentages.csv"
OUT_EMOTION = "data/business_emotion_summary.csv"
OUT_OVERALL = "data/business_overview.csv"


def add_percentages(count_df, count_columns, prefix):
    out = count_df.copy()
    out["total"] = out[count_columns].sum(axis=1)
    for col in count_columns:
        out[f"{prefix}{col}_pct"] = out[col] / out["total"].where(out["total"] != 0, pd.NA) * 100
    return out


def main():
    df = pd.read_csv(LABELS_PATH)

    # Dashboard-ready comment grain
    comment_cols = [
        "comment_id",
        "comment",
        "video_id",
        "video_title",
        "topic_id",
        "topic_label",
        "sentiment",
        "emotion",
        "sentiment_score",
        "emotion_score",
        "topic_prob",
    ]
    comment_cols = [c for c in comment_cols if c in df.columns]
    dashboard_comments = df[comment_cols].copy()
    dashboard_comments.to_csv(OUT_COMMENTS, index=False)

    # Business area sentiment summary with percentages
    sentiment_counts = (
        df.pivot_table(
            index="topic_label",
            columns="sentiment",
            values="comment_id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
        .rename(columns={"topic_label": "business_area"})
    )

    for col in ["positive", "neutral", "negative"]:
        if col not in sentiment_counts.columns:
            sentiment_counts[col] = 0

    sentiment_summary = add_percentages(sentiment_counts, ["positive", "neutral", "negative"], "")
    sentiment_summary["negative_rate_pct"] = sentiment_summary["negative"] / sentiment_summary["total"].where(sentiment_summary["total"] != 0, pd.NA) * 100
    sentiment_summary = sentiment_summary[
        [
            "business_area",
            "positive",
            "neutral",
            "negative",
            "total",
            "positive_pct",
            "neutral_pct",
            "negative_pct",
            "negative_rate_pct",
        ]
    ].sort_values("total", ascending=False)
    sentiment_summary.to_csv(OUT_SENTIMENT, index=False)

    # Business area emotion summary with percentages
    emotion_counts = (
        df.pivot_table(
            index="topic_label",
            columns="emotion",
            values="comment_id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
        .rename(columns={"topic_label": "business_area"})
    )

    # normalize common emotion columns for consistent dashboards
    expected_emotions = ["joy", "anger", "sadness", "love", "fear", "surprise", "neutral"]
    for col in expected_emotions:
        if col not in emotion_counts.columns:
            emotion_counts[col] = 0

    emotion_counts["total"] = emotion_counts[expected_emotions].sum(axis=1)
    for col in expected_emotions:
        emotion_counts[f"{col}_pct"] = emotion_counts[col] / emotion_counts["total"].where(emotion_counts["total"] != 0, pd.NA) * 100

    emotion_summary = emotion_counts[["business_area", *expected_emotions, "total", *[f"{c}_pct" for c in expected_emotions]]].sort_values("total", ascending=False)
    emotion_summary.to_csv(OUT_EMOTION, index=False)

    # Compact overview table for executive use
    overview = sentiment_summary[["business_area", "total", "negative_rate_pct"]].copy()
    overview = overview.sort_values(["negative_rate_pct", "total"], ascending=[False, False])
    overview.to_csv(OUT_OVERALL, index=False)

    print(f"Saved dashboard comments to {OUT_COMMENTS}")
    print(f"Saved sentiment percentages to {OUT_SENTIMENT}")
    print(f"Saved emotion summary to {OUT_EMOTION}")
    print(f"Saved overview to {OUT_OVERALL}")
    print("\nTop negative-rate business areas:")
    print(overview.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
