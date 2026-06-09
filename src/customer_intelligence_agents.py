from __future__ import annotations

import pandas as pd


LABELS_PATH = "data/topic_business_labels.csv"
SENTIMENT_PATH = "data/business_sentiment_percentages.csv"
EMOTION_PATH = "data/business_emotion_summary.csv"
TOPIC_INFO_PATH = "data/topic_business_lookup.csv"

OUT_TOPIC_ANALYST = "data/agent_topic_analyst.txt"
OUT_SENTIMENT_ANALYST = "data/agent_sentiment_analyst.txt"
OUT_CUSTOMER_INSIGHT = "data/agent_customer_insight.txt"
OUT_BRAND_STRATEGIST = "data/agent_brand_strategist.txt"
OUT_REPORT = "reports/customer_intelligence_report.md"


def load_data():
    labels = pd.read_csv(LABELS_PATH)
    sentiment = pd.read_csv(SENTIMENT_PATH)
    emotion = pd.read_csv(EMOTION_PATH)
    topic_lookup = pd.read_csv(TOPIC_INFO_PATH)
    return labels, sentiment, emotion, topic_lookup


def format_pct(value: float) -> str:
    return f"{value:.1f}%"


def topic_analyst(topic_lookup: pd.DataFrame, labels: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    topic_counts = (
        labels.groupby("topic_label")
        .agg(comments=("comment_id", "count"), negative_rate=("sentiment", lambda s: (s == "negative").mean() * 100))
        .reset_index()
        .sort_values(["comments", "negative_rate"], ascending=[False, False])
    )

    top_topics = topic_lookup.sort_values("Count", ascending=False).head(8)

    lines = [
        "Topic Analyst",
        "",
        "Top customer discussion themes:",
    ]
    for _, row in top_topics.iterrows():
        topic_id = int(row["Topic"])
        business_label = row.get("business_label", "General Conversation")
        representation = str(row.get("Representation", ""))
        lines.append(f"- Topic {topic_id}: {business_label} | {representation}")

    lines.extend([
        "",
        "Largest business themes by comment volume:",
    ])
    for _, row in topic_counts.head(8).iterrows():
        lines.append(
            f"- {row['topic_label']}: {int(row['comments'])} comments, negative rate {format_pct(row['negative_rate'])}"
        )

    return "\n".join(lines), topic_counts


def sentiment_analyst(sentiment: pd.DataFrame) -> str:
    top = sentiment.copy().sort_values("total", ascending=False)
    total = int(top["total"].sum())
    overall_pos = int(top["positive"].sum())
    overall_neu = int(top["neutral"].sum())
    overall_neg = int(top["negative"].sum())

    lines = [
        "Sentiment Analyst",
        "",
        f"Overall: {total} business-labeled comments.",
        f"Positive: {overall_pos} ({format_pct(overall_pos / total * 100)})",
        f"Neutral: {overall_neu} ({format_pct(overall_neu / total * 100)})",
        f"Negative: {overall_neg} ({format_pct(overall_neg / total * 100)})",
        "",
        "Most negative business areas:",
    ]
    for _, row in top.sort_values("negative_rate_pct", ascending=False).head(5).iterrows():
        lines.append(
            f"- {row['business_area']}: {int(row['negative'])} negative comments ({format_pct(row['negative_rate_pct'])} negative rate)"
        )

    lines.append("")
    lines.append("Most positive business areas:")
    for _, row in top.sort_values("positive_pct", ascending=False).head(5).iterrows():
        lines.append(
            f"- {row['business_area']}: {int(row['positive'])} positive comments ({format_pct(row['positive_pct'])} positive share)"
        )

    return "\n".join(lines)


def customer_insight_agent(labels: pd.DataFrame) -> str:
    topic_sentiment = (
        labels.groupby("topic_label")
        .agg(
            comments=("comment_id", "count"),
            negative=("sentiment", lambda s: (s == "negative").sum()),
            positive=("sentiment", lambda s: (s == "positive").sum()),
            neutral=("sentiment", lambda s: (s == "neutral").sum()),
        )
        .reset_index()
    )
    topic_sentiment["negative_rate"] = topic_sentiment["negative"] / topic_sentiment["comments"] * 100
    topic_sentiment = topic_sentiment.sort_values(["negative_rate", "comments"], ascending=[False, False])

    emotion_counts = labels.groupby("emotion").size().sort_values(ascending=False)

    pain_points = topic_sentiment.head(4)[["topic_label", "negative_rate", "comments"]]
    praise_points = topic_sentiment.sort_values(["positive", "comments"], ascending=[False, False]).head(4)
    emerging = topic_sentiment[(topic_sentiment["comments"] >= 20) & (topic_sentiment["negative_rate"] >= 20)].head(5)

    lines = [
        "Customer Insight Agent",
        "",
        "Customer pain points:",
    ]
    for _, row in pain_points.iterrows():
        lines.append(
            f"- {row['topic_label']}: {row['comments']} comments, {format_pct(row['negative_rate'])} negative"
        )

    lines.append("")
    lines.append("Customer praise points:")
    for _, row in praise_points.iterrows():
        praise_rate = row["positive"] / row["comments"] * 100 if row["comments"] else 0
        lines.append(
            f"- {row['topic_label']}: {row['positive']} positive comments ({format_pct(praise_rate)} positive share)"
        )

    lines.append("")
    lines.append("Emerging concerns:")
    for _, row in emerging.iterrows():
        lines.append(
            f"- {row['topic_label']} is showing a {format_pct(row['negative_rate'])} negative rate across {int(row['comments'])} comments"
        )

    lines.append("")
    lines.append("Emotion mix:")
    for emotion_name in ["joy", "anger", "sadness", "love", "fear", "surprise", "neutral"]:
        if emotion_name in emotion_counts.index:
            lines.append(f"- {emotion_name}: {int(emotion_counts[emotion_name])}")

    return "\n".join(lines)


def brand_strategist(sentiment: pd.DataFrame, labels: pd.DataFrame) -> str:
    sentiment = sentiment.copy().sort_values("negative_rate_pct", ascending=False)
    top_negative = sentiment.head(3)
    top_positive = sentiment.sort_values("positive_pct", ascending=False).head(3)

    lines = [
        "Brand Strategist Agent",
        "",
        "Business recommendations:",
        "",
        "1. Improve setup and post-purchase guidance.",
        "Product Assembly & Setup is the strongest negative-rate area in this run. Add simpler instructions, short video walkthroughs, and better step-by-step onboarding to reduce friction after purchase.",
        "",
        "2. Reduce friction in support-heavy journeys.",
        "Customer Service & Help is a strong positive signal. Preserve that experience with faster routing, clearer self-service answers, and escalation paths for complicated cases.",
        "",
        "3. Strengthen product education for medication and setup categories.",
        "Pet Pharmacy & Medication and Pet Care Education both show elevated negative rates. Add clearer FAQs, dosage/instruction guidance, and short how-to media to reduce confusion.",
        "",
        "4. Protect high-affinity brand moments.",
        "Brand Advocacy is strong. Use these moments in campaigns, testimonials, and retention messaging.",
        "",
        "Top negative-rate areas to prioritize:",
    ]

    for _, row in top_negative.iterrows():
        lines.append(
            f"- {row['business_area']}: {format_pct(row['negative_rate_pct'])} negative rate"
        )

    lines.append("")
    lines.append("Top positive-share areas to amplify:")
    for _, row in top_positive.iterrows():
        lines.append(
            f"- {row['business_area']}: {format_pct(row['positive_pct'])} positive share"
        )

    return "\n".join(lines)


def main():
    labels, sentiment, emotion, topic_lookup = load_data()

    topic_text, topic_counts = topic_analyst(topic_lookup, labels)
    sentiment_text = sentiment_analyst(sentiment)
    insight_text = customer_insight_agent(labels)
    strategy_text = brand_strategist(sentiment, labels)

    for path, text in [
        (OUT_TOPIC_ANALYST, topic_text),
        (OUT_SENTIMENT_ANALYST, sentiment_text),
        (OUT_CUSTOMER_INSIGHT, insight_text),
        (OUT_BRAND_STRATEGIST, strategy_text),
    ]:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")

    report = "\n\n".join([topic_text, sentiment_text, insight_text, strategy_text])
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("# Chewy Customer Intelligence Report\n\n")
        f.write(report)
        f.write("\n")

    print(f"Saved agent outputs to {OUT_TOPIC_ANALYST}, {OUT_SENTIMENT_ANALYST}, {OUT_CUSTOMER_INSIGHT}, {OUT_BRAND_STRATEGIST}")
    print(f"Saved combined report to {OUT_REPORT}")
    print("\nTopic Analyst summary:")
    print(topic_text.splitlines()[:12])


if __name__ == "__main__":
    main()
