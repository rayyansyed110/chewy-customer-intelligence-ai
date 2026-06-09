import os
import pandas as pd
from transformers import pipeline

INPUT_PATH = "data/cleaned_comments.csv"
SENTIMENT_OUT = "data/sentiment_results.csv"
EMOTION_OUT = "data/emotion_results.csv"


def run_sentiment(texts, batch_size=32):
    # Cardiffnlp labels: LABEL_0 -> Negative, LABEL_1 -> Neutral, LABEL_2 -> Positive
    label_map = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}
    # Try the Cardiffnlp model first; on failure fall back to a robust SST-2 model
    try:
        sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest"
        )
        use_label_map = True
    except Exception:
        sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        use_label_map = False

    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            out = sentiment_pipe(batch, truncation=True, max_length=512)
        except Exception:
            # Fallback: initialize a safer model and retry for this batch
            sentiment_pipe = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english"
            )
            use_label_map = False
            out = sentiment_pipe(batch, truncation=True, max_length=512)

        for o in out:
            label = o.get("label")
            score = float(o.get("score", 0.0))
            if use_label_map:
                human = label_map.get(label, label)
            else:
                # distilbert returns POSITIVE/NEGATIVE
                human = "Positive" if label.upper().startswith("POS") else "Negative"
            results.append({"sentiment": human, "sentiment_score": score})

    return results


def run_emotion(texts, batch_size=32):
    emotion_pipe = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        return_all_scores=False
    )

    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            out = emotion_pipe(batch, truncation=True, max_length=512)
        except Exception:
            # retry with truncation enforced explicitly
            out = emotion_pipe(batch, truncation=True, max_length=512)
        for o in out:
            label = o.get("label")
            score = float(o.get("score", 0.0))
            results.append({"emotion": label, "emotion_score": score})

    return results


def main():
    df = pd.read_csv(INPUT_PATH)
    texts = df["comment_text"].astype(str).tolist()

    print("Running sentiment analysis...")
    sent = run_sentiment(texts)
    sent_df = pd.DataFrame(sent)
    out_sent = pd.concat([df.reset_index(drop=True)[["comment_id", "comment_text"]], sent_df], axis=1)
    out_sent.to_csv(SENTIMENT_OUT, index=False)
    print(f"Saved sentiment results to {SENTIMENT_OUT}")

    print("Running emotion detection...")
    emo = run_emotion(texts)
    emo_df = pd.DataFrame(emo)
    out_emo = pd.concat([df.reset_index(drop=True)[["comment_id", "comment_text"]], emo_df], axis=1)
    out_emo.to_csv(EMOTION_OUT, index=False)
    print(f"Saved emotion results to {EMOTION_OUT}")


if __name__ == "__main__":
    main()
