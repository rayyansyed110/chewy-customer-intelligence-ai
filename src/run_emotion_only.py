import pandas as pd
from transformers import pipeline

INPUT_PATH = "data/cleaned_comments.csv"
EMOTION_OUT = "data/emotion_results.csv"


def run_emotion_stream(texts, batch_size=8, out_path=EMOTION_OUT):
    try:
        emotion_pipe = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            return_all_scores=False
        )
    except Exception:
        # fallback to a smaller emotion model
        emotion_pipe = pipeline(
            "text-classification",
            model="bhadresh-savani/bert-base-uncased-emotion",
            return_all_scores=False
        )

    first_write = True
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        out = emotion_pipe(batch, truncation=True, max_length=512)
        batch_results = []
        for o in out:
            batch_results.append({"emotion": o.get("label"), "emotion_score": float(o.get("score", 0.0))})

        # write incremental results
        df_batch = pd.DataFrame(batch_results)
        # compose with corresponding comment ids and text
        # parent df will be read by caller; here we only write emotion columns and rely on caller to merge
        if first_write:
            df_batch.to_csv(out_path, index=False, mode="w")
            first_write = False
        else:
            df_batch.to_csv(out_path, index=False, mode="a", header=False)

    return True


def main():
    df = pd.read_csv(INPUT_PATH)
    texts = df["comment_text"].astype(str).tolist()

    print("Running emotion detection (streaming)...")
    # stream emotion predictions to disk and then merge with comment ids
    run_emotion_stream(texts, batch_size=8, out_path=EMOTION_OUT)

    # merge emotion file with comment ids and text
    emo_df = pd.read_csv(EMOTION_OUT)
    out_emo = pd.concat([df.reset_index(drop=True)[["comment_id", "comment_text"]], emo_df], axis=1)
    out_emo.to_csv(EMOTION_OUT, index=False)
    print(f"Saved emotion results to {EMOTION_OUT}")


if __name__ == "__main__":
    main()
