import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

INPUT = "data/cleaned_comments.csv"
TOPIC_OUT = "data/topic_results.csv"
TOPIC_INFO = "data/topic_info.csv"


def main():
    df = pd.read_csv(INPUT)
    docs = df['comment_text'].astype(str).tolist()

    print(f'Encoding {len(docs)} documents with SentenceTransformer...')
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = embed_model.encode(docs, show_progress_bar=True)

    print('Fitting BERTopic...')
    topic_model = BERTopic(language='english', nr_topics='auto')
    topics, probs = topic_model.fit_transform(docs, embeddings)

    df_out = df.copy()
    df_out['topic'] = topics
    # store the max probability per doc if available
    if probs is not None:
        topic_probs = []
        for p in probs:
            if p is None:
                topic_probs.append(None)
            elif isinstance(p, (list, tuple, np.ndarray)):
                try:
                    topic_probs.append(float(max(p)))
                except Exception:
                    topic_probs.append(None)
            else:
                # single float
                try:
                    topic_probs.append(float(p))
                except Exception:
                    topic_probs.append(None)

        df_out['topic_prob'] = topic_probs
    else:
        df_out['topic_prob'] = None

    df_out.to_csv(TOPIC_OUT, index=False)
    print(f'Saved topic assignments to {TOPIC_OUT}')

    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(TOPIC_INFO, index=False)
    print(f'Saved topic info to {TOPIC_INFO}')

    print('\nTop topics:')
    print(topic_info.head(20))


if __name__ == '__main__':
    main()
