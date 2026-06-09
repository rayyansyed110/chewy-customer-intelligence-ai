import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path


st.set_page_config(
    page_title="Chewy Customer Intelligence AI",
    page_icon="🐾",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

st.title("🐾 Chewy Customer Intelligence AI Dashboard")
st.write("YouTube comment analysis using Hugging Face, BERTopic, emotion detection, and agentic AI.")


@st.cache_data
def load_data():
    dashboard_path = DATA_DIR / "dashboard_ready_comments.csv"
    if dashboard_path.exists():
        return pd.read_csv(dashboard_path)
    return pd.read_csv(DATA_DIR / "topic_results.csv")


df = load_data()

st.subheader("Dataset Overview")
col1, col2, col3 = st.columns(3)

col1.metric("Total Comments", len(df))
col2.metric("Unique Topics", df["topic_id"].nunique() if "topic_id" in df.columns else df["topic"].nunique() if "topic" in df.columns else "N/A")
col3.metric("Videos Analyzed", df["video_id"].nunique() if "video_id" in df.columns else "N/A")

st.divider()

st.subheader("Topic Distribution")
topic_col = "topic_id" if "topic_id" in df.columns else "topic" if "topic" in df.columns else None
if topic_col:
    topic_counts = df[topic_col].value_counts().reset_index()
    topic_counts.columns = [topic_col, "count"]

    fig = px.bar(
        topic_counts.head(15),
        x=topic_col,
        y="count",
        title="Top 15 BERTopic Clusters",
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Sentiment Analysis")
if "sentiment" in df.columns:
    sentiment_counts = df["sentiment"].value_counts().reset_index()
    sentiment_counts.columns = ["sentiment", "count"]

    fig_sentiment = px.pie(
        sentiment_counts,
        names="sentiment",
        values="count",
        title="Overall Sentiment Distribution",
    )
    st.plotly_chart(fig_sentiment, use_container_width=True)

st.divider()

st.subheader("Emotion Analysis")
if "emotion" in df.columns:
    emotion_counts = df["emotion"].value_counts().reset_index()
    emotion_counts.columns = ["emotion", "count"]

    fig_emotion = px.bar(
        emotion_counts,
        x="emotion",
        y="count",
        title="Customer Emotion Distribution",
    )
    st.plotly_chart(fig_emotion, use_container_width=True)

st.divider()

st.subheader("Sample Comments")
comment_col = "comment" if "comment" in df.columns else "comment_text" if "comment_text" in df.columns else None
if comment_col:
    st.dataframe(df[[comment_col]].head(25), use_container_width=True)

st.divider()
st.subheader("AI-Generated Customer Intelligence Report")

report_path = REPORT_DIR / "llm_customer_insights.md"

if report_path.exists():
    report_text = report_path.read_text(encoding="utf-8")
    st.markdown(report_text)
else:
    st.warning("Run src/generate_llm_insights.py first.")