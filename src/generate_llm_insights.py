import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Set GEMINI_API_KEY in .env before running this script.")

client = genai.Client(api_key=api_key)

topic_path = DATA_DIR / "dashboard_ready_comments.csv"
if topic_path.exists():
    df = pd.read_csv(topic_path)
else:
    df = pd.read_csv(DATA_DIR / "topic_results.csv")

comment_col = "comment_text" if "comment_text" in df.columns else "comment" if "comment" in df.columns else None
if not comment_col:
    raise ValueError("No comment text column found in the data files.")

sample_comments = (
    df[comment_col]
    .dropna()
    .sample(min(100, len(df)), random_state=42)
    .astype(str)
    .tolist()
)

prompt = f"""
You are a customer intelligence analyst.

Analyze these Chewy YouTube customer comments and produce:

1. Executive summary
2. Top customer praise points
3. Top customer pain points
4. Business recommendations
5. Marketing opportunities
6. Product or service improvement ideas

Comments:
{sample_comments}
"""

model_candidates = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]
response = None
last_error = None

for model_name in model_candidates:
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction="You are an expert customer insights and brand strategy analyst.",
                temperature=0.3,
            ),
        )
        break
    except Exception as exc:
        last_error = exc

if response is None:
    raise RuntimeError(f"Gemini generation failed: {last_error}")

output = (response.text or "").strip()

(REPORT_DIR / "llm_customer_insights.md").write_text(output, encoding="utf-8")

print("Saved LLM insights to reports/llm_customer_insights.md")