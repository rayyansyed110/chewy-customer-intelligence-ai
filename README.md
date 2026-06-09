# 🐾 AI-Powered Customer Intelligence Platform for Chewy

An end-to-end customer intelligence pipeline that transforms Chewy YouTube comments into executive-ready insights using NLP, Hugging Face transformers, BERTopic, emotion detection, Gemini, and agentic AI workflows.

[Live Demo](https://chewy-customer-intelligence-ai-tbgkshzffhxgvh7vietnsu.streamlit.app/)

## Overview

Customer feedback is scattered across public social channels and is difficult to review manually at scale.

This project turns thousands of unstructured YouTube comments into a structured business intelligence system that helps teams identify customer pain points, praise drivers, emotional patterns, and product opportunities.

## Problem

Companies receive large volumes of feedback across social platforms.

Manual review is slow, inconsistent, and rarely surfaces emerging themes early enough for action.

This project answers:

- What are customers talking about most?
- Which topics generate positive or negative sentiment?
- What emotions are customers expressing?
- What should the business do next?

## Data

- **Source:** YouTube Data API v3
- **Collection:** Public comments from Chewy YouTube videos
- **Size:** 4,439+ cleaned customer comments
- **Coverage:** 356 Chewy videos analyzed
- **Artifacts:** CSV outputs in [data/](data/) and reports in [reports/](reports/)

## AI Methods

### 1. Data Collection

Comments were collected from Chewy YouTube content and stored with:

- Video ID
- Video title
- Comment text
- Author
- Like count
- Timestamp

### 2. Data Cleaning

Preprocessing included:

- Duplicate removal
- Missing value handling
- URL removal
- Text normalization
- Language filtering
- Noise reduction

### 3. Sentiment Analysis

Hugging Face transformer models classified each comment as:

- Positive
- Neutral
- Negative

### 4. Emotion Detection

Transformer-based emotion models detected:

- Joy
- Love
- Anger
- Fear
- Sadness
- Surprise

### 5. Topic Modeling

BERTopic discovered discussion themes automatically and generated 34 customer topic clusters.

Examples:

- Product Setup
- Customer Service
- Pet Pharmacy
- Pet Care Education
- Brand Advocacy

### 6. Business Topic Mapping

Technical topics were translated into executive-friendly business categories such as:

- Product Setup
- Pet Pharmacy & Medication
- Customer Service & Help
- Pet Care Education
- Brand Advocacy

### 7. Agentic AI Layer

Multi-agent workflows generated summaries and recommendations:

- Topic Analyst
- Sentiment Analyst
- Customer Insight Agent
- Brand Strategist Agent

## Results

- **4,439** cleaned comments analyzed
- **34** topic clusters discovered
- **53.8%** positive sentiment share
- **19.5%** negative sentiment share
- Strong recurring themes around product setup, pet pharmacy, customer service, pet care education, and brand advocacy

## Business Impact

The pipeline surfaces practical actions for Chewy teams:

- Improve setup and onboarding content
- Strengthen product education for medication and care topics
- Preserve high-performing customer service experiences
- Amplify brand advocacy moments in marketing
- Prioritize negative-rate areas for operational fixes

## Dashboard

The Streamlit dashboard visualizes:

- Sentiment distribution
- Emotion distribution
- Topic distribution
- Sample customer comments
- AI-generated report output

**Live app:** [Open the Streamlit dashboard](https://chewy-customer-intelligence-ai-tbgkshzffhxgvh7vietnsu.streamlit.app/)

## Screenshots

| Dashboard Home | Sentiment Chart |
|---|---|
| ![Dashboard Home](assets/dashboard_home.png) | ![Sentiment Chart](assets/sentiment.png) |

| Emotion Chart | Topic Chart |
|---|---|
| ![Emotion Chart](assets/emotions.png) | ![Topic Chart](assets/topics.png) |

| Final AI Report | |
|---|---|
| ![AI Report](assets/ai_report.png) | |

## Repository Structure

```text
chewy-customer-intelligence-ai/
├── assets/
│   ├── dashboard_home.png
│   ├── sentiment.png
│   ├── emotions.png
│   ├── topics.png
│   └── ai_report.png
├── dashboard/
│   └── app.py
├── data/
│   ├── cleaned_comments.csv
│   ├── sentiment_results.csv
│   ├── emotion_results.csv
│   ├── topic_results.csv
│   └── topic_info.csv
├── reports/
│   ├── customer_intelligence_report.md
│   ├── llm_customer_insights.md
│   └── crewai_gemini_customer_report.md
├── src/
│   ├── collect_all_comments.py
│   ├── clean_comments.py
│   ├── sentiment_emotion.py
│   ├── run_emotion_only.py
│   ├── topic_modeling.py
│   ├── map_business_topics.py
│   ├── customer_intelligence_agents.py
│   ├── crewai_customer_agents.py
│   └── generate_llm_insights.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technology Stack

- **Programming:** Python
- **Data:** Pandas, NumPy
- **NLP & AI:** Hugging Face Transformers, BERTopic, Sentence Transformers, Gemini
- **Agentic AI:** CrewAI
- **Visualization:** Plotly, Streamlit
- **API:** YouTube Data API v3

## Future Improvements

- Compare Chewy against Petco and PetSmart
- Deploy the dashboard publicly
- Add Retrieval-Augmented Generation (RAG)
- Add real-time comment monitoring
- Create automated executive reporting

## Author

**Syed Rayyan Ahmed**

Computer Science Student | Queens College (CUNY)

Interests:

- Artificial Intelligence
- Natural Language Processing
- Agentic AI
- Data Science
- Customer Analytics

## Quick Start

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Deploy The Dashboard

You can deploy the full dashboard from GitHub using Streamlit Community Cloud.

### Option 1: Run the dashboard directly

- Connect your GitHub repository to Streamlit Cloud.
- Set the app file path to `dashboard/app.py`.
- Add your secrets or API keys in the Streamlit Cloud settings.

### Option 2: Use the root launcher

- Run `streamlit run streamlit_app.py` locally.
- Use `streamlit_app.py` as the main entrypoint in deployment if you prefer a top-level file.

### Recommended deployment files

- `dashboard/app.py`
- `requirements.txt`
- `.gitignore`
- `assets/`
- `reports/`

`requirements.txt` is intentionally kept small so Streamlit Cloud only installs the packages needed to run the dashboard.

### What to include in GitHub

- The complete dashboard source code
- The generated reports and screenshots
- The README instructions
- Dependency list in `requirements.txt`

### What to keep out of GitHub

- `.env`
- API keys
- `venv/`
- Temporary cache files

## How To Use

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies with `pip install -r requirements.txt`.
4. Add your API keys to `.env`.
5. Run the data pipeline scripts in `src/`.
6. Open the dashboard with `streamlit run dashboard/app.py`.

## Upload To GitHub

```bash
git init
git add .
git commit -m "Initial portfolio release"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

## Notes

- The repo includes reusable runner files that match the portfolio structure you requested.
- The dashboard automatically renders the AI-generated report from `reports/llm_customer_insights.md`.
