import pandas as pd
import os
from crewai import Agent, Crew, Task


df = pd.read_csv("data/topic_results.csv")

if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your_openai_key_here":
    raise ValueError("Set OPENAI_API_KEY in .env before running CrewAI agents.")

summary_data = df.head(200).to_string()

topic_agent = Agent(
    role="Topic Analyst",
    goal="Identify major customer discussion themes from Chewy YouTube comments.",
    backstory="You are an expert NLP analyst specializing in customer feedback.",
)

sentiment_agent = Agent(
    role="Sentiment Analyst",
    goal="Explain the emotional and sentiment patterns in customer comments.",
    backstory="You specialize in brand sentiment and customer emotion analysis.",
)

strategy_agent = Agent(
    role="Brand Strategist",
    goal="Turn customer insights into business recommendations for Chewy.",
    backstory="You advise ecommerce and pet retail companies on customer experience.",
)

topic_task = Task(
    description=f"Analyze the major discussion themes from this data:\n{summary_data}",
    agent=topic_agent,
    expected_output="A concise summary of the top customer discussion themes.",
)

sentiment_task = Task(
    description=f"Analyze the sentiment and emotion patterns from this data:\n{summary_data}",
    agent=sentiment_agent,
    expected_output="A summary of positive, neutral, and negative customer patterns.",
)

strategy_task = Task(
    description="Create business recommendations based on the topic and sentiment findings.",
    agent=strategy_agent,
    expected_output="Five actionable recommendations for Chewy.",
)

crew = Crew(
    agents=[topic_agent, sentiment_agent, strategy_agent],
    tasks=[topic_task, sentiment_task, strategy_task],
)

result = crew.kickoff()

with open("reports/crewai_agent_report.md", "w", encoding="utf-8") as f:
    f.write(str(result))

print("Saved CrewAI report.")