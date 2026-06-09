import pandas as pd


df = pd.read_csv("data/chewy_all_comments.csv")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSample Comments:")
print(df["comment_text"].sample(10).tolist())
