import os
from pathlib import Path
from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

api_key = os.getenv("YOUTUBE_API_KEY")

youtube = build("youtube", "v3", developerKey=api_key)

request = youtube.search().list(
    part="snippet",
    q="Chewy",
    type="video",
    maxResults=5
)

response = request.execute()

printed = 0

for item in response["items"]:
    video_id = item.get("id", {}).get("videoId")
    if not video_id:
        continue

    print(item["snippet"]["title"])
    print(video_id)
    print()

    printed += 1
    if printed == 5:
        break