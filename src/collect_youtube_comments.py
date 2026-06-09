import os
import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")
youtube = build("youtube", "v3", developerKey=API_KEY)


def get_video_comments(video_id, max_comments=500):
    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        try:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=100,
                pageToken=next_page_token,
                textFormat="plainText"
            )
            response = request.execute()

        except HttpError as e:
            print(f"Could not collect comments for video {video_id}")
            print(e)
            break

        for item in response.get("items", []):
            comment = item["snippet"]["topLevelComment"]["snippet"]

            comments.append({
                "video_id": video_id,
                "comment_id": item["snippet"]["topLevelComment"]["id"],
                "comment_text": comment.get("textDisplay", ""),
                "author": comment.get("authorDisplayName", ""),
                "like_count": comment.get("likeCount", 0),
                "published_at": comment.get("publishedAt", ""),
                "updated_at": comment.get("updatedAt", "")
            })

            if len(comments) >= max_comments:
                break

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    return comments


if __name__ == "__main__":
    video_ids = [
        "VKYzaCeWnY4"
    ]

    all_comments = []

    for video_id in video_ids:
        print(f"Collecting comments for video: {video_id}")
        comments = get_video_comments(video_id, max_comments=500)
        all_comments.extend(comments)

    df = pd.DataFrame(all_comments)
    df.to_csv("data/raw_youtube_comments.csv", index=False)

    print(f"Saved {len(df)} comments to data/raw_youtube_comments.csv")