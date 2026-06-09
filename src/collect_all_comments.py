import os
import time
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")
youtube = build("youtube", "v3", developerKey=API_KEY)


def get_video_comments(video_id, video_title, max_comments=300):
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
            print(f"Skipping video {video_id}: {e}")
            break

        for item in response.get("items", []):
            comment = item["snippet"]["topLevelComment"]["snippet"]

            comments.append({
                "video_id": video_id,
                "video_title": video_title,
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

        time.sleep(0.1)

    return comments


if __name__ == "__main__":
    videos_df = pd.read_csv("data/chewy_videos.csv")

    all_comments = []

    for _, row in tqdm(videos_df.iterrows(), total=len(videos_df)):
        video_id = row["video_id"]
        video_title = row["title"]

        comments = get_video_comments(
            video_id=video_id,
            video_title=video_title,
            max_comments=300
        )

        all_comments.extend(comments)

    comments_df = pd.DataFrame(all_comments)
    comments_df.to_csv("data/chewy_all_comments.csv", index=False)

    print(f"Saved {len(comments_df)} comments to data/chewy_all_comments.csv")