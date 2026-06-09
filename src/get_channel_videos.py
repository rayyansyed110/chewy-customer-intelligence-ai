import os
import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")
youtube = build("youtube", "v3", developerKey=API_KEY)


def get_uploads_playlist_id(channel_id):
    request = youtube.channels().list(
        part="contentDetails",
        id=channel_id
    )
    response = request.execute()

    return response["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]


def get_all_playlist_videos(playlist_id, max_videos=500):
    videos = []
    next_page_token = None

    while len(videos) < max_videos:
        request = youtube.playlistItems().list(
            part="snippet",
            playlistId=playlist_id,
            maxResults=50,
            pageToken=next_page_token
        )
        response = request.execute()

        for item in response["items"]:
            snippet = item["snippet"]

            if "resourceId" in snippet and "videoId" in snippet["resourceId"]:
                videos.append({
                    "video_id": snippet["resourceId"]["videoId"],
                    "title": snippet["title"],
                    "published_at": snippet["publishedAt"],
                    "channel_title": snippet["channelTitle"]
                })

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    return videos[:max_videos]


if __name__ == "__main__":
    CHEWY_CHANNEL_ID = "UCpWl2nwLDQQI4TTa1kJgxrg"

    uploads_playlist_id = get_uploads_playlist_id(CHEWY_CHANNEL_ID)
    print("Uploads playlist:", uploads_playlist_id)

    videos = get_all_playlist_videos(uploads_playlist_id, max_videos=500)

    df = pd.DataFrame(videos)
    df.to_csv("data/chewy_videos.csv", index=False)

    print(f"Saved {len(df)} videos to data/chewy_videos.csv")
