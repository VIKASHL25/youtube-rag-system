from langchain_core.documents import Document
from langchain_community.document_loaders import WebBaseLoader
from youtube_transcript_api import YouTubeTranscriptApi
import re

def _extract_video_id(url: str) -> str:
    match=re.search(r"(?:v=|youtu\.be/)([^&]+)", url)
    if not match:
        raise ValueError("Invalid YouTube URL")
    return match.group(1)

def load_content(url: str):
    if "youtube.com" in url or "youtu.be" in url:
        video_id=_extract_video_id(url)
    
        transcript_list=YouTubeTranscriptApi.list_transcripts(video_id)
        transcript=transcript_list.find_transcript(["en"]).fetch()

        text=" ".join(item["text"] for item in transcript)

        return [
            Document(
                page_content=text,
                metadata={"source": url, "type": "youtube"}
            )
        ]
    else:
        loader=WebBaseLoader(url)
        return loader.load()
