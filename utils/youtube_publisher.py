"""
youtube_publisher.py
====================
YouTube Data API v3 publisher for videos, chapters, and multi-language captions.

Features:
- Resumable chunked upload for large video files.
- Automatically inserts generated chapters and tags into description.
- Uploads multilingual subtitle captions (.srt) for each target language.
- Fallback packaging: If Google credentials are not yet configured, creates
  a complete `youtube_package.json` manifest with instructions so execution
  never fails unexpectedly.
- Integrates with MinIO storage and Langfuse observability.
"""

import os
import re
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from utils.integrations import observe, set_span_output, upload_file_to_minio

logger = logging.getLogger(__name__)

# YouTube API scopes
YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.force-ssl"]
YOUTUBE_API_SERVICE_NAME = "youtube"
YOUTUBE_API_VERSION = "v3"


class YouTubePublisher:
    def __init__(
        self,
        client_secrets_file: Optional[str] = None,
        token_file: Optional[str] = None,
    ):
        """
        :param client_secrets_file: Path to Google OAuth2 client_secrets.json file.
        :param token_file: Path to stored OAuth2 user credentials (token.json).
        """
        project_root = Path(__file__).resolve().parent.parent
        self.client_secrets_file = client_secrets_file or os.getenv(
            "YOUTUBE_CLIENT_SECRETS_FILE", str(project_root / "client_secrets.json")
        )
        self.token_file = token_file or os.getenv(
            "YOUTUBE_TOKEN_FILE", str(project_root / "token.json")
        )

    def get_authenticated_service(self):
        """
        Authenticate with YouTube Data API v3.
        Returns the Resource service or None if credentials are missing.
        """
        try:
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from google.auth.transport.requests import Request
            from googleapiclient.discovery import build

            creds = None
            if os.path.exists(self.token_file):
                creds = Credentials.from_authorized_user_file(self.token_file, YOUTUBE_UPLOAD_SCOPE)

            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                elif os.path.exists(self.client_secrets_file):
                    flow = InstalledAppFlow.from_client_secrets_file(self.client_secrets_file, YOUTUBE_UPLOAD_SCOPE)
                    creds = flow.run_local_server(port=0)
                else:
                    logger.info("No YouTube client_secrets.json found; running in manifest packaging mode.")
                    return None

                with open(self.token_file, "w") as token:
                    token.write(creds.to_json())

            return build(YOUTUBE_API_SERVICE_NAME, YOUTUBE_API_VERSION, credentials=creds)

        except ImportError:
            logger.info("google-api-python-client not installed; running in manifest packaging mode.")
            return None
        except Exception as e:
            logger.warning(f"YouTube authentication failed: {e}; falling back to manifest packaging mode.")
            return None

    def upload_video_resumable(
        self,
        youtube_service,
        video_path: str,
        title: str,
        description: str,
        tags: List[str],
        privacy_status: str = "unlisted",
        category_id: str = "25",  # 25 = News & Politics
    ) -> Optional[str]:
        """
        Performs a chunked resumable upload to YouTube. Returns the video ID.
        """
        from googleapiclient.http import MediaFileUpload

        body = {
            "snippet": {
                "title": title[:100],  # YouTube title limit 100 chars
                "description": description[:5000],  # Limit 5000 chars
                "tags": tags,
                "categoryId": category_id,
            },
            "status": {
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
            },
        }

        media = MediaFileUpload(
            video_path,
            chunksize=5 * 1024 * 1024,
            resumable=True,
            mimetype="video/*",
        )

        request = youtube_service.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        logger.info(f"Uploading '{Path(video_path).name}' to YouTube ({privacy_status})...")
        response = None
        while response is None:
            status, response = request.next_chunk()
            if status:
                logger.info(f"Upload progress: {int(status.progress() * 100)}%")

        video_id = response.get("id")
        logger.info(f"Video uploaded successfully! Video ID: {video_id}")
        return video_id

    def upload_captions(
        self,
        youtube_service,
        video_id: str,
        srt_files: Dict[str, str],
    ) -> Dict[str, str]:
        """
        Uploads multilingual SRT subtitle files to the uploaded YouTube video.
        """
        from googleapiclient.http import MediaFileUpload

        uploaded_captions: Dict[str, str] = {}
        for lang_code, srt_path in srt_files.items():
            if not os.path.exists(srt_path):
                continue
            try:
                body = {
                    "snippet": {
                        "videoId": video_id,
                        "language": lang_code,
                        "name": f"{lang_code.upper()} Subtitles",
                        "isDraft": False,
                    }
                }
                media = MediaFileUpload(srt_path, mimetype="text/plain")
                request = youtube_service.captions().insert(
                    part="snippet",
                    body=body,
                    media_body=media,
                )
                res = request.execute()
                uploaded_captions[lang_code] = res.get("id", "uploaded")
                logger.info(f"Uploaded {lang_code} captions for video {video_id}")
            except Exception as e:
                logger.warning(f"Failed to upload {lang_code} captions: {e}")

        return uploaded_captions

    def publish(
        self,
        video_path: str,
        title: str,
        description: str,
        chapters_text: Optional[str] = None,
        tags: Optional[List[str]] = None,
        srt_files: Optional[Dict[str, str]] = None,
        privacy_status: str = "unlisted",
        output_dir: str = "output",
    ) -> Dict[str, Any]:
        """
        Publishes the video to YouTube (or generates the deployment manifest).
        """
        video_path = os.path.abspath(video_path)
        base_name = re.sub(r'_clean$', '', Path(video_path).stem)
        target_dir = os.path.join(output_dir, base_name)
        os.makedirs(target_dir, exist_ok=True)

        full_description = description.strip()
        if chapters_text:
            full_description += f"\n\nChapters:\n{chapters_text.strip()}"

        tags = tags or ["Parliament", "Lok Sabha", "Rajya Sabha", "News", "Translation"]
        srt_files = srt_files or {}

        with observe(
            "stage.youtube_publisher",
            input={"title": title, "video_path": video_path},
            metadata={
                "stage": 4,
                "stage_name": "youtube",
                "privacy_status": privacy_status,
                "has_credentials": self.client_secrets_file is not None,
                "subtitle_languages": list(srt_files.keys()),
            },
            tags=["stage-4", "youtube", "publish"],
            span_kind="TOOL",
        ) as span:
            service = self.get_authenticated_service()

            if service is not None:
                try:
                    video_id = self.upload_video_resumable(
                        service,
                        video_path=video_path,
                        title=title,
                        description=full_description,
                        tags=tags,
                        privacy_status=privacy_status,
                    )
                    youtube_url = f"https://www.youtube.com/watch?v={video_id}"
                    caption_results = self.upload_captions(service, video_id, srt_files)

                    result = {
                        "status": "PUBLISHED",
                        "video_id": video_id,
                        "youtube_url": youtube_url,
                        "privacy": privacy_status,
                        "captions": caption_results,
                    }
                    set_span_output(span, result)
                    return result
                except Exception as e:
                    logger.error(f"YouTube publishing error: {e}. Falling back to package manifest.")

            # Fallback: Generate full offline manifest package
            package_manifest = {
                "status": "PACKAGED_READY_FOR_UPLOAD",
                "title": title,
                "description": full_description,
                "tags": tags,
                "privacy": privacy_status,
                "video_file": video_path,
                "subtitle_files": srt_files,
                "note": "To enable auto-upload, place Google OAuth2 'client_secrets.json' in project root."
            }

            manifest_path = os.path.join(target_dir, "youtube_package.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(package_manifest, f, indent=2, ensure_ascii=False)

            minio_pkg_key = f"{base_name}/youtube_package.json"
            upload_file_to_minio(manifest_path, minio_pkg_key)

            result = {
                "status": "PACKAGED",
                "manifest_path": manifest_path,
                "minio_pkg_key": minio_pkg_key,
                "title": title,
                "description": full_description,
            }
            set_span_output(span, result)
            return result

