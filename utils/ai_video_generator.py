"""
ai_video_generator.py
=====================
Orchestrates AI image and video generation (Image-to-Video / Text-to-Video)
using cloud GPU providers (Google Gemini / Veo, Hugging Face / Gradio Spaces, or Colab),
integrated with Langfuse prompt management, multimodal tracing, and MinIO storage.

Features:
- Supports multiple cloud backends:
  * 'google': Google GenAI API (Gemini, Imagen 3, Nano Banana, Google Veo).
  * 'gradio' / 'huggingface': Hugging Face Spaces (Wan 2.1, LTX-Video, CogVideoX via gradio_client).
  * 'colab' / 'custom': Remote custom endpoint (e.g., ComfyUI / FastAPI running on Colab).
- Seamless Langfuse integration:
  * Pulls versioned prompts from Langfuse via get_managed_prompt.
  * Logs execution spans with input prompt, image thumbnail/data URI, model metadata, and generation latency.
  * Records generated video output URLs / traces to Langfuse.
- MinIO integration:
  * Automatically uploads generated images and videos to MinIO object storage.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import time
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Optional, Union

from utils.integrations import (
    get_managed_prompt,
    observe,
    set_span_output,
    upload_file_to_minio,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "ai_videos"


class AIVideoGenerator:
    """Cloud AI Image and Video Generator with Langfuse tracing and MinIO storage."""

    def __init__(
        self,
        provider: str = "google",
        model: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        api_key: Optional[str] = None,
        hf_token: Optional[str] = None,
        custom_endpoint: Optional[str] = None,
    ) -> None:
        """
        Initialize the generator.

        :param provider: Backend provider ('google', 'gradio' / 'huggingface', or 'colab').
        :param model: Model identifier:
                      - Google image: 'imagen-3.0-generate-002'
                      - Google video: 'veo-2.0-generate-001'
                      - Gradio/HF Space: 'Wan-AI/Wan2.1' or 'Lightricks/LTX-Video'
        :param output_dir: Local directory to save generated images and video files.
        :param api_key: API key for the chosen provider (defaults to env variables).
        :param hf_token: Hugging Face access token (if using private HF spaces).
        :param custom_endpoint: URL for Colab or custom ComfyUI FastAPI server.
        """
        self.provider = provider.lower().strip()
        self.model = model
        self.output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.hf_token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        self.custom_endpoint = custom_endpoint or os.getenv("COLAB_AI_ENDPOINT")

    # -------------------------------------------------------------------------
    # Prompt Management (Langfuse Integration)
    # -------------------------------------------------------------------------
    def get_prompt(
        self,
        prompt_name: Optional[str] = None,
        fallback_prompt: str = "",
        label: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """
        Retrieve a versioned prompt from Langfuse, or format a local fallback prompt.

        :param prompt_name: The name of the managed prompt in Langfuse.
        :param fallback_prompt: Template string to use if Langfuse prompt is unavailable.
        :param label: Target label in Langfuse (e.g. 'production', 'staging').
        :param kwargs: Template variable replacements (e.g., subject="lion", motion="pan").
        :return: Compiled prompt string.
        """
        if prompt_name:
            try:
                managed = get_managed_prompt(prompt_name, label=label)
                if managed:
                    if hasattr(managed, "compile"):
                        return str(managed.compile(**kwargs))
                    if hasattr(managed, "prompt"):
                        return str(managed.prompt).format(**kwargs)
            except Exception as exc:
                logger.warning(
                    "Could not fetch Langfuse prompt '%s' (%s). Using fallback prompt.",
                    prompt_name,
                    exc,
                )

        if fallback_prompt:
            try:
                return fallback_prompt.format(**kwargs)
            except KeyError:
                return fallback_prompt

        return ""

    # -------------------------------------------------------------------------
    # Image Generation (Text-to-Image / Starting Frame)
    # -------------------------------------------------------------------------
    def generate_image(
        self,
        prompt: str,
        output_filename: Optional[str] = None,
        aspect_ratio: str = "16:9",
        **kwargs: Any,
    ) -> Path:
        """
        Generate a photorealistic starting frame from a text prompt.

        :param prompt: Text prompt describing the image.
        :param output_filename: Target filename (e.g. 'first_frame.jpg').
        :param aspect_ratio: Aspect ratio ('16:9', '1:1', '9:16').
        :return: Path to the generated image file.
        """
        image_model = self.model or "imagen-3.0-generate-002"
        timestamp = int(time.time())
        dest_path = self.output_dir / (output_filename or f"img_{timestamp}.jpg")

        with observe(
            name="ai.image.generate",
            input={"prompt": prompt, "aspect_ratio": aspect_ratio},
            metadata={"provider": self.provider, "model": image_model},
            tags=["ai-image", "starting-frame", self.provider],
        ) as span:
            if self.provider == "google":
                self._generate_image_google(prompt, dest_path, aspect_ratio=aspect_ratio, **kwargs)
            elif self.provider in {"gradio", "huggingface"}:
                self._generate_image_gradio(prompt, dest_path, **kwargs)
            else:
                raise ValueError(f"Image generation not implemented for provider '{self.provider}'")

            # MinIO upload
            minio_key = f"ai_images/{dest_path.name}"
            uploaded = upload_file_to_minio(dest_path, minio_key)

            set_span_output(
                span,
                {
                    "output_path": str(dest_path),
                    "minio_key": minio_key if uploaded else None,
                    "uploaded_to_minio": uploaded,
                },
            )

        logger.info("Generated image saved to: %s", dest_path)
        return dest_path

    # -------------------------------------------------------------------------
    # Video Generation (Image-to-Video / Text-to-Video)
    # -------------------------------------------------------------------------
    def generate_video(
        self,
        prompt: str,
        image_path: Optional[Union[str, Path]] = None,
        output_filename: Optional[str] = None,
        duration_sec: int = 5,
        **kwargs: Any,
    ) -> Path:
        """
        Generate a video clip from an image + motion prompt (Image-to-Video).
        If image_path is None, falls back to Text-to-Video if supported.

        :param prompt: Motion and camera description prompt.
        :param image_path: Path to the starting image / first frame.
        :param output_filename: Target video filename (e.g., 'output.mp4').
        :param duration_sec: Target video duration in seconds.
        :return: Path to the generated video .mp4 file.
        """
        video_model = self.model or (
            "veo-2.0-generate-001" if self.provider == "google" else "Wan-AI/Wan2.1"
        )
        timestamp = int(time.time())
        dest_path = self.output_dir / (output_filename or f"video_{timestamp}.mp4")

        # Encode image to Base64 data URI for preview in Langfuse tracing
        image_preview_uri = None
        if image_path:
            image_preview_uri = self._encode_image_preview(Path(image_path))

        with observe(
            name="ai.video.generate",
            input={
                "prompt": prompt,
                "image_path": str(image_path) if image_path else None,
                "image_preview": image_preview_uri,
                "duration_sec": duration_sec,
            },
            metadata={
                "provider": self.provider,
                "model": video_model,
                "mode": "image-to-video" if image_path else "text-to-video",
            },
            tags=["ai-video", self.provider],
        ) as span:
            if self.provider == "google":
                self._generate_video_google(
                    prompt=prompt,
                    image_path=Path(image_path) if image_path else None,
                    dest_path=dest_path,
                    duration_sec=duration_sec,
                    **kwargs,
                )
            elif self.provider in {"gradio", "huggingface"}:
                self._generate_video_gradio(
                    prompt=prompt,
                    image_path=Path(image_path) if image_path else None,
                    dest_path=dest_path,
                    **kwargs,
                )
            elif self.provider in {"colab", "custom"}:
                self._generate_video_custom_endpoint(
                    prompt=prompt,
                    image_path=Path(image_path) if image_path else None,
                    dest_path=dest_path,
                    **kwargs,
                )
            else:
                raise ValueError(f"Unsupported provider: '{self.provider}'")

            # Upload video artifact to MinIO storage
            minio_key = f"ai_videos/{dest_path.name}"
            uploaded = upload_file_to_minio(dest_path, minio_key)

            set_span_output(
                span,
                {
                    "status": "success",
                    "output_path": str(dest_path),
                    "file_size_bytes": dest_path.stat().st_size if dest_path.exists() else 0,
                    "minio_key": minio_key if uploaded else None,
                    "uploaded_to_minio": uploaded,
                },
            )

        logger.info("Generated video successfully saved to: %s", dest_path)
        return dest_path

    # -------------------------------------------------------------------------
    # Convenience Method: Fetch Prompt from Langfuse + Generate
    # -------------------------------------------------------------------------
    def generate_from_managed_prompt(
        self,
        prompt_name: str,
        image_path: Optional[Union[str, Path]] = None,
        output_filename: Optional[str] = None,
        fallback_prompt: str = "",
        prompt_variables: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Path:
        """
        Fetch a managed prompt from Langfuse and immediately generate the video.
        """
        variables = prompt_variables or {}
        compiled_prompt = self.get_prompt(
            prompt_name=prompt_name,
            fallback_prompt=fallback_prompt,
            **variables,
        )
        return self.generate_video(
            prompt=compiled_prompt,
            image_path=image_path,
            output_filename=output_filename,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # Backend Implementations
    # -------------------------------------------------------------------------
    def _generate_image_google(
        self, prompt: str, dest_path: Path, aspect_ratio: str = "16:9", **kwargs: Any
    ) -> None:
        """Generate image using Google GenAI SDK (Imagen 3 / Nano Banana)."""
        try:
            from google import genai
            from google.genai import types
        except ImportError as err:
            raise ImportError(
                "Google GenAI SDK is required for provider 'google'. "
                "Install it via: pip install google-genai"
            ) from err

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY or GOOGLE_API_KEY must be set in .env or passed to AIVideoGenerator"
            )

        client = genai.Client(api_key=self.api_key)
        model_name = self.model or "imagen-3.0-generate-002"

        logger.info("Calling Google GenAI Image generation (model: %s)...", model_name)
        response = client.models.generate_images(
            model=model_name,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=aspect_ratio,
                output_mime_type="image/jpeg",
            ),
        )

        if not response.generated_images:
            raise RuntimeError("No image was returned from Google GenAI")

        image_bytes = response.generated_images[0].image.image_bytes
        with open(dest_path, "wb") as f:
            f.write(image_bytes)

    def _generate_video_google(
        self,
        prompt: str,
        image_path: Optional[Path],
        dest_path: Path,
        duration_sec: int = 5,
        **kwargs: Any,
    ) -> None:
        """Generate video using Google Veo via GenAI SDK."""
        try:
            from google import genai
            from google.genai import types
        except ImportError as err:
            raise ImportError(
                "Google GenAI SDK is required for provider 'google'. "
                "Install it via: pip install google-genai"
            ) from err

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY must be set in .env")

        client = genai.Client(api_key=self.api_key)
        model_name = self.model or "veo-2.0-generate-001"

        logger.info("Requesting video generation from Google Veo (%s)...", model_name)

        config_args: Dict[str, Any] = {
            "duration_seconds": duration_sec,
            "aspect_ratio": kwargs.get("aspect_ratio", "16:9"),
        }

        # If image is provided, upload image as starting frame for Veo
        operation = None
        if image_path and image_path.exists():
            uploaded_file = client.files.upload(file=str(image_path))
            operation = client.models.generate_videos(
                model=model_name,
                prompt=prompt,
                image=uploaded_file,
                config=types.GenerateVideosConfig(**config_args),
            )
        else:
            operation = client.models.generate_videos(
                model=model_name,
                prompt=prompt,
                config=types.GenerateVideosConfig(**config_args),
            )

        # Poll operation until video is ready
        logger.info("Polling video generation operation: %s", operation.name)
        while not operation.done:
            time.sleep(10)
            operation = client.operations.get(operation)

        if operation.error:
            raise RuntimeError(f"Google Veo error: {operation.error}")

        generated_video = operation.result.generated_videos[0]
        client.files.download(file=generated_video.video.uri, destination=str(dest_path))

    def _generate_video_gradio(
        self,
        prompt: str,
        image_path: Optional[Path],
        dest_path: Path,
        space_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """
        Generate video via free Hugging Face Spaces (Wan 2.1 or LTX-Video) using gradio_client.
        """
        try:
            from gradio_client import Client, handle_file
        except ImportError as err:
            raise ImportError(
                "gradio_client is required for provider 'gradio' / 'huggingface'. "
                "Install it via: pip install gradio_client"
            ) from err

        target_space = space_name or self.model or "Wan-AI/Wan2.1"
        logger.info("Connecting to Hugging Face Space: %s...", target_space)
        client = Client(target_space, hf_token=self.hf_token)

        # Call prediction endpoint (adapts to image-to-video if image is provided)
        if image_path and image_path.exists():
            result = client.predict(
                image=handle_file(str(image_path)),
                prompt=prompt,
                api_name=kwargs.get("api_name", "/generate_video"),
            )
        else:
            result = client.predict(
                prompt=prompt,
                api_name=kwargs.get("api_name", "/generate_video"),
            )

        # Copy the downloaded temporary video file to dest_path
        if isinstance(result, (str, Path)) and os.path.exists(str(result)):
            shutil.copy(str(result), str(dest_path))
        elif isinstance(result, tuple) and len(result) > 0 and os.path.exists(str(result[0])):
            shutil.copy(str(result[0]), str(dest_path))
        else:
            raise RuntimeError(f"Unexpected output from Gradio space: {result}")

    def _generate_image_gradio(self, prompt: str, dest_path: Path, **kwargs: Any) -> None:
        """Generate image via Hugging Face Space."""
        try:
            from gradio_client import Client
        except ImportError as err:
            raise ImportError("pip install gradio_client is required.") from err

        target_space = self.model or "black-forest-labs/FLUX.1-schnell"
        client = Client(target_space, hf_token=self.hf_token)
        result = client.predict(prompt=prompt, api_name=kwargs.get("api_name", "/infer"))
        if isinstance(result, (str, Path)) and os.path.exists(str(result)):
            shutil.copy(str(result), str(dest_path))
        else:
            raise RuntimeError(f"Unexpected image result from Gradio space: {result}")

    def _generate_video_custom_endpoint(
        self, prompt: str, image_path: Optional[Path], dest_path: Path, **kwargs: Any
    ) -> None:
        """Call a custom FastAPI/ComfyUI backend running on Google Colab."""
        import requests

        if not self.custom_endpoint:
            raise ValueError(
                "COLAB_AI_ENDPOINT or custom_endpoint must be set for provider 'colab'"
            )

        payload: Dict[str, Any] = {"prompt": prompt}
        files = {}
        if image_path and image_path.exists():
            files["image"] = open(image_path, "rb")

        logger.info("Posting generation job to %s...", self.custom_endpoint)
        resp = requests.post(f"{self.custom_endpoint.rstrip('/')}/generate", data=payload, files=files, timeout=600)
        resp.raise_for_status()

        with open(dest_path, "wb") as f:
            f.write(resp.content)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def _encode_image_preview(image_path: Path, max_bytes: int = 100_000) -> Optional[str]:
        """Convert image to Base64 data URI for embedding in Langfuse traces."""
        try:
            if not image_path.is_file():
                return None
            # Only embed small/preview images to avoid bloating trace payloads
            if image_path.stat().st_size > max_bytes:
                return f"file://{image_path.resolve()}"
            with open(image_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            ext = image_path.suffix.lstrip(".").lower() or "jpeg"
            return f"data:image/{ext};base64,{encoded}"
        except Exception as exc:
            logger.debug("Failed to encode image preview: %s", exc)
            return str(image_path)

