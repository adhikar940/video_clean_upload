"""MinIO storage, Langfuse prompt management, and obs-sdk OpenTelemetry tracing."""

from __future__ import annotations

import atexit
import json
import logging
import mimetypes
import os
import shutil
import tomllib
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
from typing import Any, Iterator

try:
    from obs_sdk import (
        init_observability,
        get_tracer as obs_get_tracer,
        flush_telemetry as obs_flush_telemetry,
        enable_instrumentation,
        disable_instrumentation,
        suppress_instrumentation,
        get_active_instrumentations,
    )
    _OBS_SDK_AVAILABLE = True
except ImportError:
    _OBS_SDK_AVAILABLE = False

    class _NoOpTracer:
        def start_as_current_span(self, *args: Any, **kwargs: Any) -> Any:
            return nullcontext(None)

    def init_observability(*args: Any, **kwargs: Any) -> None:
        return None

    def obs_get_tracer(name: str = "obs-sdk") -> _NoOpTracer:
        return _NoOpTracer()

    def obs_flush_telemetry(*args: Any, **kwargs: Any) -> bool:
        return True

    def enable_instrumentation(name: str, **kwargs: Any) -> bool:
        return False

    def disable_instrumentation(name: str, **kwargs: Any) -> bool:
        return False

    @contextmanager
    def suppress_instrumentation(*names: str) -> Iterator[None]:
        yield

    def get_active_instrumentations() -> list[str]:
        return []

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "settings.toml"


def _load_env_fallback(env_path: Path) -> None:
    """Fallback parser for .env when python-dotenv is not installed."""
    if not env_path.is_file():
        return
    try:
        with env_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception as exc:
        logger.debug("Fallback .env parsing failed: %s", exc)


try:
    import_module("dotenv").load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    _load_env_fallback(PROJECT_ROOT / ".env")


def _settings() -> dict[str, Any]:
    try:
        with SETTINGS_PATH.open("rb") as settings_file:
            return tomllib.load(settings_file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Could not load %s: %s", SETTINGS_PATH, exc)
        return {}


_SETTINGS = _settings()


def _env_or_setting(env_name: str, section: str, key: str, default: Any = None) -> Any:
    value = os.getenv(env_name)
    return value if value is not None and value != "" else _SETTINGS.get(section, {}).get(key, default)


def _as_bool(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Observability Initialization via obs-sdk
# ---------------------------------------------------------------------------
_obs_config = _SETTINGS.get("observability", {})
_observability_initialized = False

def _ensure_observability_initialized() -> None:
    global _observability_initialized
    if _observability_initialized:
        return
    _observability_initialized = True

    if not _OBS_SDK_AVAILABLE:
        logger.info("obs_sdk is not installed; OpenTelemetry observability is disabled")
        return

    if not _as_bool(_obs_config.get("enabled", True)):
        init_observability(config={"enabled": False})
        return

    service_name = os.getenv(
        "OTEL_SERVICE_NAME",
        _obs_config.get("service_name", "video-clean-upload"),
    )
    instrumentations = _obs_config.get("auto_instrumentations")
    init_observability(
        service_name=service_name,
        instrumentations=instrumentations,
        register_atexit=True,
    )

_ensure_observability_initialized()


def get_tracer(name: str = "video-clean-upload") -> Any:
    """Return standard OpenTelemetry tracer from obs-sdk."""
    return obs_get_tracer(name)


def _json_attribute(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


@contextmanager
def observe(
    name: str,
    *,
    input: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    session_id: str | None = None,
    span_kind: str = "CHAIN",
) -> Iterator[Any | None]:
    """Create a standard OpenTelemetry span compatible with Langfuse and OpenInference."""
    tracer = get_tracer()
    attributes: dict[str, Any] = {
        "openinference.span.kind": span_kind,
    }
    if session_id:
        attributes["session.id"] = session_id
    if tags:
        for t in tags:
            attributes[f"tag.{t}"] = True
    if input:
        attributes["input.value"] = _json_attribute(input)
        attributes["input.mime_type"] = "application/json"
    for key, value in (metadata or {}).items():
        if isinstance(value, (str, bool, int, float)):
            attributes[f"metadata.{key}"] = value
            attributes[key] = value
        else:
            json_val = _json_attribute(value)
            attributes[f"metadata.{key}"] = json_val
            attributes[key] = json_val

    try:
        span_context = tracer.start_as_current_span(name, attributes=attributes)
    except Exception as exc:
        logger.debug("OpenTelemetry span %s failed to start: %s", name, exc)
        yield None
        return

    with span_context as span:
        yield span


def set_span_output(span: Any | None, output: Any) -> None:
    """Set a JSON-serializable output attribute on the span."""
    if span is not None and hasattr(span, "is_recording") and span.is_recording():
        span.set_attribute("output.value", _json_attribute(output))
        span.set_attribute("output.mime_type", "application/json")


def flush_telemetry() -> None:
    """Flush pending spans via obs-sdk."""
    obs_flush_telemetry()


# ---------------------------------------------------------------------------
# Langfuse Prompt Management
# ---------------------------------------------------------------------------
_prompt_client: Any = None
_prompt_client_checked = False


def get_prompt_client() -> Any | None:
    """Return a Langfuse client used only for managed prompt operations."""
    global _prompt_client, _prompt_client_checked
    if _prompt_client_checked:
        return _prompt_client
    _prompt_client_checked = True

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        logger.info("Langfuse prompt management is not configured")
        return None

    try:
        _prompt_client = import_module("langfuse").Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=_env_or_setting("LANGFUSE_BASE_URL", "observability", "langfuse_base_url", "https://cloud.langfuse.com"),
            tracing_enabled=False,
        )
    except Exception as exc:
        logger.warning("Langfuse prompt client initialization failed: %s", exc)
        _prompt_client = None
    return _prompt_client


def get_managed_prompt(name: str, *, label: str | None = None) -> Any:
    """Fetch a prompt from Langfuse; prompt text is intentionally never stored locally."""
    client = get_prompt_client()
    if client is None:
        raise RuntimeError("Langfuse prompt management requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    selected_label = label or _SETTINGS.get("prompts", {}).get("label", "production")
    with observe("langfuse.prompt.fetch", input={"name": name, "label": selected_label}) as span:
        prompt = client.get_prompt(name, label=selected_label)
        set_span_output(span, {"name": name, "version": getattr(prompt, "version", None)})
        return prompt


def create_managed_prompt(name: str, prompt_text: str, *, label: str | None = None) -> Any:
    """Create a Langfuse text prompt without writing its contents to local files or traces."""
    client = get_prompt_client()
    if client is None:
        raise RuntimeError("Langfuse prompt management requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    selected_label = label or _SETTINGS.get("prompts", {}).get("label", "production")
    with observe(
        "langfuse.prompt.create",
        input={"name": name, "label": selected_label, "character_count": len(prompt_text)},
    ) as span:
        prompt = client.create_prompt(
            name=name,
            prompt=prompt_text,
            type="text",
            labels=[selected_label],
        )
        set_span_output(span, {"name": name, "version": getattr(prompt, "version", None)})
        return prompt


# ---------------------------------------------------------------------------
# MinIO Object Storage
# ---------------------------------------------------------------------------
def _minio_client() -> tuple[Any, dict[str, Any]] | None:
    config = _SETTINGS.get("storage", {})
    if str(config.get("backend", "minio")).lower() != "minio":
        return None

    access_key = os.getenv("MINIO_ACCESS_KEY")
    secret_key = os.getenv("MINIO_SECRET_KEY")
    if not access_key or not secret_key:
        logger.info("MinIO credentials are absent; using local output folders")
        return None

    try:
        from minio import Minio

        endpoint = str(_env_or_setting("MINIO_ENDPOINT", "storage", "endpoint", "localhost:9000"))
        client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=_as_bool(_env_or_setting("MINIO_SECURE", "storage", "secure", False)),
        )
        return client, config
    except Exception as exc:
        logger.warning("MinIO initialization failed; using local output folders: %s", exc)
        return None


def _object_prefix(directory: Path, prefix: str | None) -> str:
    if prefix is not None and prefix.strip():
        return prefix.strip("/")
    configured_prefix = str(_env_or_setting("MINIO_PREFIX", "storage", "prefix", "")).strip("/")
    if configured_prefix:
        return f"{configured_prefix}/{directory.name}"
    return directory.name


def _guess_content_type(file_name: str) -> str:
    ext = Path(file_name).suffix.lower()
    custom_types = {
        ".srt": "text/plain; charset=utf-8",
        ".txt": "text/plain; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".vtt": "text/vtt; charset=utf-8",
        ".mp4": "video/mp4",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
    }
    if ext in custom_types:
        return custom_types[ext]
    return mimetypes.guess_type(file_name)[0] or "application/octet-stream"


def upload_file_to_minio(local_path: str | Path, object_key: str) -> bool:
    """Upload one file; return False on unavailable storage or upload failure."""
    configured = _minio_client()
    if configured is None:
        return False
    client, _config = configured
    bucket = str(_env_or_setting("MINIO_BUCKET", "storage", "bucket", "video-clean-upload"))
    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        path = Path(local_path)
        content_type = _guess_content_type(path.name)
        metadata = {"Content-Disposition": "inline"}
        client.fput_object(bucket, object_key, str(path), content_type=content_type, metadata=metadata)
        return True
    except Exception as exc:
        logger.warning("MinIO upload failed; local artifacts are retained: %s", exc)
        return False


def publish_directory(directory: str | Path, *, prefix: str | None = None, cleanup: bool | None = None) -> str | None:
    """Upload a completed output directory; retain local files if MinIO is unavailable."""
    root = Path(directory)
    configured = _minio_client()
    if configured is None:
        return None
    client, config = configured
    bucket = str(_env_or_setting("MINIO_BUCKET", "storage", "bucket", "video-clean-upload"))
    object_prefix = _object_prefix(root, prefix)
    uploaded: list[str] = []

    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            key = f"{object_prefix}/{path.relative_to(root).as_posix()}"
            content_type = _guess_content_type(path.name)
            metadata = {"Content-Disposition": "inline"}
            client.fput_object(bucket, key, str(path), content_type=content_type, metadata=metadata)
            uploaded.append(key)
    except Exception as exc:
        for key in uploaded:
            try:
                client.remove_object(bucket, key)
            except Exception:
                logger.debug("Could not remove partial MinIO object %s", key)
        logger.warning("MinIO publishing failed; keeping local output in %s: %s", root, exc)
        return None

    should_cleanup = _as_bool(config.get("remove_local_after_upload", True)) if cleanup is None else cleanup
    uri = f"s3://{bucket}/{object_prefix}"
    if should_cleanup:
        shutil.rmtree(root, ignore_errors=True)
    logger.info("Published %s artifact(s) to %s", len(uploaded), uri)
    return uri


def remove_local_directory(directory: str | Path) -> None:
    """Remove local staging after the final manifest update has been uploaded."""
    shutil.rmtree(directory, ignore_errors=True)


def local_cleanup_enabled() -> bool:
    return _as_bool(_SETTINGS.get("storage", {}).get("remove_local_after_upload", True))


__all__ = [
    "observe",
    "set_span_output",
    "flush_telemetry",
    "get_tracer",
    "enable_instrumentation",
    "disable_instrumentation",
    "suppress_instrumentation",
    "get_active_instrumentations",
    "upload_file_to_minio",
    "publish_directory",
    "remove_local_directory",
    "local_cleanup_enabled",
    "get_prompt_client",
    "get_managed_prompt",
    "create_managed_prompt",
]
