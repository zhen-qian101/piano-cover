"""Authenticated Cloudflare Worker client for the piano-cover request queue & R2 media.

Reads `PIANO_COVER_SITE_URL` and `PIANO_COVER_ADMIN_TOKEN` from the repository `.env`
file (falling back to process environment variables). Always sends an explicit
`User-Agent` header so Cloudflare WAF does not reject `Python-urllib`.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = REPO_ROOT / ".env"
USER_AGENT = "piano-cover-worker/1.0"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # Cloudflare R2/Static Asset per-file safety cap (25 MiB)

TRACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]+\.(mp3|mp4|png|mid|musicxml|pdf|svg)$")
REQUIRED_TRACK_KEYS = (
    "id",
    "title",
    "subtitle",
    "style",
    "difficulty",
    "tempo_bpm",
    "key_signature",
    "time_signature",
    "duration_sec",
    "audio_url",
    "video_url",
    "poster_url",
    "midi_url",
    "musicxml_url",
    "pdf_url",
    "svg_urls",
    "rh_notes",
    "lh_notes",
    "description",
)
CONTENT_TYPES = {
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".mid": "audio/midi",
    ".musicxml": "application/vnd.recordare.musicxml+xml",
    ".pdf": "application/pdf",
    ".svg": "image/svg+xml",
}
ALLOWED_REQUEST_PATCH_KEYS = frozenset(
    {
        "status",
        "stage_message",
        "source_kind",
        "track_id",
        "error_message",
        "song_title",
        "artist",
        "completed_at",
    }
)
ALLOWED_USER_ROLES = frozenset({"user", "admin"})
TRANSIENT_HTTP_CODES = frozenset({408, 502, 503, 504, 520, 522, 524})
REQUEST_PATCH_STRING_LIMITS: dict[str, int] = {
    "stage_message": 400,
    "source_kind": 64,
    "error_message": 1000,
    "song_title": 200,
    "artist": 120,
    "completed_at": 64,
}
TRACK_STRING_KEYS = (
    "id",
    "title",
    "subtitle",
    "style",
    "difficulty",
    "key_signature",
    "time_signature",
    "audio_url",
    "video_url",
    "poster_url",
    "midi_url",
    "musicxml_url",
    "pdf_url",
    "description",
)


class CloudflareAPIError(RuntimeError):
    """Error raised when a Cloudflare Worker API call fails (token always redacted)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _redact(text: str, secret: str | None, extra_secrets: tuple[str | None, ...] = ()) -> str:
    """Strip any accidental occurrence of tokens/passwords from error messages."""
    cleaned = text
    for item in (secret, *extra_secrets):
        if item:
            cleaned = cleaned.replace(item, "[REDACTED]")
    cleaned = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(
        r"(?i)(CF-Access-Client-Secret\s*[:=]\s*)[A-Za-z0-9._~+/=-]+",
        r"\1[REDACTED]",
        cleaned,
    )
    return cleaned


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal `.env` parser supporting comments, optional `export`, and quoted values."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def load_config(
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> tuple[str, str]:
    """Load `(site_url, admin_token)` from `.env`, falling back to environment variables."""
    dotenv = _parse_dotenv(env_path or DEFAULT_ENV_PATH)
    resolved_url = (
        site_url or dotenv.get("PIANO_COVER_SITE_URL") or os.environ.get("PIANO_COVER_SITE_URL", "")
    ).strip()
    resolved_token = (
        admin_token
        or dotenv.get("PIANO_COVER_ADMIN_TOKEN")
        or os.environ.get("PIANO_COVER_ADMIN_TOKEN", "")
    ).strip()

    if not resolved_url:
        raise CloudflareAPIError(
            "PIANO_COVER_SITE_URL is missing. Set it in .env or the environment."
        )
    parsed = urllib.parse.urlparse(resolved_url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise CloudflareAPIError(f"Invalid PIANO_COVER_SITE_URL: {resolved_url!r}")
    if not resolved_token:
        raise CloudflareAPIError(
            "PIANO_COVER_ADMIN_TOKEN is missing. Set it in .env or the environment."
        )
    return resolved_url.rstrip("/"), resolved_token


def load_site_url(env_path: Path | None = None, site_url: str | None = None) -> str:
    """Load only the public `PIANO_COVER_SITE_URL` from `.env` or environment."""
    dotenv = _parse_dotenv(env_path or DEFAULT_ENV_PATH)
    resolved_url = (
        site_url or dotenv.get("PIANO_COVER_SITE_URL") or os.environ.get("PIANO_COVER_SITE_URL", "")
    ).strip()
    if not resolved_url:
        raise CloudflareAPIError(
            "PIANO_COVER_SITE_URL is missing. Set it in .env or the environment."
        )
    parsed = urllib.parse.urlparse(resolved_url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise CloudflareAPIError(f"Invalid PIANO_COVER_SITE_URL: {resolved_url!r}")
    return resolved_url.rstrip("/")


def load_access_service_token(
    env_path: Path | None = None,
) -> tuple[str, str] | None:
    """Load optional `(CF_ACCESS_CLIENT_ID, CF_ACCESS_CLIENT_SECRET)` for Service Auth."""
    dotenv = _parse_dotenv(env_path or DEFAULT_ENV_PATH)
    client_id = (
        dotenv.get("CF_ACCESS_CLIENT_ID") or os.environ.get("CF_ACCESS_CLIENT_ID", "")
    ).strip()
    client_secret = (
        dotenv.get("CF_ACCESS_CLIENT_SECRET") or os.environ.get("CF_ACCESS_CLIENT_SECRET", "")
    ).strip()
    if client_id and client_secret:
        return client_id, client_secret
    return None


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip sensitive auth headers if a redirect ever crosses origins."""

    def __init__(self, allowed_origin: tuple[str, str]) -> None:
        super().__init__()
        self._allowed_origin = allowed_origin

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        parsed = urllib.parse.urlparse(newurl)
        if (parsed.scheme.lower(), parsed.netloc.lower()) != self._allowed_origin:
            for key in list(redirected.headers.keys()):
                if key.lower() in {
                    "authorization",
                    "cf-access-client-id",
                    "cf-access-client-secret",
                }:
                    del redirected.headers[key]
        return redirected


def _request(
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    content_type: str | None = None,
    require_auth: bool = True,
    timeout: float = 30.0,
    retries: int = 2,
    retry_on_timeout: bool = True,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> tuple[int, bytes]:
    """Perform an HTTP request against the Cloudflare Worker with safe error handling."""
    if require_auth:
        base_url, token = load_config(env_path, site_url, admin_token)
    else:
        base_url = load_site_url(env_path, site_url)
        token = None

    service_token = load_access_service_token(env_path)
    access_secret = service_token[1] if service_token else None
    parsed_base = urllib.parse.urlparse(base_url)
    opener = urllib.request.build_opener(
        _SameOriginAuthRedirectHandler((parsed_base.scheme.lower(), parsed_base.netloc.lower()))
    )

    url = f"{base_url}{path}"
    headers: dict[str, str] = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if service_token:
        headers["CF-Access-Client-Id"] = service_token[0]
        headers["CF-Access-Client-Secret"] = service_token[1]
    if content_type:
        headers["Content-Type"] = content_type
    if body is not None:
        headers["Content-Length"] = str(len(body))

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code in TRANSIENT_HTTP_CODES and attempt < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            detail = _redact(
                err_body.strip() or exc.reason or "HTTP error", token, (access_secret,)
            )
            raise CloudflareAPIError(
                f"{method} {path} failed with HTTP {exc.code}: {detail}",
                status_code=exc.code,
            ) from None
        except TimeoutError as exc:
            if retry_on_timeout and attempt < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            raise CloudflareAPIError(f"{method} {path} timed out after {timeout:.0f}s") from None
        except urllib.error.URLError as exc:
            if attempt < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            reason = _redact(str(exc.reason), token, (access_secret,))
            raise CloudflareAPIError(f"{method} {path} network error: {reason}") from None
        except (http.client.HTTPException, OSError) as exc:
            if attempt < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            reason = _redact(str(exc) or exc.__class__.__name__, token, (access_secret,))
            raise CloudflareAPIError(f"{method} {path} connection error: {reason}") from None

    detail = _redact(str(last_exc) if last_exc else "unknown error", token, (access_secret,))
    raise CloudflareAPIError(f"{method} {path} failed after retries: {detail}")


def _parse_json_response(method: str, path: str, raw: bytes) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CloudflareAPIError(f"{method} {path} returned invalid JSON: {exc}") from None


def _validate_track_id(track_id: str) -> str:
    tid = track_id.strip()
    if not TRACK_ID_RE.match(tid):
        raise ValueError(f"Invalid track_id {track_id!r}; must match {TRACK_ID_RE.pattern!r}.")
    return tid


def _validate_filename(filename: str) -> str:
    name = filename.strip()
    if not FILENAME_RE.match(name):
        raise ValueError(
            f"Invalid media filename {filename!r}; must match {FILENAME_RE.pattern!r}."
        )
    return name


def validate_track_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate that `manifest` carries the exact 19-key Track schema matching the Worker."""
    missing = [k for k in REQUIRED_TRACK_KEYS if k not in manifest]
    extra = [k for k in manifest if k not in REQUIRED_TRACK_KEYS]
    if missing or extra:
        raise ValueError(f"Track manifest schema mismatch: missing={missing}, extra={extra}")
    for key in TRACK_STRING_KEYS:
        val = manifest[key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Track manifest `{key}` must be a non-empty string.")
    _validate_track_id(str(manifest["id"]))
    svg_urls = manifest["svg_urls"]
    if not isinstance(svg_urls, list) or not svg_urls:
        raise ValueError("Track manifest `svg_urls` must be a non-empty list.")
    if any(not isinstance(item, str) or not item.strip() for item in svg_urls):
        raise ValueError("Track manifest `svg_urls` entries must be non-empty strings.")
    tempo = manifest["tempo_bpm"]
    if (
        isinstance(tempo, bool)
        or not isinstance(tempo, (int, float))
        or not math.isfinite(tempo)
        or tempo <= 0
    ):
        raise ValueError("Track manifest `tempo_bpm` must be a positive finite number.")
    duration = manifest["duration_sec"]
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError("Track manifest `duration_sec` must be a non-negative finite number.")
    for count_key in ("rh_notes", "lh_notes"):
        count_val = manifest[count_key]
        if isinstance(count_val, bool) or not isinstance(count_val, int) or count_val < 0:
            raise ValueError(f"Track manifest `{count_key}` must be a non-negative integer.")
    return manifest


def list_requests(
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch latest request queue rows (`GET /api/requests`, Bearer-authenticated)."""
    status, raw = _request(
        "GET",
        "/api/requests",
        require_auth=True,
        timeout=20.0,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    if status != 200:
        raise CloudflareAPIError(f"GET /api/requests returned HTTP {status}", status_code=status)
    payload = _parse_json_response("GET", "/api/requests", raw)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("requests"), list):
        return payload["requests"]
    raise CloudflareAPIError("GET /api/requests returned unexpected JSON shape.")


def get_request(
    req_id: str,
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any] | None:
    """Look up a request row by `id` via `GET /api/admin/requests/:id` (with list fallback)."""
    cleaned = req_id.strip()
    if not cleaned:
        return None
    rid = urllib.parse.quote(cleaned, safe="")
    path = f"/api/admin/requests/{rid}"
    try:
        status, raw = _request(
            "GET",
            path,
            require_auth=True,
            timeout=20.0,
            env_path=env_path,
            site_url=site_url,
            admin_token=admin_token,
        )
        if status == 200:
            payload = _parse_json_response("GET", path, raw)
            if isinstance(payload, dict) and isinstance(payload.get("request"), dict):
                return payload["request"]
            return payload if isinstance(payload, dict) else None
    except CloudflareAPIError as exc:
        if exc.status_code == 404:
            return None
        if exc.status_code != 405:
            raise

    # Backward-compatible fallback for Workers deployed before GET /api/admin/requests/:id.
    for row in list_requests(env_path=env_path, site_url=site_url, admin_token=admin_token):
        if row.get("id") == cleaned:
            return row
    return None


def claim_next_request(
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any] | None:
    """Atomically claim the oldest queued (or stale in-flight) request.

    Returns the claimed request dict, or `None` when the queue is empty (`HTTP 204`).
    """
    status, raw = _request(
        "POST",
        "/api/admin/requests/claim",
        body=b"{}",
        content_type="application/json",
        timeout=20.0,
        retries=1,
        retry_on_timeout=False,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    if status == 204 or not raw.strip():
        return None
    payload = _parse_json_response("POST", "/api/admin/requests/claim", raw)
    if isinstance(payload, dict) and "request" in payload:
        req = payload["request"]
        return req if isinstance(req, dict) else None
    return payload if isinstance(payload, dict) else None


def update_request(
    req_id: str,
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Update allowed columns on a request row (`PATCH /api/admin/requests/:id`)."""
    rid = urllib.parse.quote(req_id.strip(), safe="")
    if not rid:
        raise ValueError("req_id must not be empty.")
    invalid = sorted(set(fields) - ALLOWED_REQUEST_PATCH_KEYS)
    if invalid:
        raise ValueError(f"Unsupported request patch fields: {invalid}")
    normalized: dict[str, Any] = {}
    for key, val in fields.items():
        if isinstance(val, str) and key in REQUEST_PATCH_STRING_LIMITS:
            limit = REQUEST_PATCH_STRING_LIMITS[key]
            cleaned_val = val.strip()
            if len(cleaned_val) > limit:
                cleaned_val = cleaned_val[: max(1, limit - 1)].rstrip() + "…"
            normalized[key] = cleaned_val
        else:
            normalized[key] = val
    body = json.dumps(normalized).encode("utf-8")
    path = f"/api/admin/requests/{rid}"
    _status, raw = _request(
        "PATCH",
        path,
        body=body,
        content_type="application/json",
        timeout=25.0,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    payload = _parse_json_response("PATCH", path, raw)
    if isinstance(payload, dict) and isinstance(payload.get("request"), dict):
        return payload["request"]
    return payload


def upload_media_file(
    track_id: str,
    path: Path | str,
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Upload one validated media file to R2 via `PUT /api/admin/media/:track_id/:filename`."""
    tid = _validate_track_id(track_id)
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Media file not found: {file_path}")
    filename = _validate_filename(file_path.name)
    size = file_path.stat().st_size
    if size <= 0:
        raise ValueError(f"Media file is empty: {file_path}")
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Media file exceeds 25 MiB limit ({size / (1024 * 1024):.2f} MiB): {file_path}"
        )

    suffix = file_path.suffix.lower()
    content_type = CONTENT_TYPES.get(suffix, "application/octet-stream")
    data = file_path.read_bytes()
    api_path = f"/api/admin/media/{tid}/{filename}"
    _status, raw = _request(
        "PUT",
        api_path,
        body=data,
        content_type=content_type,
        timeout=180.0,
        retries=2,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    return _parse_json_response("PUT", api_path, raw)


def upsert_track(
    manifest: dict[str, Any],
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Upsert a validated 19-key Track manifest into D1 (`POST /api/admin/tracks`)."""
    checked = validate_track_manifest(manifest)
    body = json.dumps(checked).encode("utf-8")
    _status, raw = _request(
        "POST",
        "/api/admin/tracks",
        body=body,
        content_type="application/json",
        timeout=30.0,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    return _parse_json_response("POST", "/api/admin/tracks", raw)


def upload_track_bundle(
    track_id: str,
    media_dir: Path | str,
    manifest: dict[str, Any],
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Upload every asset referenced by `manifest` from `media_dir` to R2, then upsert D1."""
    tid = _validate_track_id(track_id)
    validate_track_manifest(manifest)
    if str(manifest["id"]) != tid:
        raise ValueError(f"track_id {tid!r} does not match manifest['id']={manifest['id']!r}")

    root = Path(media_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Media directory not found: {root}")

    url_fields = [
        str(manifest["audio_url"]),
        str(manifest["video_url"]),
        str(manifest["poster_url"]),
        str(manifest["midi_url"]),
        str(manifest["musicxml_url"]),
        str(manifest["pdf_url"]),
        *[str(u) for u in manifest["svg_urls"]],
    ]

    expected_prefix = f"/media/{tid}/"
    filenames: list[str] = []
    seen: set[str] = set()
    for url in url_fields:
        if not url.startswith(expected_prefix):
            raise ValueError(f"Manifest URL {url!r} must start with {expected_prefix!r}")
        name = _validate_filename(url[len(expected_prefix) :])
        if name not in seen:
            seen.add(name)
            filenames.append(name)

    # Pre-validate all referenced local assets before uploading any object to R2.
    file_sizes: dict[str, int] = {}
    for name in filenames:
        fpath = root / name
        if not fpath.is_file():
            raise FileNotFoundError(f"Media file not found: {fpath}")
        size = fpath.stat().st_size
        if size <= 0:
            raise ValueError(f"Media file is empty: {fpath}")
        if size > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Media file exceeds 25 MiB limit ({size / (1024 * 1024):.2f} MiB): {fpath}"
            )
        file_sizes[name] = size

    uploaded: list[dict[str, Any]] = []
    total_bytes = 0
    for name in filenames:
        fpath = root / name
        res = upload_media_file(
            tid,
            fpath,
            env_path=env_path,
            site_url=site_url,
            admin_token=admin_token,
        )
        size = file_sizes[name]
        total_bytes += size
        uploaded.append({"filename": name, "size": size, "result": res})

    track_res = upsert_track(
        manifest,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    return {
        "track_id": tid,
        "uploaded": uploaded,
        "bytes_total": total_bytes,
        "track": track_res,
    }


def delete_request(
    req_id: str,
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Delete a request row (`DELETE /api/admin/requests/:id`)."""
    rid = urllib.parse.quote(req_id.strip(), safe="")
    if not rid:
        raise ValueError("req_id must not be empty.")
    path = f"/api/admin/requests/{rid}"
    _status, raw = _request(
        "DELETE",
        path,
        timeout=20.0,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    return _parse_json_response("DELETE", path, raw)


def delete_track(
    track_id: str,
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Delete a track row and its R2 prefix (`DELETE /api/admin/tracks/:id`)."""
    tid = _validate_track_id(track_id)
    path = f"/api/admin/tracks/{tid}"
    _status, raw = _request(
        "DELETE",
        path,
        timeout=60.0,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    return _parse_json_response("DELETE", path, raw)


def upsert_user(
    username: str,
    password: str,
    role: str = "user",
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Deprecated (HTTP 410): web login is now managed by Cloudflare Zero Trust Access.

    Never logs or echoes the password in error messages.
    """
    uname = username.strip()
    if not uname or len(uname) > 64:
        raise ValueError("username must be between 1 and 64 characters.")
    if not password or len(password) < 8:
        raise ValueError("password must be at least 8 characters long.")
    if role not in ALLOWED_USER_ROLES:
        raise ValueError(f"Invalid role {role!r}; must be one of {sorted(ALLOWED_USER_ROLES)}.")

    body = json.dumps({"username": uname, "password": password, "role": role}).encode("utf-8")
    try:
        _status, raw = _request(
            "POST",
            "/api/admin/users",
            body=body,
            content_type="application/json",
            timeout=25.0,
            env_path=env_path,
            site_url=site_url,
            admin_token=admin_token,
        )
    except CloudflareAPIError as exc:
        raise CloudflareAPIError(
            _redact(str(exc), password),
            status_code=exc.status_code,
        ) from None
    return _parse_json_response("POST", "/api/admin/users", raw)


def delete_user(
    username: str,
    *,
    env_path: Path | None = None,
    site_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Deprecated (HTTP 410): web login is now managed by Cloudflare Zero Trust Access."""
    uname = username.strip()
    if not uname:
        raise ValueError("username must not be empty.")
    encoded = urllib.parse.quote(uname, safe="")
    path = f"/api/admin/users/{encoded}"
    _status, raw = _request(
        "DELETE",
        path,
        timeout=25.0,
        env_path=env_path,
        site_url=site_url,
        admin_token=admin_token,
    )
    return _parse_json_response("DELETE", path, raw)
