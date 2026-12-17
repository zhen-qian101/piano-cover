const MEDIA_CONTENT_TYPES: Readonly<Record<string, string>> = {
  ".mp3": "audio/mpeg",
  ".mp4": "video/mp4",
  ".png": "image/png",
  ".mid": "audio/midi",
  ".musicxml": "application/vnd.recordare.musicxml+xml",
  ".pdf": "application/pdf",
  ".svg": "image/svg+xml",
};

const TRACK_ID_RE = /^[a-z0-9][a-z0-9-]{1,63}$/;
const MEDIA_FILENAME_RE = /^[a-zA-Z0-9._-]+\.(mp3|mp4|png|mid|musicxml|pdf|svg)$/;
const REQUEST_ID_RE = /^[a-zA-Z0-9_-]{1,80}$/;
const USERNAME_RE = /^[a-z0-9][a-z0-9._-]{1,39}$/;

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const MAX_REQUEST_BODY_BYTES = 64 * 1024;
const MAX_TRACK_BODY_BYTES = 128 * 1024;
const MAX_AUTH_BODY_BYTES = 16 * 1024;

const RATE_LIMIT_IP_PER_HOUR = 5;
const RATE_LIMIT_ADMIN_IP_PER_HOUR = 20;
const RATE_LIMIT_GLOBAL_QUEUED = 20;
const AUTH_RATE_LIMIT_PER_15_MIN = 10;
const STALE_CLAIM_MINUTES = 45;

const PBKDF2_ITERATIONS = 100_000;
const PBKDF2_KEY_BYTES = 32;
const PBKDF2_SALT_BYTES = 16;
const DUMMY_PASSWORD_HASH =
  "pbkdf2$100000$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";

const SESSION_COOKIE_NAME = "pc_session";
const SESSION_MAX_AGE_SECONDS = 30 * 24 * 60 * 60; // 2592000

const ALLOWED_REQUEST_STATUSES = new Set([
  "queued",
  "claimed",
  "searching_sheet",
  "converting",
  "uploading",
  "completed",
  "failed",
]);

const IN_FLIGHT_STATUSES = ["claimed", "searching_sheet", "converting", "uploading"] as const;

const TRACK_STRING_FIELDS = [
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
] as const;

const TRACK_URL_FIELDS = [
  "audio_url",
  "video_url",
  "poster_url",
  "midi_url",
  "musicxml_url",
  "pdf_url",
] as const;

const REQUEST_PUBLIC_COLUMNS =
  "id, query, song_title, artist, source_url, notes, sheet_only, status, stage_message, source_kind, track_id, error_message, requested_by, created_at, updated_at, started_at, completed_at";

const NO_STORE_HEADERS: Readonly<Record<string, string>> = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
};

interface ByteRange {
  start: number;
  end: number;
}

interface TrackManifest {
  id: string;
  title: string;
  subtitle: string;
  style: string;
  difficulty: string;
  tempo_bpm: number;
  key_signature: string;
  time_signature: string;
  duration_sec: number;
  audio_url: string;
  video_url: string;
  poster_url: string;
  midi_url: string;
  musicxml_url: string;
  pdf_url: string;
  svg_urls: string[];
  rh_notes: number;
  lh_notes: number;
  description: string;
}

interface RequestRow {
  id: string;
  query: string;
  song_title: string | null;
  artist: string | null;
  source_url: string | null;
  notes: string | null;
  sheet_only: number;
  status: string;
  stage_message: string | null;
  source_kind: string | null;
  track_id: string | null;
  error_message: string | null;
  requested_by: string | null;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  completed_at: string | null;
}

interface AuthUser {
  username: string;
  role: "admin" | "user";
}

interface RequestActor {
  kind: "admin-token" | "session";
  actor: string;
  user?: AuthUser;
}

interface SessionPayload {
  sub: string;
  role: "admin" | "user";
  exp: number;
}

type SearchPreviewKind = "youtube_url" | "sheet_url" | "song" | "sheet_catalog";

interface SearchPreviewCandidate {
  id: string;
  kind: SearchPreviewKind;
  source: string;
  title: string;
  artist: string;
  subtitle?: string;
  suggested_query?: string;
  source_url?: string;
  external_url: string;
  duration_sec?: number;
}

const PREVIEW_TIMEOUT_MS = 4500;
const PREVIEW_SHEET_EXT_RE = /\.(musicxml|mxl|xml|mid|midi|abc|krn|pdf|png|jpe?g|webp)$/i;
const PREVIEW_TAG_RE = /\s*(?:\[([^\]]*)\]|\(([^)]*)\)|【([^】]*)】|（([^）]*)）)\s*/g;
const PREVIEW_TRAILING_NOISE_RE =
  /(?:\s+(?:piano\s+sheet|piano\s+cover|piano\s+version|piano\s+solo|solo\s+piano|sheet\s+music|synthesia|piano|sheet)|\s*(?:钢琴版|钢琴谱|琴谱|乐谱))+$/i;
const PREVIEW_NOISE_WORDS = [
  "piano",
  "sheet",
  "cover",
  "score",
  "midi",
  "musicxml",
  "pdf",
  "synthesia",
  "tutorial",
  "version",
  "official",
  "mv",
  "lyrics",
  "钢琴",
  "琴谱",
  "乐谱",
  "翻奏",
  "独奏",
  "伴奏",
  "附谱",
];
const PREVIEW_KANA_RE = /[\u3040-\u30ff]/;
const PREVIEW_HANGUL_RE = /[\uac00-\ud7af]/;
const PREVIEW_HAN_RE = /[\u4e00-\u9fff]/;
const PREVIEW_KARAOKE_PENALTY_RE =
  /(?:[+-]?\d+\s*key\b|原曲歌手|karaoke|8-?bit|noteblock|instrumental|backing\s+track|カラオケ|伴奏)/i;
const PREVIEW_USER_AGENT = "piano-cover-worker/1.0";
const PREVIEW_CACHE_INIT = { cacheTtl: 3600, cacheEverything: true } as const;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

function jsonResponse(body: unknown, status = 200, extraHeaders?: HeadersInit): Response {
  const headers = new Headers(NO_STORE_HEADERS);
  headers.set("Content-Type", "application/json; charset=utf-8");
  if (extraHeaders) {
    new Headers(extraHeaders).forEach((value, key) => {
      headers.set(key, value);
    });
  }
  return new Response(JSON.stringify(body), { status, headers });
}

function emptyNoStore(status: number, extraHeaders?: HeadersInit): Response {
  const headers = new Headers(NO_STORE_HEADERS);
  if (extraHeaders) {
    new Headers(extraHeaders).forEach((value, key) => {
      headers.set(key, value);
    });
  }
  return new Response(null, { status, headers });
}

function methodNotAllowed(allowed: string): Response {
  return jsonResponse({ error: "Method not allowed" }, 405, { Allow: allowed });
}

function getMediaContentType(pathname: string): string | null {
  const lower = pathname.toLowerCase();
  const dotIdx = lower.lastIndexOf(".");
  if (dotIdx < 0) return null;
  return MEDIA_CONTENT_TYPES[lower.slice(dotIdx)] ?? null;
}

function parseMediaKey(pathname: string): { trackId: string; filename: string; r2Key: string } | null {
  if (!pathname.startsWith("/media/")) return null;
  const rest = pathname.slice("/media/".length);
  const slashIdx = rest.indexOf("/");
  if (slashIdx <= 0 || rest.indexOf("/", slashIdx + 1) !== -1) return null;
  const trackId = rest.slice(0, slashIdx);
  const filename = rest.slice(slashIdx + 1);
  if (!TRACK_ID_RE.test(trackId)) return null;
  if (!MEDIA_FILENAME_RE.test(filename) || filename.includes("..")) return null;
  return { trackId, filename, r2Key: `media/${trackId}/${filename}` };
}

function parseByteRange(rangeHeader: string, totalSize: number): ByteRange | "invalid" {
  const match = /^bytes=(\d*)-(\d*)$/i.exec(rangeHeader.trim());
  if (!match || totalSize <= 0) return "invalid";

  const [, startStr, endStr] = match;
  if (!startStr && !endStr) return "invalid";

  // Suffix range: bytes=-500
  if (!startStr && endStr) {
    const suffixLength = Number.parseInt(endStr, 10);
    if (!Number.isFinite(suffixLength) || suffixLength <= 0) return "invalid";
    const start = Math.max(0, totalSize - suffixLength);
    return { start, end: totalSize - 1 };
  }

  const start = Number.parseInt(startStr, 10);
  if (!Number.isFinite(start) || start < 0 || start >= totalSize) return "invalid";

  // Open-ended range: bytes=1024-
  if (!endStr) {
    return { start, end: totalSize - 1 };
  }

  const requestedEnd = Number.parseInt(endStr, 10);
  if (!Number.isFinite(requestedEnd) || requestedEnd < start) return "invalid";

  return { start, end: Math.min(requestedEnd, totalSize - 1) };
}

function sliceReadableStream(
  source: ReadableStream<Uint8Array>,
  start: number,
  end: number,
): ReadableStream<Uint8Array> {
  const reader = source.getReader();
  let offset = 0;

  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          controller.close();
          return;
        }
        const chunkStart = offset;
        const chunkEnd = offset + value.byteLength - 1;
        offset += value.byteLength;

        if (chunkEnd < start) {
          continue;
        }

        const sliceStart = Math.max(0, start - chunkStart);
        const sliceEnd = Math.min(value.byteLength, end - chunkStart + 1);
        if (sliceEnd > sliceStart) {
          controller.enqueue(value.subarray(sliceStart, sliceEnd));
        }

        if (chunkEnd >= end) {
          controller.close();
          await reader.cancel();
        }
        return;
      }
    },
    async cancel(reason) {
      await reader.cancel(reason);
    },
  });
}

async function cancelUnusedBody(response: Response): Promise<void> {
  if (!response.bodyUsed && response.body) {
    await response.body.cancel();
  }
}

function buildAssetRequest(request: Request, method: "GET" | "HEAD"): Request {
  const headers = new Headers(request.headers);
  headers.delete("Range");
  headers.delete("If-Range");
  headers.set("Accept-Encoding", "identity");
  return new Request(request.url, {
    method,
    headers,
    redirect: "manual",
  });
}

function buildR2Headers(obj: R2Object, fallbackContentType: string): Headers {
  const headers = new Headers();
  obj.writeHttpMetadata(headers);
  const existingType = headers.get("Content-Type");
  if (!existingType || existingType === "application/octet-stream") {
    headers.set("Content-Type", fallbackContentType);
  }
  headers.set("Accept-Ranges", "bytes");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Cache-Control", "public, max-age=86400");
  if (obj.httpEtag) {
    headers.set("ETag", obj.httpEtag);
  }
  return headers;
}

async function handleR2Media(
  request: Request,
  env: Env,
  r2Key: string,
  defaultContentType: string,
): Promise<Response | null> {
  const isHead = request.method === "HEAD";
  const rangeHeader = request.headers.get("Range");

  if (!isHead && !rangeHeader) {
    const obj = await env.MEDIA_BUCKET.get(r2Key);
    if (!obj) return null;
    const headers = buildR2Headers(obj, defaultContentType);
    headers.set("Content-Length", String(obj.size));
    return new Response(obj.body, { status: 200, headers });
  }

  const headObj = await env.MEDIA_BUCKET.head(r2Key);
  if (!headObj) return null;

  const headers = buildR2Headers(headObj, defaultContentType);
  const totalSize = headObj.size;

  if (!rangeHeader) {
    headers.set("Content-Length", String(totalSize));
    return new Response(null, { status: 200, headers });
  }

  const ifRange = request.headers.get("If-Range");
  const etag = headers.get("ETag");
  if (ifRange && etag && ifRange.trim() !== etag.trim()) {
    headers.set("Content-Length", String(totalSize));
    if (isHead) {
      return new Response(null, { status: 200, headers });
    }
    const fullObj = await env.MEDIA_BUCKET.get(r2Key);
    if (!fullObj) return null;
    return new Response(fullObj.body, { status: 200, headers });
  }

  const parsedRange = parseByteRange(rangeHeader, totalSize);
  if (parsedRange === "invalid") {
    headers.set("Content-Range", `bytes */${totalSize}`);
    headers.set("Content-Length", "0");
    return new Response(null, { status: 416, headers });
  }

  const { start, end } = parsedRange;
  const chunkLength = end - start + 1;
  headers.set("Content-Range", `bytes ${start}-${end}/${totalSize}`);
  headers.set("Content-Length", String(chunkLength));

  if (isHead) {
    return new Response(null, { status: 206, headers });
  }

  const rangedObj = await env.MEDIA_BUCKET.get(r2Key, {
    range: { offset: start, length: chunkLength },
  });
  if (!rangedObj) return null;

  return new Response(rangedObj.body, { status: 206, headers });
}

async function handleAssetRangeMedia(
  request: Request,
  env: Env,
  defaultContentType: string,
): Promise<Response> {
  const isHead = request.method === "HEAD";
  const rangeHeader = request.headers.get("Range");

  // Fetch metadata/body without Range so Workers Static Assets never returns an inconsistent partial body.
  const assetResponse = await env.ASSETS.fetch(buildAssetRequest(request, isHead ? "HEAD" : "GET"));

  if (assetResponse.status === 304 || !assetResponse.ok) {
    return assetResponse;
  }

  const headers = new Headers(assetResponse.headers);
  if (!headers.get("Content-Type") || headers.get("Content-Type") === "application/octet-stream") {
    headers.set("Content-Type", defaultContentType);
  }
  headers.set("Accept-Ranges", "bytes");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Cache-Control", "public, max-age=86400");

  const contentLengthHeader = assetResponse.headers.get("Content-Length");
  let totalSize = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : NaN;
  let fallbackBytes: Uint8Array | null = null;

  if (!Number.isFinite(totalSize) && rangeHeader) {
    if (isHead) {
      const getForSize = await env.ASSETS.fetch(buildAssetRequest(request, "GET"));
      const getLengthHeader = getForSize.headers.get("Content-Length");
      if (getLengthHeader) {
        totalSize = Number.parseInt(getLengthHeader, 10);
        await cancelUnusedBody(getForSize);
      } else {
        fallbackBytes = new Uint8Array(await getForSize.arrayBuffer());
        totalSize = fallbackBytes.byteLength;
      }
    } else {
      fallbackBytes = new Uint8Array(await assetResponse.arrayBuffer());
      totalSize = fallbackBytes.byteLength;
    }
  }

  if (!rangeHeader || !Number.isFinite(totalSize) || totalSize <= 0) {
    if (Number.isFinite(totalSize) && totalSize >= 0) {
      headers.set("Content-Length", String(totalSize));
    }
    if (isHead) {
      await cancelUnusedBody(assetResponse);
    }
    return new Response(isHead ? null : (fallbackBytes ?? assetResponse.body), {
      status: assetResponse.status,
      headers,
    });
  }

  // Check If-Range validator (ETag only; fall back to 200 if mismatched).
  const ifRange = request.headers.get("If-Range");
  const etag = headers.get("ETag");
  if (ifRange && etag && ifRange.trim() !== etag.trim()) {
    headers.set("Content-Length", String(totalSize));
    if (isHead) {
      await cancelUnusedBody(assetResponse);
    }
    return new Response(isHead ? null : (fallbackBytes ?? assetResponse.body), {
      status: 200,
      headers,
    });
  }

  const parsedRange = parseByteRange(rangeHeader, totalSize);
  if (parsedRange === "invalid") {
    if (!fallbackBytes) {
      await cancelUnusedBody(assetResponse);
    }
    headers.set("Content-Range", `bytes */${totalSize}`);
    headers.set("Content-Length", "0");
    return new Response(null, { status: 416, headers });
  }

  const { start, end } = parsedRange;
  const chunkLength = end - start + 1;
  headers.set("Content-Range", `bytes ${start}-${end}/${totalSize}`);
  headers.set("Content-Length", String(chunkLength));

  if (isHead) {
    if (!fallbackBytes) {
      await cancelUnusedBody(assetResponse);
    }
    return new Response(null, { status: 206, headers });
  }

  if (fallbackBytes) {
    return new Response(fallbackBytes.subarray(start, end + 1), {
      status: 206,
      headers,
    });
  }

  if (!assetResponse.body) {
    return new Response(null, { status: 206, headers });
  }

  const sliced = sliceReadableStream(assetResponse.body, start, end);
  return new Response(sliced, { status: 206, headers });
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function base64ToBytes(value: string): Uint8Array | null {
  try {
    const binary = atob(value);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  } catch {
    return null;
  }
}

function bytesToBase64Url(bytes: Uint8Array): string {
  return bytesToBase64(bytes).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlToBytes(value: string): Uint8Array | null {
  if (!/^[A-Za-z0-9_-]+$/.test(value)) return null;
  const padded = value.replace(/-/g, "+").replace(/_/g, "/");
  const mod = padded.length % 4;
  if (mod === 1) return null;
  const full = mod === 0 ? padded : `${padded}${"=".repeat(4 - mod)}`;
  return base64ToBytes(full);
}

function toHex(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let hex = "";
  for (let i = 0; i < bytes.byteLength; i += 1) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

async function constantTimeEqualStrings(provided: string, expected: string): Promise<boolean> {
  const [providedHash, expectedHash] = await Promise.all([
    crypto.subtle.digest("SHA-256", textEncoder.encode(provided)),
    crypto.subtle.digest("SHA-256", textEncoder.encode(expected)),
  ]);
  return crypto.subtle.timingSafeEqual(providedHash, expectedHash);
}

async function hashClientIp(request: Request, salt: string, scope: string): Promise<string> {
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const digest = await crypto.subtle.digest("SHA-256", textEncoder.encode(`${scope}|${ip}|${salt}`));
  return toHex(digest);
}

async function verifyBearerAdminToken(request: Request, env: Env): Promise<boolean> {
  const expected = env.PIANO_COVER_ADMIN_TOKEN;
  if (!expected) return false;
  const header = request.headers.get("Authorization");
  if (!header) return false;
  const match = /^Bearer\s+(\S+)$/i.exec(header.trim());
  if (!match) return false;
  return constantTimeEqualStrings(match[1], expected);
}

async function hashPassword(password: string): Promise<string> {
  const salt = new Uint8Array(PBKDF2_SALT_BYTES);
  crypto.getRandomValues(salt);
  const keyMaterial = await crypto.subtle.importKey("raw", textEncoder.encode(password), "PBKDF2", false, [
    "deriveBits",
  ]);
  const derived = await crypto.subtle.deriveBits(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt,
      iterations: PBKDF2_ITERATIONS,
    },
    keyMaterial,
    PBKDF2_KEY_BYTES * 8,
  );
  return `pbkdf2$${PBKDF2_ITERATIONS}$${bytesToBase64(salt)}$${bytesToBase64(new Uint8Array(derived))}`;
}

async function verifyPassword(password: string, storedHash: string): Promise<boolean> {
  const parts = storedHash.split("$");
  if (parts.length !== 4 || parts[0] !== "pbkdf2") return false;
  const iterations = Number.parseInt(parts[1], 10);
  if (!Number.isFinite(iterations) || iterations <= 0 || iterations > PBKDF2_ITERATIONS) return false;

  const salt = base64ToBytes(parts[2]);
  const expected = base64ToBytes(parts[3]);
  if (!salt || !expected || salt.byteLength < 8 || expected.byteLength !== PBKDF2_KEY_BYTES) return false;

  const keyMaterial = await crypto.subtle.importKey("raw", textEncoder.encode(password), "PBKDF2", false, [
    "deriveBits",
  ]);
  const derived = await crypto.subtle.deriveBits(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt,
      iterations,
    },
    keyMaterial,
    expected.byteLength * 8,
  );
  return crypto.subtle.timingSafeEqual(derived, expected);
}

async function importSessionHmacKey(secret: string): Promise<CryptoKey> {
  return crypto.subtle.importKey(
    "raw",
    textEncoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"],
  );
}

async function signSessionToken(user: AuthUser, secret: string): Promise<string> {
  const payload: SessionPayload = {
    sub: user.username,
    role: user.role,
    exp: Math.floor(Date.now() / 1000) + SESSION_MAX_AGE_SECONDS,
  };
  const payloadB64 = bytesToBase64Url(textEncoder.encode(JSON.stringify(payload)));
  const key = await importSessionHmacKey(secret);
  const sig = await crypto.subtle.sign("HMAC", key, textEncoder.encode(payloadB64));
  return `${payloadB64}.${bytesToBase64Url(new Uint8Array(sig))}`;
}

function getCookieValue(request: Request, name: string): string | null {
  const header = request.headers.get("Cookie");
  if (!header) return null;
  const parts = header.split(";");
  for (const part of parts) {
    const eqIdx = part.indexOf("=");
    if (eqIdx <= 0) continue;
    const cookieName = part.slice(0, eqIdx).trim();
    if (cookieName === name) {
      return part.slice(eqIdx + 1).trim();
    }
  }
  return null;
}

function buildSessionCookie(value: string, maxAge: number): string {
  return `${SESSION_COOKIE_NAME}=${value}; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=${maxAge}`;
}

async function resolveSessionUser(request: Request, env: Env): Promise<AuthUser | null> {
  const secret = env.PIANO_COVER_SESSION_SECRET;
  if (!secret) return null;

  const token = getCookieValue(request, SESSION_COOKIE_NAME);
  if (!token) return null;

  const dotIdx = token.indexOf(".");
  if (dotIdx <= 0 || token.indexOf(".", dotIdx + 1) !== -1) return null;

  const payloadB64 = token.slice(0, dotIdx);
  const sigB64 = token.slice(dotIdx + 1);
  const sigBytes = base64UrlToBytes(sigB64);
  if (!sigBytes) return null;

  const key = await importSessionHmacKey(secret);
  const valid = await crypto.subtle.verify("HMAC", key, sigBytes, textEncoder.encode(payloadB64));
  if (!valid) return null;

  const payloadBytes = base64UrlToBytes(payloadB64);
  if (!payloadBytes) return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(textDecoder.decode(payloadBytes));
  } catch {
    return null;
  }

  if (!isPlainRecord(parsed)) return null;
  const sub = parsed.sub;
  const exp = parsed.exp;
  if (typeof sub !== "string" || !USERNAME_RE.test(sub.toLowerCase())) return null;
  if (typeof exp !== "number" || !Number.isFinite(exp) || exp <= Math.floor(Date.now() / 1000)) {
    return null;
  }

  const row = await env.DB.prepare(
    "SELECT username, role FROM users WHERE LOWER(username) = LOWER(?) LIMIT 1",
  )
    .bind(sub)
    .first<{ username: string; role: string }>();
  if (!row) return null;

  return {
    username: row.username,
    role: row.role === "admin" ? "admin" : "user",
  };
}

async function resolveRequestActor(request: Request, env: Env): Promise<RequestActor | null> {
  if (await verifyBearerAdminToken(request, env)) {
    return { kind: "admin-token", actor: "admin-token" };
  }
  const user = await resolveSessionUser(request, env);
  if (user) {
    return { kind: "session", actor: user.username, user };
  }
  return null;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sanitizeText(value: string, collapseNewlines: boolean): string {
  const withoutCtrl = value.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "");
  const normalized = collapseNewlines ? withoutCtrl.replace(/[\r\n\t]+/g, " ") : withoutCtrl;
  return normalized.trim();
}

function isValidHttpUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function isSafeMediaOrHttpUrl(value: string): boolean {
  if (value.startsWith("/media/") && !value.includes("..") && !value.includes("\\")) {
    return true;
  }
  return isValidHttpUrl(value);
}

async function readBoundedBytes(request: Request, maxBytes: number): Promise<Uint8Array | "too_large"> {
  const contentLengthHeader = request.headers.get("Content-Length");
  if (contentLengthHeader) {
    const declared = Number.parseInt(contentLengthHeader, 10);
    if (Number.isFinite(declared) && declared > maxBytes) {
      return "too_large";
    }
  }
  if (!request.body) {
    return new Uint8Array(0);
  }
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      return "too_large";
    }
    chunks.push(value);
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

async function readBoundedJson(
  request: Request,
  maxBytes: number,
): Promise<{ ok: true; data: Record<string, unknown> } | { ok: false; status: number; error: string }> {
  const rawBytes = await readBoundedBytes(request, maxBytes);
  if (rawBytes === "too_large") {
    return { ok: false, status: 413, error: "Payload too large" };
  }
  if (rawBytes.byteLength === 0) {
    return { ok: false, status: 400, error: "Request body is required" };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(textDecoder.decode(rawBytes));
  } catch {
    return { ok: false, status: 400, error: "Invalid JSON body" };
  }
  if (!isPlainRecord(parsed)) {
    return { ok: false, status: 400, error: "JSON body must be an object" };
  }
  return { ok: true, data: parsed };
}

function validateTrackManifest(raw: unknown): TrackManifest | null {
  if (!isPlainRecord(raw)) return null;

  for (const field of TRACK_STRING_FIELDS) {
    if (typeof raw[field] !== "string" || raw[field].trim().length === 0) {
      return null;
    }
  }

  const id = (raw.id as string).trim();
  if (!TRACK_ID_RE.test(id)) return null;

  for (const field of TRACK_URL_FIELDS) {
    if (!isSafeMediaOrHttpUrl((raw[field] as string).trim())) {
      return null;
    }
  }

  if (!Array.isArray(raw.svg_urls)) return null;
  const svgUrls: string[] = [];
  for (const item of raw.svg_urls) {
    if (typeof item !== "string" || !isSafeMediaOrHttpUrl(item.trim())) {
      return null;
    }
    svgUrls.push(item.trim());
  }

  const tempoBpm = raw.tempo_bpm;
  const durationSec = raw.duration_sec;
  const rhNotes = raw.rh_notes;
  const lhNotes = raw.lh_notes;

  if (typeof tempoBpm !== "number" || !Number.isFinite(tempoBpm) || tempoBpm <= 0) return null;
  if (typeof durationSec !== "number" || !Number.isFinite(durationSec) || durationSec < 0) return null;
  if (typeof rhNotes !== "number" || !Number.isInteger(rhNotes) || rhNotes < 0) return null;
  if (typeof lhNotes !== "number" || !Number.isInteger(lhNotes) || lhNotes < 0) return null;

  return {
    id,
    title: (raw.title as string).trim(),
    subtitle: (raw.subtitle as string).trim(),
    style: (raw.style as string).trim(),
    difficulty: (raw.difficulty as string).trim(),
    tempo_bpm: tempoBpm,
    key_signature: (raw.key_signature as string).trim(),
    time_signature: (raw.time_signature as string).trim(),
    duration_sec: durationSec,
    audio_url: (raw.audio_url as string).trim(),
    video_url: (raw.video_url as string).trim(),
    poster_url: (raw.poster_url as string).trim(),
    midi_url: (raw.midi_url as string).trim(),
    musicxml_url: (raw.musicxml_url as string).trim(),
    pdf_url: (raw.pdf_url as string).trim(),
    svg_urls: svgUrls,
    rh_notes: rhNotes,
    lh_notes: lhNotes,
    description: (raw.description as string).trim(),
  };
}

async function loadStaticTracks(request: Request, env: Env): Promise<TrackManifest[]> {
  const staticUrl = new URL("/media/tracks.json", request.url);
  const staticResponse = await env.ASSETS.fetch(new Request(staticUrl.toString(), { method: "GET" }));
  if (!staticResponse.ok) {
    await cancelUnusedBody(staticResponse);
    return [];
  }
  const result: TrackManifest[] = [];
  try {
    const staticPayload: unknown = await staticResponse.json();
    if (Array.isArray(staticPayload)) {
      for (const item of staticPayload) {
        const parsed = validateTrackManifest(item);
        if (parsed) {
          result.push(parsed);
        }
      }
    }
  } catch (error) {
    console.error(
      JSON.stringify({
        message: "failed to parse static tracks.json",
        error: error instanceof Error ? error.message : String(error),
      }),
    );
  }
  return result;
}

async function handleGetTracks(request: Request, env: Env): Promise<Response> {
  const merged: TrackManifest[] = [];
  const seenIds = new Set<string>();

  const [dbResult, deletedResult] = await Promise.all([
    env.DB.prepare("SELECT id, manifest_json FROM tracks ORDER BY created_at DESC").all<{
      id: string;
      manifest_json: string;
    }>(),
    env.DB.prepare("SELECT id FROM deleted_tracks").all<{ id: string }>(),
  ]);

  const deletedIds = new Set(deletedResult.results.map((r) => r.id));

  for (const row of dbResult.results) {
    if (deletedIds.has(row.id)) continue;
    try {
      const parsed = validateTrackManifest(JSON.parse(row.manifest_json));
      if (parsed && !deletedIds.has(parsed.id) && !seenIds.has(parsed.id)) {
        seenIds.add(parsed.id);
        merged.push(parsed);
      }
    } catch (error) {
      console.error(
        JSON.stringify({
          message: "invalid track manifest in D1",
          id: row.id,
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    }
  }

  const staticTracks = await loadStaticTracks(request, env);
  for (const parsed of staticTracks) {
    if (!deletedIds.has(parsed.id) && !seenIds.has(parsed.id)) {
      seenIds.add(parsed.id);
      merged.push(parsed);
    }
  }

  return jsonResponse(merged, 200);
}

async function handleAuthMe(request: Request, env: Env): Promise<Response> {
  const user = await resolveSessionUser(request, env);
  if (!user) {
    return jsonResponse({ authenticated: false, user: null }, 200);
  }
  return jsonResponse({ authenticated: true, user }, 200);
}

async function handleAuthLogin(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  const secret = env.PIANO_COVER_SESSION_SECRET;
  if (!secret) {
    console.error(JSON.stringify({ message: "PIANO_COVER_SESSION_SECRET is not configured" }));
    return jsonResponse({ error: "Authentication service unavailable" }, 500);
  }

  const body = await readBoundedJson(request, MAX_AUTH_BODY_BYTES);
  if (!body.ok) return jsonResponse({ error: body.error }, body.status);

  const rawUsername = body.data.username;
  const rawPassword = body.data.password;
  if (typeof rawUsername !== "string" || typeof rawPassword !== "string") {
    return jsonResponse({ error: "Username and password are required" }, 400);
  }

  const username = sanitizeText(rawUsername, true).toLowerCase();
  if (!username || username.length > 64 || rawPassword.length === 0 || rawPassword.length > 200) {
    return jsonResponse({ error: "Invalid username or password" }, 401);
  }

  const ipHash = await hashClientIp(request, secret, "auth");
  const windowCutoff = new Date(Date.now() - 15 * 60 * 1000).toISOString();
  const cleanupCutoff = new Date(Date.now() - 24 * 60 * 60 * 1000).toISOString();
  ctx.waitUntil(
    env.DB.prepare("DELETE FROM auth_attempts WHERE created_at < ?").bind(cleanupCutoff).run(),
  );

  const attempts = await env.DB.prepare(
    "SELECT COUNT(*) AS cnt FROM auth_attempts WHERE ip_hash = ? AND created_at >= ?",
  )
    .bind(ipHash, windowCutoff)
    .first<{ cnt: number }>();

  if ((attempts?.cnt ?? 0) >= AUTH_RATE_LIMIT_PER_15_MIN) {
    return jsonResponse(
      { error: "Too many failed sign-in attempts. Please wait 15 minutes." },
      429,
    );
  }

  const userRow = await env.DB.prepare(
    "SELECT id, username, password_hash, role FROM users WHERE LOWER(username) = LOWER(?) LIMIT 1",
  )
    .bind(username)
    .first<{ id: string; username: string; password_hash: string; role: string }>();

  const passwordValid = await verifyPassword(
    rawPassword,
    userRow ? userRow.password_hash : DUMMY_PASSWORD_HASH,
  );

  if (!userRow || !passwordValid) {
    await env.DB.prepare("INSERT INTO auth_attempts (ip_hash, created_at) VALUES (?, ?)")
      .bind(ipHash, new Date().toISOString())
      .run();
    return jsonResponse({ error: "Invalid username or password" }, 401);
  }

  await env.DB.prepare("DELETE FROM auth_attempts WHERE ip_hash = ?").bind(ipHash).run();

  const authUser: AuthUser = {
    username: userRow.username,
    role: userRow.role === "admin" ? "admin" : "user",
  };
  const sessionToken = await signSessionToken(authUser, secret);

  return jsonResponse({ authenticated: true, user: authUser }, 200, {
    "Set-Cookie": buildSessionCookie(sessionToken, SESSION_MAX_AGE_SECONDS),
  });
}

function handleAuthLogout(): Response {
  return jsonResponse({ authenticated: false }, 200, {
    "Set-Cookie": buildSessionCookie("", 0),
  });
}

function cleanPreviewQuery(raw: string): string {
  const collapsed = raw.replace(/\s+/g, " ").trim();
  if (!collapsed) return "";
  const withoutTags = collapsed
    .replace(PREVIEW_TAG_RE, (full, g1?: string, g2?: string, g3?: string, g4?: string) => {
      const inner = (g1 ?? g2 ?? g3 ?? g4 ?? "").toLowerCase();
      return PREVIEW_NOISE_WORDS.some((w) => inner.includes(w)) ? " " : full;
    })
    .replace(/\s+/g, " ")
    .trim();
  const trimmed = withoutTags.replace(PREVIEW_TRAILING_NOISE_RE, "").replace(/^[\s\-–—|/·]+|[\s\-–—|/·]+$/g, "");
  return trimmed || withoutTags || collapsed;
}

function isYouTubeUrlHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return (
    h === "youtu.be" ||
    h === "youtube.com" ||
    h === "www.youtube.com" ||
    h === "m.youtube.com" ||
    h === "music.youtube.com"
  );
}

function previewTokens(text: string): string[] {
  const low = text.toLowerCase();
  const tokens: string[] = [];
  for (const w of low.match(/[a-z0-9]+/g) ?? []) {
    if (w.length >= 2) tokens.push(w);
  }
  for (const run of low.match(/[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+/g) ?? []) {
    if (run.length <= 2) {
      tokens.push(run);
    } else {
      for (let i = 0; i < run.length - 1; i += 1) {
        tokens.push(run.slice(i, i + 2));
      }
    }
  }
  return Array.from(new Set(tokens));
}

function normKey(value: string): string {
  return value
    .toLowerCase()
    .replace(/[\s\-–—_'"’“”.,!?()[\]{}【】（）]/g, "");
}

function selectItunesCountry(query: string): "JP" | "KR" | "TW" | "US" {
  if (PREVIEW_KANA_RE.test(query)) return "JP";
  if (PREVIEW_HANGUL_RE.test(query)) return "KR";
  if (PREVIEW_HAN_RE.test(query)) return "TW";
  return "US";
}

async function fetchYouTubeOEmbedPreview(sourceUrl: string): Promise<SearchPreviewCandidate[]> {
  let parsed: URL;
  try {
    parsed = new URL(sourceUrl);
  } catch {
    return [];
  }
  if (!isYouTubeUrlHost(parsed.hostname)) return [];
  const endpoint = `https://www.youtube.com/oembed?url=${encodeURIComponent(sourceUrl)}&format=json`;
  const res = await fetch(endpoint, {
    headers: { "User-Agent": PREVIEW_USER_AGENT, Accept: "application/json" },
    signal: AbortSignal.timeout(PREVIEW_TIMEOUT_MS),
    cf: PREVIEW_CACHE_INIT,
  });
  if (!res.ok) {
    console.warn(
      JSON.stringify({ message: "preview upstream non-ok", source: "youtube", status: res.status }),
    );
    await cancelUnusedBody(res);
    return [];
  }
  const data = (await res.json()) as Record<string, unknown>;
  const title = typeof data.title === "string" ? data.title.trim() : "";
  if (!title) return [];
  const author = typeof data.author_name === "string" ? data.author_name.trim() : "YouTube";
  return [
    {
      id: `yt:${sourceUrl}`,
      kind: "youtube_url",
      source: "YouTube",
      title,
      artist: author,
      subtitle: "Verified YouTube video",
      suggested_query: cleanPreviewQuery(title),
      source_url: sourceUrl,
      external_url: sourceUrl,
    },
  ];
}

function buildDirectSheetPreview(sourceUrl: string, query: string): SearchPreviewCandidate[] {
  let parsed: URL;
  try {
    parsed = new URL(sourceUrl);
  } catch {
    return [];
  }
  if (!PREVIEW_SHEET_EXT_RE.test(parsed.pathname)) return [];
  const rawName = parsed.pathname.split("/").pop() || "score";
  let decodedName = rawName;
  try {
    decodedName = decodeURIComponent(rawName);
  } catch {
    decodedName = rawName;
  }
  const stem = decodedName.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim() || decodedName;
  return [
    {
      id: `sheet:${sourceUrl}`,
      kind: "sheet_url",
      source: "Direct Score",
      title: decodedName,
      artist: parsed.hostname,
      subtitle: "Direct public score URL",
      suggested_query: query || stem,
      source_url: sourceUrl,
      external_url: sourceUrl,
    },
  ];
}

async function fetchItunesPreview(cleanQ: string): Promise<SearchPreviewCandidate[]> {
  const country = selectItunesCountry(cleanQ);
  const url = `https://itunes.apple.com/search?term=${encodeURIComponent(cleanQ)}&country=${country}&entity=song&limit=5`;
  const res = await fetch(url, {
    headers: {
      "User-Agent": PREVIEW_USER_AGENT,
      Accept: "application/json, text/javascript;q=0.9",
    },
    signal: AbortSignal.timeout(PREVIEW_TIMEOUT_MS),
    cf: PREVIEW_CACHE_INIT,
  });
  if (!res.ok) {
    console.warn(
      JSON.stringify({
        message: "preview upstream non-ok",
        source: "itunes",
        country,
        status: res.status,
      }),
    );
    await cancelUnusedBody(res);
    return [];
  }
  const data = (await res.json()) as { results?: unknown };
  if (!Array.isArray(data.results)) return [];
  const out: SearchPreviewCandidate[] = [];
  for (const raw of data.results) {
    if (!isPlainRecord(raw)) continue;
    const title = typeof raw.trackName === "string" ? raw.trackName.trim() : "";
    const artist = typeof raw.artistName === "string" ? raw.artistName.trim() : "";
    const externalUrl = typeof raw.trackViewUrl === "string" ? raw.trackViewUrl.trim() : "";
    if (!title || !artist || !isValidHttpUrl(externalUrl)) continue;
    const album = typeof raw.collectionName === "string" ? raw.collectionName.trim() : "";
    const durMs = typeof raw.trackTimeMillis === "number" ? raw.trackTimeMillis : 0;
    const trackId = raw.trackId !== undefined ? String(raw.trackId) : `${title}-${artist}`;
    out.push({
      id: `itunes:${trackId}`,
      kind: "song",
      source: "iTunes",
      title,
      artist,
      subtitle: album || undefined,
      suggested_query: `${title} — ${artist}`,
      external_url: externalUrl,
      duration_sec: durMs > 0 ? Math.round(durMs / 1000) : undefined,
    });
  }
  return out;
}

async function fetchDeezerPreview(cleanQ: string): Promise<SearchPreviewCandidate[]> {
  const url = `https://api.deezer.com/search?q=${encodeURIComponent(cleanQ)}&limit=5`;
  const res = await fetch(url, {
    headers: { "User-Agent": PREVIEW_USER_AGENT, Accept: "application/json" },
    signal: AbortSignal.timeout(PREVIEW_TIMEOUT_MS),
    cf: PREVIEW_CACHE_INIT,
  });
  if (!res.ok) {
    console.warn(
      JSON.stringify({ message: "preview upstream non-ok", source: "deezer", status: res.status }),
    );
    await cancelUnusedBody(res);
    return [];
  }
  const data = (await res.json()) as { data?: unknown };
  if (!Array.isArray(data.data)) return [];
  const out: SearchPreviewCandidate[] = [];
  for (const raw of data.data) {
    if (!isPlainRecord(raw)) continue;
    const title = typeof raw.title === "string" ? raw.title.trim() : "";
    const artistObj = isPlainRecord(raw.artist) ? raw.artist : null;
    const artist = artistObj && typeof artistObj.name === "string" ? artistObj.name.trim() : "";
    const externalUrl = typeof raw.link === "string" ? raw.link.trim() : "";
    if (!title || !artist || !isValidHttpUrl(externalUrl)) continue;
    const albumObj = isPlainRecord(raw.album) ? raw.album : null;
    const album = albumObj && typeof albumObj.title === "string" ? albumObj.title.trim() : "";
    const durSec = typeof raw.duration === "number" && raw.duration > 0 ? Math.round(raw.duration) : undefined;
    const dzId = raw.id !== undefined ? String(raw.id) : `${title}-${artist}`;
    out.push({
      id: `deezer:${dzId}`,
      kind: "song",
      source: "Deezer",
      title,
      artist,
      subtitle: album || undefined,
      suggested_query: `${title} — ${artist}`,
      external_url: externalUrl,
      duration_sec: durSec,
    });
  }
  return out;
}

async function fetchImslpPreview(cleanQ: string): Promise<SearchPreviewCandidate[]> {
  const url = `https://imslp.org/api.php?action=query&list=search&srsearch=${encodeURIComponent(cleanQ)}&srlimit=3&format=json`;
  const res = await fetch(url, {
    headers: { "User-Agent": PREVIEW_USER_AGENT, Accept: "application/json" },
    signal: AbortSignal.timeout(PREVIEW_TIMEOUT_MS),
    cf: PREVIEW_CACHE_INIT,
  });
  if (!res.ok) {
    console.warn(
      JSON.stringify({ message: "preview upstream non-ok", source: "imslp", status: res.status }),
    );
    await cancelUnusedBody(res);
    return [];
  }
  const data = (await res.json()) as { query?: { search?: unknown } };
  const items = Array.isArray(data.query?.search) ? data.query.search : [];
  const out: SearchPreviewCandidate[] = [];
  for (const raw of items) {
    if (!isPlainRecord(raw)) continue;
    const pageTitle = typeof raw.title === "string" ? raw.title.trim() : "";
    if (!pageTitle || pageTitle.toLowerCase().startsWith("category:")) continue;
    const pageUrl = `https://imslp.org/wiki/${encodeURIComponent(pageTitle.replace(/ /g, "_"))}`;
    out.push({
      id: `imslp:${pageTitle}`,
      kind: "sheet_catalog",
      source: "IMSLP",
      title: pageTitle,
      artist: "Public-domain score catalog",
      subtitle: "IMSLP wiki entry",
      external_url: pageUrl,
    });
    if (out.length >= 2) break;
  }
  return out;
}

async function fetchGitHubPreview(cleanQ: string): Promise<SearchPreviewCandidate[]> {
  const ghQuery = `${cleanQ} musicxml OR midi OR piano`;
  const url = `https://api.github.com/search/repositories?q=${encodeURIComponent(ghQuery)}&per_page=3`;
  const res = await fetch(url, {
    headers: {
      "User-Agent": PREVIEW_USER_AGENT,
      Accept: "application/vnd.github+json",
    },
    signal: AbortSignal.timeout(PREVIEW_TIMEOUT_MS),
  });
  if (!res.ok) {
    await cancelUnusedBody(res);
    return [];
  }
  const data = (await res.json()) as { items?: unknown };
  if (!Array.isArray(data.items)) return [];
  const qToks = previewTokens(cleanQ);
  const out: SearchPreviewCandidate[] = [];
  for (const raw of data.items) {
    if (!isPlainRecord(raw)) continue;
    const fullName = typeof raw.full_name === "string" ? raw.full_name.trim() : "";
    const htmlUrl = typeof raw.html_url === "string" ? raw.html_url.trim() : "";
    const desc = typeof raw.description === "string" ? raw.description.trim() : "";
    if (!fullName || !isValidHttpUrl(htmlUrl)) continue;
    const hay = `${fullName} ${desc}`.toLowerCase();
    if (qToks.length > 0 && !qToks.some((t) => hay.includes(t))) continue;
    out.push({
      id: `github:${fullName}`,
      kind: "sheet_catalog",
      source: "GitHub",
      title: fullName,
      artist: "Public repository",
      subtitle: desc || "Check for .musicxml / .mid / .pdf files",
      external_url: htmlUrl,
    });
    if (out.length >= 2) break;
  }
  return out;
}

function rankSongCandidates(cleanQ: string, songs: SearchPreviewCandidate[]): SearchPreviewCandidate[] {
  const qLow = cleanQ.toLowerCase();
  const qTokens = previewTokens(cleanQ);
  const seen = new Set<string>();
  const deduped: Array<{ score: number; item: SearchPreviewCandidate }> = [];

  for (const item of songs) {
    const key = `${normKey(item.title)}::${normKey(item.artist)}`;
    if (seen.has(key)) continue;
    seen.add(key);

    const tLow = item.title.toLowerCase();
    const hay = `${tLow} ${item.artist.toLowerCase()}`;
    let score = 0;
    if (qLow === tLow || qLow.startsWith(`${tLow} `) || qLow.includes(` ${tLow}`)) {
      score += 4;
    }
    if (tLow.length >= 2 && qLow.includes(tLow)) {
      score += 3;
    }
    for (const tok of qTokens) {
      if (hay.includes(tok)) score += 1;
    }
    if (PREVIEW_KARAOKE_PENALTY_RE.test(hay)) {
      score -= 3;
    }
    if (item.source === "iTunes") score += 0.2;
    deduped.push({ score, item });
  }

  deduped.sort((a, b) => b.score - a.score);
  return deduped.slice(0, 4).map((entry) => entry.item);
}

async function handlePreviewRequest(request: Request, env: Env): Promise<Response> {
  const actor = await resolveRequestActor(request, env);
  if (!actor) {
    return jsonResponse({ error: "Authentication required" }, 401);
  }

  const body = await readBoundedJson(request, MAX_REQUEST_BODY_BYTES);
  if (!body.ok) return jsonResponse({ error: body.error }, body.status);

  let query = "";
  if (body.data.query !== undefined && body.data.query !== null) {
    if (typeof body.data.query !== "string") {
      return jsonResponse({ error: "query must be a string" }, 400);
    }
    query = sanitizeText(body.data.query, true);
    if (query.length > 200) {
      return jsonResponse({ error: "query must be 200 characters or fewer" }, 400);
    }
  }

  let sourceUrl = "";
  if (body.data.source_url !== undefined && body.data.source_url !== null) {
    if (typeof body.data.source_url !== "string") {
      return jsonResponse({ error: "source_url must be a string" }, 400);
    }
    const cleaned = sanitizeText(body.data.source_url, true);
    if (cleaned.length > 0) {
      if (cleaned.length > 1000 || !isValidHttpUrl(cleaned)) {
        return jsonResponse({ error: "source_url must be a valid http or https URL" }, 400);
      }
      sourceUrl = cleaned;
    }
  }

  if (query.length < 2 && !sourceUrl) {
    return jsonResponse({ error: "Provide a song query (2+ chars) or a valid URL" }, 400);
  }

  const cleanQ = cleanPreviewQuery(query);
  const urlTasks: Promise<SearchPreviewCandidate[]>[] = [];
  const songTasks: Promise<SearchPreviewCandidate[]>[] = [];
  const catalogTasks: Promise<SearchPreviewCandidate[]>[] = [];

  if (sourceUrl) {
    urlTasks.push(fetchYouTubeOEmbedPreview(sourceUrl));
    urlTasks.push(Promise.resolve(buildDirectSheetPreview(sourceUrl, cleanQ || query)));
  }
  if (cleanQ.length >= 2) {
    songTasks.push(fetchItunesPreview(cleanQ));
    songTasks.push(fetchDeezerPreview(cleanQ));
    catalogTasks.push(fetchImslpPreview(cleanQ));
    catalogTasks.push(fetchGitHubPreview(cleanQ));
  }

  const allSettled = await Promise.allSettled([...urlTasks, ...songTasks, ...catalogTasks]);
  const extract = (idx: number): SearchPreviewCandidate[] => {
    const res = allSettled[idx];
    if (!res) return [];
    if (res.status === "rejected") {
      console.warn(
        JSON.stringify({
          message: "preview upstream failed",
          task_index: idx,
          error: res.reason instanceof Error ? res.reason.message : String(res.reason),
        }),
      );
      return [];
    }
    return res.value;
  };

  let cursor = 0;
  const urlMatches: SearchPreviewCandidate[] = [];
  for (let i = 0; i < urlTasks.length; i += 1) {
    urlMatches.push(...extract(cursor));
    cursor += 1;
  }
  const songMatchesRaw: SearchPreviewCandidate[] = [];
  for (let i = 0; i < songTasks.length; i += 1) {
    songMatchesRaw.push(...extract(cursor));
    cursor += 1;
  }
  const catalogMatches: SearchPreviewCandidate[] = [];
  for (let i = 0; i < catalogTasks.length; i += 1) {
    catalogMatches.push(...extract(cursor));
    cursor += 1;
  }

  const candidates = [
    ...urlMatches,
    ...rankSongCandidates(cleanQ || query, songMatchesRaw),
    ...catalogMatches.slice(0, 2),
  ].slice(0, 8);

  const ytSearchTerm = `${cleanQ || query} piano cover`.trim();
  const youtubeSearchUrl = `https://www.youtube.com/results?search_query=${encodeURIComponent(ytSearchTerm)}`;

  return jsonResponse(
    {
      query: cleanQ || query,
      candidates,
      youtube_search_url: youtubeSearchUrl,
    },
    200,
  );
}

async function handleGetRequests(request: Request, env: Env): Promise<Response> {
  const actor = await resolveRequestActor(request, env);
  if (!actor) {
    return jsonResponse({ error: "Authentication required" }, 401);
  }

  const result = await env.DB.prepare(
    `SELECT ${REQUEST_PUBLIC_COLUMNS} FROM requests ORDER BY created_at DESC LIMIT 25`,
  ).all<RequestRow>();

  return jsonResponse({ requests: result.results }, 200);
}

async function handleCreateRequest(request: Request, env: Env): Promise<Response> {
  const actor = await resolveRequestActor(request, env);
  if (!actor) {
    return jsonResponse({ error: "Authentication required" }, 401);
  }

  const body = await readBoundedJson(request, MAX_REQUEST_BODY_BYTES);
  if (!body.ok) return jsonResponse({ error: body.error }, body.status);

  const rawQuery = body.data.query;
  if (typeof rawQuery !== "string") {
    return jsonResponse({ error: "query is required (2-200 characters)" }, 400);
  }
  const query = sanitizeText(rawQuery, true);
  if (query.length < 2 || query.length > 200) {
    return jsonResponse({ error: "query must be between 2 and 200 characters" }, 400);
  }

  let artist: string | null = null;
  if (body.data.artist !== undefined && body.data.artist !== null) {
    if (typeof body.data.artist !== "string") {
      return jsonResponse({ error: "artist must be a string" }, 400);
    }
    const cleaned = sanitizeText(body.data.artist, true);
    if (cleaned.length > 120) {
      return jsonResponse({ error: "artist must be 120 characters or fewer" }, 400);
    }
    artist = cleaned.length > 0 ? cleaned : null;
  }

  let sourceUrl: string | null = null;
  if (body.data.source_url !== undefined && body.data.source_url !== null) {
    if (typeof body.data.source_url !== "string") {
      return jsonResponse({ error: "source_url must be a string" }, 400);
    }
    const cleaned = sanitizeText(body.data.source_url, true);
    if (cleaned.length > 0) {
      if (cleaned.length > 1000 || !isValidHttpUrl(cleaned)) {
        return jsonResponse({ error: "source_url must be a valid http or https URL" }, 400);
      }
      sourceUrl = cleaned;
    }
  }

  let notes: string | null = null;
  if (body.data.notes !== undefined && body.data.notes !== null) {
    if (typeof body.data.notes !== "string") {
      return jsonResponse({ error: "notes must be a string" }, 400);
    }
    const cleaned = sanitizeText(body.data.notes, false);
    if (cleaned.length > 300) {
      return jsonResponse({ error: "notes must be 300 characters or fewer" }, 400);
    }
    notes = cleaned.length > 0 ? cleaned : null;
  }

  let sheetOnly = 0;
  if (body.data.sheet_only !== undefined && body.data.sheet_only !== null) {
    if (typeof body.data.sheet_only !== "boolean") {
      return jsonResponse({ error: "sheet_only must be a boolean" }, 400);
    }
    sheetOnly = body.data.sheet_only ? 1 : 0;
  }

  const salt = env.PIANO_COVER_SESSION_SECRET ?? env.PIANO_COVER_ADMIN_TOKEN ?? "piano-cover";
  const clientIpHash = await hashClientIp(request, salt, "request");
  const oneHourAgo = new Date(Date.now() - 60 * 60 * 1000).toISOString();

  const [ipCount, queuedCount] = await Promise.all([
    env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM requests WHERE client_ip_hash = ? AND created_at >= ?",
    )
      .bind(clientIpHash, oneHourAgo)
      .first<{ cnt: number }>(),
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM requests WHERE status = 'queued'").first<{
      cnt: number;
    }>(),
  ]);

  const isAdminActor = actor.kind === "admin-token" || actor.user?.role === "admin";
  const ipHourlyLimit = isAdminActor ? RATE_LIMIT_ADMIN_IP_PER_HOUR : RATE_LIMIT_IP_PER_HOUR;

  if ((ipCount?.cnt ?? 0) >= ipHourlyLimit) {
    return jsonResponse(
      { error: `Rate limit exceeded (max ${ipHourlyLimit} requests per hour). Please try again later.` },
      429,
    );
  }
  if ((queuedCount?.cnt ?? 0) >= RATE_LIMIT_GLOBAL_QUEUED) {
    return jsonResponse(
      { error: "The request queue is currently full (20 queued). Please try again shortly." },
      429,
    );
  }

  const id = crypto.randomUUID();
  const now = new Date().toISOString();
  const initialStage = sheetOnly ? "Queued (sheet music only)" : "Queued for processing";
  const row = await env.DB.prepare(
    `INSERT INTO requests (
       id, query, artist, source_url, notes, sheet_only, status, stage_message,
       requested_by, client_ip_hash, created_at, updated_at
     ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)
     RETURNING ${REQUEST_PUBLIC_COLUMNS}`,
  )
    .bind(id, query, artist, sourceUrl, notes, sheetOnly, initialStage, actor.actor, clientIpHash, now, now)
    .first<RequestRow>();

  return jsonResponse({ request: row }, 201);
}

async function handleAdminClaimRequest(env: Env): Promise<Response> {
  const now = new Date().toISOString();
  const staleCutoff = new Date(Date.now() - STALE_CLAIM_MINUTES * 60 * 1000).toISOString();

  const placeholders = IN_FLIGHT_STATUSES.map(() => "?").join(", ");
  const claimed = await env.DB.prepare(
    `UPDATE requests
     SET status = 'claimed',
         stage_message = 'Claimed by worker',
         error_message = NULL,
         completed_at = NULL,
         started_at = ?,
         updated_at = ?
     WHERE id = (
       SELECT id FROM requests
       WHERE status = 'queued'
          OR (status IN (${placeholders}) AND COALESCE(updated_at, started_at, created_at) < ?)
       ORDER BY CASE WHEN status = 'queued' THEN 0 ELSE 1 END ASC, created_at ASC
       LIMIT 1
     )
     RETURNING ${REQUEST_PUBLIC_COLUMNS}`,
  )
    .bind(now, now, ...IN_FLIGHT_STATUSES, staleCutoff)
    .first<RequestRow>();

  if (!claimed) {
    return emptyNoStore(204);
  }
  return jsonResponse({ request: claimed }, 200);
}

async function handleAdminGetRequest(env: Env, reqId: string): Promise<Response> {
  if (!REQUEST_ID_RE.test(reqId)) {
    return jsonResponse({ error: "Invalid request id" }, 400);
  }
  const row = await env.DB.prepare(
    `SELECT ${REQUEST_PUBLIC_COLUMNS} FROM requests WHERE id = ? LIMIT 1`,
  )
    .bind(reqId)
    .first<RequestRow>();
  if (!row) {
    return jsonResponse({ error: "Request not found" }, 404);
  }
  return jsonResponse({ request: row }, 200);
}

async function handleAdminPatchRequest(request: Request, env: Env, reqId: string): Promise<Response> {
  if (!REQUEST_ID_RE.test(reqId)) {
    return jsonResponse({ error: "Invalid request id" }, 400);
  }

  const body = await readBoundedJson(request, MAX_REQUEST_BODY_BYTES);
  if (!body.ok) return jsonResponse({ error: body.error }, body.status);

  const updates: string[] = [];
  const params: Array<string | null> = [];
  const data = body.data;

  if (Object.prototype.hasOwnProperty.call(data, "status")) {
    if (typeof data.status !== "string" || !ALLOWED_REQUEST_STATUSES.has(data.status)) {
      return jsonResponse({ error: "Invalid status value" }, 400);
    }
    updates.push("status = ?");
    params.push(data.status);
  }

  const nullableTextLimits: ReadonlyArray<readonly [string, number, boolean]> = [
    ["stage_message", 400, true],
    ["source_kind", 64, true],
    ["error_message", 1000, false],
    ["song_title", 200, true],
    ["artist", 120, true],
    ["completed_at", 64, true],
  ];

  for (const [field, maxLen, collapse] of nullableTextLimits) {
    if (!Object.prototype.hasOwnProperty.call(data, field)) continue;
    const raw = data[field];
    if (raw === null) {
      updates.push(`${field} = ?`);
      params.push(null);
      continue;
    }
    if (typeof raw !== "string") {
      return jsonResponse({ error: `${field} must be a string or null` }, 400);
    }
    const cleaned = sanitizeText(raw, collapse);
    if (cleaned.length > maxLen) {
      return jsonResponse({ error: `${field} must be ${maxLen} characters or fewer` }, 400);
    }
    updates.push(`${field} = ?`);
    params.push(cleaned.length > 0 ? cleaned : null);
  }

  if (Object.prototype.hasOwnProperty.call(data, "track_id")) {
    const raw = data.track_id;
    if (raw === null) {
      updates.push("track_id = ?");
      params.push(null);
    } else if (typeof raw === "string" && TRACK_ID_RE.test(raw.trim())) {
      updates.push("track_id = ?");
      params.push(raw.trim());
    } else {
      return jsonResponse({ error: "Invalid track_id" }, 400);
    }
  }

  const now = new Date().toISOString();
  updates.push("updated_at = ?");
  params.push(now);
  params.push(reqId);

  const row = await env.DB.prepare(
    `UPDATE requests SET ${updates.join(", ")} WHERE id = ? RETURNING ${REQUEST_PUBLIC_COLUMNS}`,
  )
    .bind(...params)
    .first<RequestRow>();

  if (!row) {
    return jsonResponse({ error: "Request not found" }, 404);
  }
  return jsonResponse({ request: row }, 200);
}

async function handleAdminDeleteRequest(env: Env, reqId: string): Promise<Response> {
  if (!REQUEST_ID_RE.test(reqId)) {
    return jsonResponse({ error: "Invalid request id" }, 400);
  }
  const deleted = await env.DB.prepare("DELETE FROM requests WHERE id = ? RETURNING id")
    .bind(reqId)
    .first<{ id: string }>();
  if (!deleted) {
    return jsonResponse({ error: "Request not found" }, 404);
  }
  return jsonResponse({ ok: true, id: deleted.id }, 200);
}

async function handleAdminPutMedia(
  request: Request,
  env: Env,
  trackId: string,
  filename: string,
): Promise<Response> {
  if (!TRACK_ID_RE.test(trackId)) {
    return jsonResponse({ error: "Invalid track_id" }, 400);
  }
  if (!MEDIA_FILENAME_RE.test(filename) || filename.includes("..")) {
    return jsonResponse({ error: "Invalid filename" }, 400);
  }
  if (!request.body) {
    return jsonResponse({ error: "Empty upload body" }, 400);
  }

  const contentType = getMediaContentType(filename) ?? "application/octet-stream";
  const key = `media/${trackId}/${filename}`;
  const declaredLenHeader = request.headers.get("Content-Length");
  const declaredLen = declaredLenHeader ? Number.parseInt(declaredLenHeader, 10) : NaN;

  if (Number.isFinite(declaredLen) && declaredLen <= 0) {
    return jsonResponse({ error: "Empty upload body" }, 400);
  }
  if (Number.isFinite(declaredLen) && declaredLen > MAX_UPLOAD_BYTES) {
    return jsonResponse({ error: "File exceeds 25 MiB limit" }, 413);
  }

  let stored: R2Object | null;
  if (Number.isFinite(declaredLen) && declaredLen > 0) {
    // Known Content-Length allows direct zero-buffer streaming into R2.
    stored = await env.MEDIA_BUCKET.put(key, request.body, {
      httpMetadata: {
        contentType,
        cacheControl: "public, max-age=86400",
      },
    });
  } else {
    // Chunked transfer without Content-Length requires a bounded buffer for R2 put.
    const bytes = await readBoundedBytes(request, MAX_UPLOAD_BYTES);
    if (bytes === "too_large") {
      return jsonResponse({ error: "File exceeds 25 MiB limit" }, 413);
    }
    if (bytes.byteLength === 0) {
      return jsonResponse({ error: "Empty upload body" }, 400);
    }
    stored = await env.MEDIA_BUCKET.put(key, bytes, {
      httpMetadata: {
        contentType,
        cacheControl: "public, max-age=86400",
      },
    });
  }

  if (!stored) {
    return jsonResponse({ error: "Failed to store object" }, 500);
  }
  return jsonResponse({ ok: true, key, size: stored.size }, 200);
}

async function handleAdminUpsertTrack(request: Request, env: Env): Promise<Response> {
  const body = await readBoundedJson(request, MAX_TRACK_BODY_BYTES);
  if (!body.ok) return jsonResponse({ error: body.error }, body.status);

  const manifest = validateTrackManifest(body.data);
  if (!manifest) {
    return jsonResponse({ error: "Invalid 19-key Track manifest" }, 400);
  }

  const now = new Date().toISOString();
  await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO tracks (id, manifest_json, created_at)
       VALUES (?, ?, ?)
       ON CONFLICT(id) DO UPDATE SET manifest_json = excluded.manifest_json`,
    ).bind(manifest.id, JSON.stringify(manifest), now),
    env.DB.prepare("DELETE FROM deleted_tracks WHERE id = ?").bind(manifest.id),
  ]);

  return jsonResponse({ ok: true, id: manifest.id }, 200);
}

async function deleteTrackById(
  request: Request,
  env: Env,
  trackId: string,
  deletedBy: string,
): Promise<Response> {
  if (!TRACK_ID_RE.test(trackId)) {
    return jsonResponse({ error: "Invalid track_id" }, 400);
  }

  const prefix = `media/${trackId}/`;
  let cursor: string | undefined;
  let deletedR2Objects = 0;

  while (true) {
    const listed = await env.MEDIA_BUCKET.list({ prefix, cursor, limit: 1000 });
    if (listed.objects.length > 0) {
      await env.MEDIA_BUCKET.delete(listed.objects.map((obj) => obj.key));
      deletedR2Objects += listed.objects.length;
    }
    if (!listed.truncated || !listed.cursor) break;
    cursor = listed.cursor;
  }

  const deletedRow = await env.DB.prepare("DELETE FROM tracks WHERE id = ? RETURNING id")
    .bind(trackId)
    .first<{ id: string }>();

  const staticTracks = await loadStaticTracks(request, env);
  const isStatic = staticTracks.some((t) => t.id === trackId);

  if (isStatic) {
    const alreadyTombstoned = await env.DB.prepare(
      "SELECT id FROM deleted_tracks WHERE id = ? LIMIT 1",
    )
      .bind(trackId)
      .first<{ id: string }>();
    if (!deletedRow && deletedR2Objects === 0 && alreadyTombstoned) {
      return jsonResponse({ error: "Track not found" }, 404);
    }
    const now = new Date().toISOString();
    await env.DB.prepare(
      `INSERT INTO deleted_tracks (id, deleted_at, deleted_by)
       VALUES (?, ?, ?)
       ON CONFLICT(id) DO UPDATE SET
         deleted_at = excluded.deleted_at,
         deleted_by = excluded.deleted_by`,
    )
      .bind(trackId, now, deletedBy)
      .run();
  } else if (!deletedRow && deletedR2Objects === 0) {
    return jsonResponse({ error: "Track not found" }, 404);
  }

  await env.DB.prepare("UPDATE requests SET track_id = NULL WHERE track_id = ?")
    .bind(trackId)
    .run();

  return jsonResponse(
    { ok: true, id: trackId, deleted_r2_objects: deletedR2Objects, tombstoned: isStatic },
    200,
  );
}

async function handleDeleteTrack(
  request: Request,
  env: Env,
  trackId: string,
): Promise<Response> {
  const actor = await resolveRequestActor(request, env);
  if (!actor) {
    return jsonResponse({ error: "Authentication required" }, 401);
  }
  if (actor.kind === "session" && actor.user?.role !== "admin") {
    return jsonResponse({ error: "Admin privileges required" }, 403);
  }
  return deleteTrackById(request, env, trackId, actor.actor);
}

async function handleAdminDeleteTrack(
  request: Request,
  env: Env,
  trackId: string,
): Promise<Response> {
  return deleteTrackById(request, env, trackId, "admin-token");
}

async function handleAdminUpsertUser(request: Request, env: Env): Promise<Response> {
  const body = await readBoundedJson(request, MAX_AUTH_BODY_BYTES);
  if (!body.ok) return jsonResponse({ error: body.error }, body.status);

  const rawUsername = body.data.username;
  const rawPassword = body.data.password;
  const rawRole = body.data.role;

  if (typeof rawUsername !== "string") {
    return jsonResponse({ error: "username is required" }, 400);
  }
  const username = sanitizeText(rawUsername, true).toLowerCase();
  if (!USERNAME_RE.test(username)) {
    return jsonResponse({ error: "username must match ^[a-z0-9][a-z0-9._-]{1,39}$" }, 400);
  }

  if (typeof rawPassword !== "string" || rawPassword.length < 8 || rawPassword.length > 200) {
    return jsonResponse({ error: "password must be between 8 and 200 characters" }, 400);
  }

  let role: "admin" | "user" = "user";
  if (rawRole !== undefined && rawRole !== null) {
    if (rawRole !== "user" && rawRole !== "admin") {
      return jsonResponse({ error: "role must be 'user' or 'admin'" }, 400);
    }
    role = rawRole;
  }

  const passwordHash = await hashPassword(rawPassword);
  const now = new Date().toISOString();
  const id = crypto.randomUUID();

  await env.DB.prepare(
    `INSERT INTO users (id, username, password_hash, role, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?)
     ON CONFLICT(username) DO UPDATE SET
       password_hash = excluded.password_hash,
       role = excluded.role,
       updated_at = excluded.updated_at`,
  )
    .bind(id, username, passwordHash, role, now, now)
    .run();

  return jsonResponse({ ok: true, username, role }, 200);
}

async function handleAdminDeleteUser(env: Env, rawUsername: string): Promise<Response> {
  const username = rawUsername.trim().toLowerCase();
  if (!USERNAME_RE.test(username)) {
    return jsonResponse({ error: "Invalid username" }, 400);
  }
  const deleted = await env.DB.prepare("DELETE FROM users WHERE LOWER(username) = LOWER(?) RETURNING username")
    .bind(username)
    .first<{ username: string }>();
  if (!deleted) {
    return jsonResponse({ error: "User not found" }, 404);
  }
  return jsonResponse({ ok: true, username: deleted.username }, 200);
}

function safeDecodeSegment(value: string): string | null {
  try {
    return decodeURIComponent(value);
  } catch {
    return null;
  }
}

async function routeApi(request: Request, env: Env, ctx: ExecutionContext, url: URL): Promise<Response> {
  const { pathname } = url;
  const method = request.method.toUpperCase();

  // Public track catalog
  if (pathname === "/api/tracks") {
    if (method !== "GET") return methodNotAllowed("GET");
    return handleGetTracks(request, env);
  }

  // Delete track (admin session cookie OR Bearer admin token)
  const trackMatch = /^\/api\/tracks\/([^/]+)$/.exec(pathname);
  if (trackMatch) {
    if (method !== "DELETE") return methodNotAllowed("DELETE");
    const trackId = safeDecodeSegment(trackMatch[1]);
    if (!trackId) return jsonResponse({ error: "Invalid track_id" }, 400);
    return handleDeleteTrack(request, env, trackId);
  }

  // Auth endpoints
  if (pathname === "/api/auth/me") {
    if (method !== "GET") return methodNotAllowed("GET");
    return handleAuthMe(request, env);
  }
  if (pathname === "/api/auth/login") {
    if (method !== "POST") return methodNotAllowed("POST");
    return handleAuthLogin(request, env, ctx);
  }
  if (pathname === "/api/auth/logout") {
    if (method !== "POST") return methodNotAllowed("POST");
    return handleAuthLogout();
  }

  // Authenticated song-request endpoints (session cookie OR Bearer admin token)
  if (pathname === "/api/requests") {
    if (method === "GET") return handleGetRequests(request, env);
    if (method === "POST") return handleCreateRequest(request, env);
    return methodNotAllowed("GET, POST");
  }
  if (pathname === "/api/requests/preview") {
    if (method !== "POST") return methodNotAllowed("POST");
    return handlePreviewRequest(request, env);
  }

  // Admin endpoints (strict Bearer token required before parameter checks)
  if (pathname.startsWith("/api/admin/")) {
    const isAdmin = await verifyBearerAdminToken(request, env);
    if (!isAdmin) {
      return jsonResponse({ error: "Unauthorized" }, 401, {
        "WWW-Authenticate": "Bearer",
      });
    }

    if (pathname === "/api/admin/requests/claim") {
      if (method !== "POST") return methodNotAllowed("POST");
      return handleAdminClaimRequest(env);
    }

    const adminRequestMatch = /^\/api\/admin\/requests\/([^/]+)$/.exec(pathname);
    if (adminRequestMatch) {
      const reqId = safeDecodeSegment(adminRequestMatch[1]);
      if (!reqId) return jsonResponse({ error: "Invalid request id" }, 400);
      if (method === "GET") return handleAdminGetRequest(env, reqId);
      if (method === "PATCH") return handleAdminPatchRequest(request, env, reqId);
      if (method === "DELETE") return handleAdminDeleteRequest(env, reqId);
      return methodNotAllowed("GET, PATCH, DELETE");
    }

    const adminMediaMatch = /^\/api\/admin\/media\/([^/]+)\/([^/]+)$/.exec(pathname);
    if (adminMediaMatch) {
      if (method !== "PUT") return methodNotAllowed("PUT");
      const trackId = safeDecodeSegment(adminMediaMatch[1]);
      const filename = safeDecodeSegment(adminMediaMatch[2]);
      if (!trackId || !filename) return jsonResponse({ error: "Invalid media path" }, 400);
      return handleAdminPutMedia(request, env, trackId, filename);
    }

    if (pathname === "/api/admin/tracks") {
      if (method !== "POST") return methodNotAllowed("POST");
      return handleAdminUpsertTrack(request, env);
    }

    const adminTrackMatch = /^\/api\/admin\/tracks\/([^/]+)$/.exec(pathname);
    if (adminTrackMatch) {
      if (method !== "DELETE") return methodNotAllowed("DELETE");
      const trackId = safeDecodeSegment(adminTrackMatch[1]);
      if (!trackId) return jsonResponse({ error: "Invalid track_id" }, 400);
      return handleAdminDeleteTrack(request, env, trackId);
    }

    if (pathname === "/api/admin/users") {
      if (method !== "POST") return methodNotAllowed("POST");
      return handleAdminUpsertUser(request, env);
    }

    const adminUserMatch = /^\/api\/admin\/users\/([^/]+)$/.exec(pathname);
    if (adminUserMatch) {
      if (method !== "DELETE") return methodNotAllowed("DELETE");
      const username = safeDecodeSegment(adminUserMatch[1]);
      if (!username) return jsonResponse({ error: "Invalid username" }, 400);
      return handleAdminDeleteUser(env, username);
    }
  }

  return jsonResponse({ error: "Not found" }, 404);
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);

    try {
      if (url.pathname.startsWith("/api/")) {
        return await routeApi(request, env, ctx, url);
      }

      if (url.pathname.startsWith("/media/")) {
        const mediaKey = parseMediaKey(url.pathname);
        if (!mediaKey) {
          return env.ASSETS.fetch(request);
        }

        if (request.method !== "GET" && request.method !== "HEAD") {
          return new Response("Method Not Allowed", {
            status: 405,
            headers: { Allow: "GET, HEAD" },
          });
        }

        const tombstoned = await env.DB.prepare(
          "SELECT id FROM deleted_tracks WHERE id = ? LIMIT 1",
        )
          .bind(mediaKey.trackId)
          .first<{ id: string }>();
        if (tombstoned) {
          return new Response("Not Found", {
            status: 404,
            headers: NO_STORE_HEADERS,
          });
        }

        const defaultContentType = getMediaContentType(mediaKey.filename) ?? "application/octet-stream";

        // Check R2 first for dynamically published tracks; fall back to Static Assets.
        const r2Response = await handleR2Media(request, env, mediaKey.r2Key, defaultContentType);
        if (r2Response) {
          return r2Response;
        }

        if (defaultContentType === "audio/mpeg" || defaultContentType === "video/mp4") {
          return await handleAssetRangeMedia(request, env, defaultContentType);
        }

        return env.ASSETS.fetch(request);
      }

      return env.ASSETS.fetch(request);
    } catch (error) {
      console.error(
        JSON.stringify({
          message: "worker fetch failed",
          path: url.pathname,
          method: request.method,
          error: error instanceof Error ? error.message : String(error),
        }),
      );
      if (url.pathname.startsWith("/api/")) {
        return jsonResponse({ error: "Internal Server Error" }, 500);
      }
      return new Response("Internal Server Error", { status: 500 });
    }
  },
} satisfies ExportedHandler<Env>;
