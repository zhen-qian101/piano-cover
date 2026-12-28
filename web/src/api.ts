import type {
  AuthMeResponse,
  AuthUser,
  CoverRequest,
  CreateCoverRequestPayload,
  RequestStatus,
  SearchPreviewCandidate,
  SearchPreviewResponse,
  Track,
} from "./types";

export const REPO_URL = "https://github.com/zhen-qian101/piano-cover";
export const DOC_LINKS: ReadonlyArray<{ label: string; href: string }> = [
  { label: "GitHub", href: REPO_URL },
  { label: "docs/RESEARCH.md", href: `${REPO_URL}/blob/main/docs/RESEARCH.md` },
  {
    label: "docs/VIDEO_AND_AUDIO_RENDERING.md",
    href: `${REPO_URL}/blob/main/docs/VIDEO_AND_AUDIO_RENDERING.md`,
  },
  {
    label: "docs/GOOGLE_FLOW_FEASIBILITY.md",
    href: `${REPO_URL}/blob/main/docs/GOOGLE_FLOW_FEASIBILITY.md`,
  },
];

export const THEME_STORAGE_KEY = "piano-cover-theme";
export const REQUEST_POLL_INTERVAL_MS = 5000;

export const ACTIVE_REQUEST_STATUSES: ReadonlySet<RequestStatus> = new Set([
  "queued",
  "claimed",
  "searching_sheet",
  "converting",
  "uploading",
]);

export const REQUEST_STATUS_LABELS: Record<RequestStatus, string> = {
  queued: "queued",
  claimed: "claimed",
  searching_sheet: "searching sheet",
  converting: "converting",
  uploading: "uploading",
  completed: "ready",
  failed: "failed",
};

export const PROGRESS_STEPS = ["Queued", "Sheet", "Convert", "Upload", "Ready"] as const;

export interface RequestProgress {
  percent: number;
  stepIndex: number;
  isActive: boolean;
  isFailed: boolean;
  isDone: boolean;
}

export function getRequestProgress(req: CoverRequest): RequestProgress {
  if (req.status === "completed") {
    return { percent: 100, stepIndex: 4, isActive: false, isFailed: false, isDone: true };
  }
  if (req.status === "failed") {
    return { percent: 100, stepIndex: -1, isActive: false, isFailed: true, isDone: false };
  }
  if (req.status === "queued") {
    return { percent: 10, stepIndex: 0, isActive: true, isFailed: false, isDone: false };
  }
  if (req.status === "claimed") {
    return { percent: 16, stepIndex: 1, isActive: true, isFailed: false, isDone: false };
  }
  if (req.status === "searching_sheet") {
    return { percent: 24, stepIndex: 1, isActive: true, isFailed: false, isDone: false };
  }
  if (req.status === "uploading") {
    return { percent: 95, stepIndex: 3, isActive: true, isFailed: false, isDone: false };
  }

  // Map every live `converting` stage_message milestone from fulfill_request.py strictly
  // monotonically (checked by stage prefix/intent first so song titles with "Sheet"/"Video"
  // never hijack the bar).
  const msg = (req.stage_message ?? "").trim().toLowerCase();
  let percent = 56;
  if (msg.startsWith("searching for solo piano")) {
    percent = 30;
  } else if (msg.startsWith("fetching ") || msg.startsWith("downloading ")) {
    percent = 36;
  } else if (msg.startsWith("recognizing ") || msg.includes("omr") || msg.includes("homr")) {
    percent = 40;
  } else if (
    msg.startsWith("separating ") ||
    msg.includes("roformer") ||
    msg.includes("demucs")
  ) {
    percent = 44;
  } else if (msg.startsWith("tracking ")) {
    percent = 50;
  } else if (msg.startsWith("aligning ") || msg.includes("lyric") || msg.includes("syllable")) {
    percent = 54;
  } else if (
    msg.startsWith("transcribing ") ||
    msg.includes("transkun") ||
    msg.includes("swiftf0") ||
    msg.includes("torchfcpe")
  ) {
    percent = 58;
  } else if (
    msg.startsWith("arranging ") ||
    msg.startsWith("composing ") ||
    msg.startsWith("generating ") ||
    msg.includes("pop2piano")
  ) {
    percent = 65;
  } else if (
    msg.startsWith("blending ") ||
    msg.includes("symupe") ||
    msg.includes("pianoflow") ||
    msg.includes("expressive")
  ) {
    percent = 70;
  } else if (msg.startsWith("engraving ") || msg.includes("engrav") || msg.includes("svg")) {
    percent = 74;
  } else if (
    msg.startsWith("rendering stereo") ||
    msg.includes("piano audio") ||
    msg.includes("synth")
  ) {
    percent = 80;
  } else if (
    msg.startsWith("rendering glowing") ||
    msg.includes("piano video") ||
    msg.includes("mp4")
  ) {
    percent = 88;
  }
  return { percent, stepIndex: 2, isActive: true, isFailed: false, isDone: false };
}

const KNOWN_STATUSES: ReadonlySet<string> = new Set<RequestStatus>([
  "queued",
  "claimed",
  "searching_sheet",
  "converting",
  "uploading",
  "completed",
  "failed",
]);

export function sanitizeUrl(url: string | undefined | null): string {
  if (!url || typeof url !== "string") return "";
  const trimmed = url.trim();
  if (trimmed.startsWith("/") && !trimmed.startsWith("//")) return trimmed;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.href;
    }
  } catch {
    return "";
  }
  return "";
}

export function isHttpUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const whole = Math.floor(seconds);
  const mins = Math.floor(whole / 60);
  const secs = whole % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function formatKey(key: string): string {
  const trimmed = key.trim();
  if (!trimmed) return "—";
  const normalized = trimmed.replace(/b/g, (m, offset: number) => (offset > 0 ? "♭" : m));
  const withSharp = normalized.replace(/#/g, "♯");
  if (/\b(major|minor|maj|min)\b/i.test(withSharp)) return withSharp;
  const minorMatch = /^([A-Ga-g])([♭♯]?)m$/.exec(withSharp);
  if (minorMatch) {
    return `${minorMatch[1].toUpperCase()}${minorMatch[2]} Minor`;
  }
  if (withSharp.length === 1 && withSharp === withSharp.toLowerCase()) {
    return `${withSharp.toUpperCase()} Minor`;
  }
  if (/^[A-G][♭♯]?$/.test(withSharp)) {
    return `${withSharp} Major`;
  }
  return withSharp;
}

export function formatBpm(bpm: number): string {
  if (!Number.isFinite(bpm) || bpm <= 0) return "—";
  return `${Math.round(bpm)} BPM`;
}

export function formatIndex(idx: number): string {
  return String(idx + 1).padStart(2, "0");
}

export function formatTrackTag(track: Track): string {
  const hay = `${track.subtitle} ${track.description}`.toLowerCase();
  if (hay.includes("vocal-forward")) return "Vocal-Forward";
  if (track.style) {
    return track.style
      .split(/[\s_-]+/)
      .filter(Boolean)
      .map((w) => w[0].toUpperCase() + w.slice(1))
      .join(" ");
  }
  return "";
}

export function formatSourceKind(sourceKind: string | null | undefined): string {
  if (!sourceKind) return "";
  if (sourceKind === "sheet_music") return "Sheet Music";
  if (sourceKind === "sheet_music_omr") return "Sheet Music (OMR)";
  if (sourceKind === "solo_piano_transcription") return "Solo Piano (Transkun)";
  if (sourceKind === "audio_vocal_cover") return "Vocal-Forward Cover";
  return sourceKind.replace(/[_-]+/g, " ");
}

export function formatRelativeTime(iso: string | undefined | null): string {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return "";
  const diffSec = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (diffSec < 10) return "just now";
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  return `${diffDay}d ago`;
}

function isValidTrack(value: unknown): value is Track {
  if (!value || typeof value !== "object") return false;
  const t = value as Record<string, unknown>;
  return typeof t.id === "string" && typeof t.title === "string";
}

function isAuthUser(value: unknown): value is AuthUser {
  if (!value || typeof value !== "object") return false;
  const u = value as Record<string, unknown>;
  return typeof u.username === "string" && u.username.length > 0 && typeof u.role === "string";
}

const DEFAULT_ACCESS_LOGIN_URL = "/auth/login?returnTo=%2F%3Frequest%3D1";
const DEFAULT_ACCESS_LOGOUT_URL = "/auth/logout";

function sanitizeSameOriginPath(value: unknown, fallback: string): string {
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim();
  if (!/^\/(?![/\\])[^\u0000-\u001F\u007F\\]*$/.test(trimmed)) return fallback;
  return trimmed;
}

export function redirectToZeroTrustLogin(loginUrl?: string): void {
  window.location.assign(sanitizeSameOriginPath(loginUrl, DEFAULT_ACCESS_LOGIN_URL));
}

export function redirectToZeroTrustLogout(logoutUrl?: string): void {
  window.location.assign(sanitizeSameOriginPath(logoutUrl, DEFAULT_ACCESS_LOGOUT_URL));
}

function isValidCoverRequest(value: unknown): value is CoverRequest {
  if (!value || typeof value !== "object") return false;
  const r = value as Record<string, unknown>;
  return (
    typeof r.id === "string" &&
    typeof r.query === "string" &&
    typeof r.status === "string" &&
    KNOWN_STATUSES.has(r.status)
  );
}

function extractRequestsArray(data: unknown): CoverRequest[] | null {
  if (Array.isArray(data)) {
    return data.filter(isValidCoverRequest);
  }
  if (data && typeof data === "object") {
    const list = (data as Record<string, unknown>).requests;
    if (Array.isArray(list)) {
      return list.filter(isValidCoverRequest);
    }
  }
  return null;
}

async function readErrorMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object") {
      const err = (body as Record<string, unknown>).error;
      if (typeof err === "string" && err.trim()) return err.trim();
      const msg = (body as Record<string, unknown>).message;
      if (typeof msg === "string" && msg.trim()) return msg.trim();
    }
  } catch {
    // Non-JSON error body.
  }
  return "";
}

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function fetchTracksCatalog(): Promise<Track[]> {
  const endpoints = ["/api/tracks", "/media/tracks.json"];
  let lastError: unknown = new Error("Catalog unavailable");
  for (const url of endpoints) {
    try {
      const response = await fetch(url, {
        headers: { Accept: "application/json" },
        cache: url.startsWith("/api/") ? "no-store" : "default",
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status} from ${url}`);
      }
      const data: unknown = await response.json();
      if (!Array.isArray(data)) {
        throw new Error(`Invalid manifest format from ${url}`);
      }
      return data.filter(isValidTrack);
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}

export async function fetchAuthMe(): Promise<AuthMeResponse> {
  const response = await fetch("/api/auth/me", {
    headers: { Accept: "application/json" },
    credentials: "same-origin",
    cache: "no-store",
  });
  if (!response.ok) {
    throw new ApiError(response.status, `HTTP ${response.status}`);
  }
  const data: unknown = await response.json();
  const obj = data && typeof data === "object" ? (data as Record<string, unknown>) : null;
  const configured = typeof obj?.configured === "boolean" ? obj.configured : false;
  const loginUrl = sanitizeSameOriginPath(obj?.login_url, DEFAULT_ACCESS_LOGIN_URL);
  const logoutUrl = sanitizeSameOriginPath(obj?.logout_url, DEFAULT_ACCESS_LOGOUT_URL);
  if (obj?.authenticated && isAuthUser(obj.user)) {
    return {
      authenticated: true,
      user: obj.user,
      provider: "cloudflare-access",
      configured: true,
      loginUrl,
      logoutUrl,
    };
  }
  return {
    authenticated: false,
    user: null,
    provider: "cloudflare-access",
    configured,
    loginUrl,
    logoutUrl,
  };
}

export async function logout(): Promise<string> {
  try {
    const response = await fetch("/api/auth/logout", {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
    });
    if (response.ok) {
      const data: unknown = await response.json();
      const obj = data && typeof data === "object" ? (data as Record<string, unknown>) : null;
      return sanitizeSameOriginPath(obj?.logout_url, DEFAULT_ACCESS_LOGOUT_URL);
    }
  } catch {
    // Redirect to the Access logout endpoint regardless.
  }
  return DEFAULT_ACCESS_LOGOUT_URL;
}

export async function fetchCoverRequests(): Promise<CoverRequest[]> {
  const response = await fetch("/api/requests", {
    headers: { Accept: "application/json" },
    credentials: "same-origin",
    cache: "no-store",
  });
  if (!response.ok) {
    const msg = await readErrorMessage(response);
    throw new ApiError(response.status, msg || `HTTP ${response.status}`);
  }
  const data: unknown = await response.json();
  const list = extractRequestsArray(data);
  if (!list) {
    throw new Error("Invalid request queue format");
  }
  return list;
}

export async function createCoverRequest(
  payload: CreateCoverRequestPayload,
): Promise<CoverRequest | null> {
  const response = await fetch("/api/requests", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    credentials: "same-origin",
    cache: "no-store",
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const msg = await readErrorMessage(response);
    throw new ApiError(response.status, msg || `HTTP ${response.status}`);
  }
  const data: unknown = await response.json();
  if (data && typeof data === "object") {
    const created = (data as Record<string, unknown>).request;
    if (isValidCoverRequest(created)) return created;
  }
  return null;
}

function isValidPreviewCandidate(value: unknown): value is SearchPreviewCandidate {
  if (!value || typeof value !== "object") return false;
  const c = value as Record<string, unknown>;
  return (
    typeof c.id === "string" &&
    typeof c.kind === "string" &&
    typeof c.source === "string" &&
    typeof c.title === "string" &&
    typeof c.artist === "string" &&
    typeof c.external_url === "string"
  );
}

function selectClientItunesCountry(query: string): "JP" | "KR" | "TW" | "US" {
  if (/[\u3040-\u30ff]/.test(query)) return "JP";
  if (/[\uac00-\ud7af]/.test(query)) return "KR";
  if (/[\u4e00-\u9fff]/.test(query)) return "TW";
  return "US";
}

function normPreviewKey(value: string): string {
  return value
    .toLowerCase()
    .replace(/[\s\-–—_'"’“”.,!?()[\]{}【】（）]/g, "");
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

const CLIENT_KARAOKE_PENALTY_RE =
  /(?:[+-]?\d+\s*key\b|原曲歌手|karaoke|8-?bit|noteblock|instrumental|backing\s+track|カラオケ|伴奏)/i;

async function fetchClientItunesFallback(cleanQ: string): Promise<SearchPreviewCandidate[]> {
  const country = selectClientItunesCountry(cleanQ);
  const url = `https://itunes.apple.com/search?term=${encodeURIComponent(cleanQ)}&country=${country}&entity=song&limit=5`;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 3500);
  try {
    const res = await fetch(url, { mode: "cors", signal: controller.signal });
    if (!res.ok) return [];
    const data: unknown = await res.json();
    const results =
      data && typeof data === "object" && Array.isArray((data as Record<string, unknown>).results)
        ? ((data as Record<string, unknown>).results as unknown[])
        : [];
    const out: SearchPreviewCandidate[] = [];
    for (const raw of results) {
      if (!raw || typeof raw !== "object") continue;
      const rec = raw as Record<string, unknown>;
      const title = typeof rec.trackName === "string" ? rec.trackName.trim() : "";
      const artist = typeof rec.artistName === "string" ? rec.artistName.trim() : "";
      const extUrl = typeof rec.trackViewUrl === "string" ? sanitizeUrl(rec.trackViewUrl) : "";
      if (!title || !artist || !extUrl) continue;
      const album = typeof rec.collectionName === "string" ? rec.collectionName.trim() : "";
      const durMs = typeof rec.trackTimeMillis === "number" ? rec.trackTimeMillis : 0;
      const trackId = rec.trackId !== undefined ? String(rec.trackId) : `${title}-${artist}`;
      out.push({
        id: `itunes:${trackId}`,
        kind: "song",
        source: "iTunes",
        title,
        artist,
        subtitle: album || undefined,
        suggested_query: `${title} — ${artist}`,
        external_url: extUrl,
        duration_sec: durMs > 0 ? Math.round(durMs / 1000) : undefined,
      });
    }
    return out;
  } catch {
    return [];
  } finally {
    window.clearTimeout(timer);
  }
}

function mergePreviewCandidates(
  cleanQ: string,
  serverCandidates: SearchPreviewCandidate[],
  extraSongs: SearchPreviewCandidate[],
): SearchPreviewCandidate[] {
  if (extraSongs.length === 0) return serverCandidates;
  const urlItems = serverCandidates.filter((c) => c.kind === "youtube_url" || c.kind === "sheet_url");
  const catalogItems = serverCandidates.filter((c) => c.kind === "sheet_catalog");
  const allSongs = [...extraSongs, ...serverCandidates.filter((c) => c.kind === "song")];

  const qLow = cleanQ.toLowerCase();
  const qTokens = previewTokens(cleanQ);
  const seen = new Set<string>();
  const scored: Array<{ score: number; item: SearchPreviewCandidate }> = [];

  for (const item of allSongs) {
    const key = `${normPreviewKey(item.title)}::${normPreviewKey(item.artist)}`;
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
    if (CLIENT_KARAOKE_PENALTY_RE.test(hay)) {
      score -= 3;
    }
    if (item.source === "iTunes") score += 0.2;
    scored.push({ score, item });
  }

  scored.sort((a, b) => b.score - a.score);
  return [...urlItems, ...scored.slice(0, 4).map((s) => s.item), ...catalogItems.slice(0, 2)].slice(
    0,
    8,
  );
}

export async function previewCoverRequest(payload: {
  query?: string;
  source_url?: string;
}): Promise<SearchPreviewResponse> {
  const response = await fetch("/api/requests/preview", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    credentials: "same-origin",
    cache: "no-store",
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const msg = await readErrorMessage(response);
    throw new ApiError(response.status, msg || `HTTP ${response.status}`);
  }
  const data: unknown = await response.json();
  const obj = data && typeof data === "object" ? (data as Record<string, unknown>) : null;
  const rawCandidates = Array.isArray(obj?.candidates) ? obj.candidates : [];
  const serverQuery = typeof obj?.query === "string" ? obj.query : "";
  let candidates = rawCandidates.filter(isValidPreviewCandidate);

  // Apple's iTunes Search API frequently throttles Cloudflare Workers shared edge IPs,
  // while explicitly serving Access-Control-Allow-Origin: * for direct browser lookups.
  if (serverQuery.length >= 2 && !candidates.some((c) => c.source === "iTunes")) {
    const clientItunes = await fetchClientItunesFallback(serverQuery);
    if (clientItunes.length > 0) {
      candidates = mergePreviewCandidates(serverQuery, candidates, clientItunes);
    }
  }

  return {
    query: serverQuery,
    candidates,
    youtube_search_url:
      typeof obj?.youtube_search_url === "string" ? sanitizeUrl(obj.youtube_search_url) : "",
  };
}

export async function deleteTrack(trackId: string): Promise<void> {
  const response = await fetch(`/api/tracks/${encodeURIComponent(trackId)}`, {
    method: "DELETE",
    headers: { Accept: "application/json" },
    credentials: "same-origin",
    cache: "no-store",
  });
  if (!response.ok) {
    const msg = await readErrorMessage(response);
    throw new ApiError(response.status, msg || `HTTP ${response.status}`);
  }
}
