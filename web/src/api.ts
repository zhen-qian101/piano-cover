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
    return { percent: 18, stepIndex: 1, isActive: true, isFailed: false, isDone: false };
  }
  if (req.status === "searching_sheet") {
    return { percent: 28, stepIndex: 1, isActive: true, isFailed: false, isDone: false };
  }
  if (req.status === "uploading") {
    return { percent: 95, stepIndex: 3, isActive: true, isFailed: false, isDone: false };
  }

  // Refine `converting` percent from the live stage_message milestone.
  const msg = (req.stage_message ?? "").toLowerCase();
  let percent = 58;
  if (msg.includes("sheet") || msg.includes("engrav") || msg.includes("svg") || msg.includes("pdf")) {
    percent = 91;
  } else if (msg.includes("video") || msg.includes("mp4")) {
    percent = 86;
  } else if (msg.includes("omr") || msg.includes("homr")) {
    percent = 44;
  } else if (msg.includes("solo piano")) {
    if (msg.includes("search") || msg.includes("fetch") || msg.includes("download")) {
      percent = 42;
    } else {
      percent = 68;
    }
  } else if (msg.includes("audio") || msg.includes("synth") || msg.includes("piano")) {
    if (msg.includes("fetch") || msg.includes("download")) {
      percent = 36;
    } else if (msg.includes("pop2piano") || msg.includes("transkun") || msg.includes("arrang")) {
      percent = 72;
    } else {
      percent = 80;
    }
  } else if (msg.includes("pop2piano") || msg.includes("transkun") || msg.includes("arrang")) {
    percent = 72;
  } else if (
    msg.includes("beat") ||
    msg.includes("vocal") ||
    msg.includes("melody") ||
    msg.includes("f0")
  ) {
    percent = 60;
  } else if (msg.includes("demucs") || msg.includes("separat") || msg.includes("stem")) {
    percent = 48;
  } else if (msg.includes("fetch") || msg.includes("download")) {
    percent = 36;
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
  if (obj?.authenticated && isAuthUser(obj.user)) {
    return { authenticated: true, user: obj.user };
  }
  return { authenticated: false, user: null };
}

export async function login(username: string, password: string): Promise<AuthUser> {
  const response = await fetch("/api/auth/login", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    credentials: "same-origin",
    cache: "no-store",
    body: JSON.stringify({ username, password }),
  });
  if (!response.ok) {
    const msg = await readErrorMessage(response);
    throw new ApiError(response.status, msg || `HTTP ${response.status}`);
  }
  const data: unknown = await response.json();
  const obj = data && typeof data === "object" ? (data as Record<string, unknown>) : null;
  if (!obj || !isAuthUser(obj.user)) {
    throw new ApiError(500, "Unexpected sign-in response.");
  }
  return obj.user;
}

export async function logout(): Promise<void> {
  await fetch("/api/auth/logout", {
    method: "POST",
    credentials: "same-origin",
    cache: "no-store",
  });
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
  return {
    query: typeof obj?.query === "string" ? obj.query : "",
    candidates: rawCandidates.filter(isValidPreviewCandidate),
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
