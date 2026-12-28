export interface Track {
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

export type ViewMode = "recital" | "video" | "audio";
export type ThemeMode = "light" | "dark";

export type RequestStatus =
  | "queued"
  | "claimed"
  | "searching_sheet"
  | "converting"
  | "uploading"
  | "completed"
  | "failed";

export interface CoverRequest {
  id: string;
  query: string;
  song_title?: string | null;
  artist?: string | null;
  source_url?: string | null;
  notes?: string | null;
  sheet_only?: number | boolean | null;
  status: RequestStatus;
  stage_message?: string | null;
  source_kind?: string | null;
  track_id?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface CreateCoverRequestPayload {
  query: string;
  notes?: string;
  source_url?: string;
  sheet_only?: boolean;
}

export type SearchPreviewKind = "youtube_url" | "sheet_url" | "song" | "sheet_catalog";

export interface SearchPreviewCandidate {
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

export interface SearchPreviewResponse {
  query: string;
  candidates: SearchPreviewCandidate[];
  youtube_search_url: string;
}

export interface AuthUser {
  username: string;
  email?: string;
  role: string;
}

export interface AuthMeResponse {
  authenticated: boolean;
  user: AuthUser | null;
  provider: "cloudflare-access";
  configured: boolean;
  loginUrl: string;
  logoutUrl: string;
}
