CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY,
  query TEXT NOT NULL,
  song_title TEXT,
  artist TEXT,
  source_url TEXT,
  notes TEXT,
  status TEXT NOT NULL,
  stage_message TEXT,
  source_kind TEXT,
  track_id TEXT,
  error_message TEXT,
  requested_by TEXT,
  client_ip_hash TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  started_at TEXT,
  completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_requests_status_created_at
  ON requests (status, created_at);

CREATE INDEX IF NOT EXISTS idx_requests_ip_created_at
  ON requests (client_ip_hash, created_at);

CREATE TABLE IF NOT EXISTS tracks (
  id TEXT PRIMARY KEY,
  manifest_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tracks_created_at
  ON tracks (created_at DESC);

CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  username TEXT UNIQUE NOT NULL COLLATE NOCASE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ip_hash TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_attempts_ip_created_at
  ON auth_attempts (ip_hash, created_at);
