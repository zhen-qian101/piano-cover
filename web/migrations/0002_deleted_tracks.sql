CREATE TABLE IF NOT EXISTS deleted_tracks (
  id TEXT PRIMARY KEY,
  deleted_at TEXT NOT NULL,
  deleted_by TEXT
);
