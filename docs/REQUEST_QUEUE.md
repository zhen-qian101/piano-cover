# Request Queue & Local Worker Architecture

This document describes the end-to-end song-request pipeline connecting the public
Cloudflare Worker (`https://piano-cover.theoddssinging.workers.dev`) to the local
RTX 5090 fulfillment runner.

## Architecture

```mermaid
flowchart LR
    User["Listener (Browser)"] -->|"GET /auth/login"| Auth["Cloudflare Zero Trust (Access RS256 JWT)"]
    User -->|"POST /api/requests (CF_Authorization)"| D1[("Cloudflare D1: piano-cover-db")]
    Cron["1-min cron: run_request_poller.sh"] -->|"flock + pause check"| Daemon["scripts/request_daemon.py"]
    Daemon -->|"POST /api/admin/requests/claim (Bearer)"| D1
    Daemon -->|"204 Empty -> exit <1s (0 tokens, 0 GPU)"| Idle["Idle Exit"]
    Daemon -->|"200 Claimed -> headless agy -p"| Agy["Scoped Antigravity CLI Session"]
    Agy -->|"Phase 1: public sheet search"| Fulfill["scripts/fulfill_request.py"]
    Daemon -.->|"Auto fallback if agy fails/incomplete"| Fulfill
    Fulfill -->|"Phase 1: music21 + PianoArranger"| Render["symusic MuseScoreGeneral SF3 + Dusk MP4 + Verovio SVG/PDF"]
    Fulfill -->|"Phase 2: yt-dlp + demucs + beat_this + torchfcpe + Pop2Piano"| Render
    Render -->|"PUT /api/admin/media/:id/:file"| R2[("Cloudflare R2: piano-cover-media")]
    Render -->|"POST /api/admin/tracks + PATCH status"| D1
```

- **Gallery, streaming, and downloads stay public** (`/`, `GET /api/tracks`, `/media/*`).
- **Submitting and reading the request queue requires authentication**: either a verified
  Cloudflare Access RS256 JWT (`Cf-Access-Jwt-Assertion` header or `CF_Authorization` cookie)
  issued after signing in through `/auth/login`, or `Authorization: Bearer <PIANO_COVER_ADMIN_TOKEN>`
  for the local worker.

## Security & Least-Privilege Model

1. **Secrets stay out of git and logs:** `.env` (`chmod 600`, git-ignored) holds
   `PIANO_COVER_SITE_URL`, `PIANO_COVER_ADMIN_TOKEN`, and optional
   `CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_SECRET` (if Access ever gates `/api/admin/*`).
   `scripts/cloudflare_api.py` redacts bearer tokens and service-token secrets from all
   exception strings and strips auth headers on cross-origin redirects.
2. **Cloudflare WAF compatibility:** All Python requests send `User-Agent: piano-cover-worker/1.0`.
3. **Prompt-injection containment (`--mode agy`):**
   - User-supplied `query`, `artist`, `source_url`, and `notes` are stripped of control
     characters, length-capped, URL-scheme-validated (`http`/`https` only), and angle-bracket
     escaped inside `<untrusted_song_request>...</untrusted_song_request>`.
   - The headless `agy` session receives a temporary `0600` `--settings` JSON that:
     - Sets `agentMode: "accept-edits"`, `toolPermission: "request-review"`,
       `allowNonWorkspaceAccess: false`, `disableSlashCommands: true`.
     - Denies `write_file(src/**)`, `write_file(web/**)`, `write_file(scripts/**)`,
       `read_file(.env)`, `unsandboxed(*)`, `execute_url(*)`, and `mcp(*)`.
     - Allows only `read_url(*)`, running `scripts/fulfill_request.py *` with the conda
       Python interpreter, and downloading public sheet files to `/tmp/pc_sheet_*`.
4. **No DRM, paywall, or CAPTCHA bypass:** Sheet lookups check explicit `--sheet`,
   direct symbolic URLs, or public-domain Mutopia Project tables. Audio fetching uses
   standard unauthenticated `yt-dlp` and fails cleanly if blocked by a login wall or
   anti-bot challenge.
5. **Guaranteed completion / zero stuck requests:** If `agy` exits non-zero, times out,
   or leaves the request non-terminal, `request_daemon.py` automatically runs
   `scripts/fulfill_request.py` directly and marks `status="failed"` with a concise
   redacted message on error.

## Two-Phase Fulfillment Pipeline (`scripts/fulfill_request.py`)

1. **Phase 1 — Sheet-music-first (`source_kind="sheet_music"`):**
   - Accepts `--sheet <local_path_or_url>` or legal unauthenticated Mutopia Project search.
   - Supported symbolic formats: `.musicxml`, `.mxl`, `.xml`, `.mid`, `.midi`, `.abc`, `.krn`.
   - Parses with `piano_cover.ingest.score.load_symbolic_score`, arranges with `PianoArranger`,
     and lifts the soprano melody (`vel 102–124`) above hushed accompaniment (`vel 40–68`,
     bass `<= 74`) with `max_span <= 12` and CC64 sustain pedaling.
2. **Phase 2 — Vocal-forward audio cover (`source_kind="audio_vocal_cover"`):**
   - Fetches audio via unauthenticated `yt-dlp` (or runs `transkun` v2 if request `notes`
     explicitly ask for solo-piano transcription).
   - Separates stems with `demucs` (`htdemucs_6s`, fallback `htdemucs`), tracks beats/downbeats
     via `beat_this` (fallback `librosa`), detects major/minor key via Krumhansl-Schmuckler
     chroma correlation, extracts clean soprano vocal F0 via `torchfcpe` (RMS gate, STFT
     octave fix, median syllable segmentation, legato overlaps), and benchmarks Pop2Piano
     composers (`composer1, composer3, composer4, composer10, composer13, composer15`)
     using `EssentiaFreePop2PianoExtractor` on the RTX 5090.
   - Applies strict vocal-forward masking (`>= 3` semitones below active vocals, `>= 98%`
     target clearance), rest-only harp fills, climax lower-octave doubling, and harmonic CC64
     pedaling.
3. **Separate-stem acoustic rendering & dusk minimalist video:**
   - Renders `melody_only.mid` and `accompaniment_only.mid` separately via `symusic==0.5.9`
     `BuiltInSF3.MuseScoreGeneral` (melody: `120 Hz HPF`, `+2.8 dB @ 3 kHz`, drier hall IR;
     accompaniment: `-1.5 dB @ 3.2 kHz`, deeper hall IR; calibrated `+6.0–6.5 dB` active-vocal
     RMS prominence; `<= -2.0 dBTP` WAV / `<= -1.0 dBTP` MP3 & AAC).
   - Produces `1280×720` 30 fps H.264/AAC `+faststart` MP4 (`< 12 MiB`) with champagne-gold
     `VOCAL` ribbons over slate `ACCOMP` ribbons, `192 kbps` MP3 (`< 4 MiB`), `poster.png`,
     2-track `.mid`, `.musicxml`, Verovio SVGs, and merged `.pdf`.

## CLI Usage

```bash
PY=/home/zhen/anaconda3/envs/piano-cover/bin/python

# Dry-run a local MusicXML score (no D1/R2 calls)
$PY scripts/fulfill_request.py \
  --query "Sunrise Sketch" \
  --sheet /path/to/score.musicxml \
  --output-dir outputs/dry_run_sheet \
  --dry-run

# Dry-run an audio cover directly
$PY scripts/fulfill_request.py \
  --query "Song Title — Artist" \
  --from-audio \
  --output-dir outputs/dry_run_audio \
  --dry-run

# Poll once (same entrypoint cron runs)
$PY scripts/request_daemon.py --once --mode agy --verbose

# Inspect the exact sanitized agy invocation without claiming or running anything
$PY scripts/request_daemon.py --dry-run-agy --query "River Flows in You — Yiruma"

# Run as a continuous foreground daemon instead of cron
$PY scripts/request_daemon.py --loop --interval 15 --mode agy
```

## Cloudflare Zero Trust (Access) Setup & User Management

Browser sign-in for **"Request a cover"** and admin track deletion uses **Cloudflare Zero Trust
(Access)** instead of local passwords. Because this Worker serves Static Assets, Cloudflare does
not inject `ctx.access` into the Worker; instead `web/worker/index.ts` cryptographically verifies
the RS256 JWT (`Cf-Access-Jwt-Assertion` or `CF_Authorization` cookie) using `jose` against
`${CF_ACCESS_TEAM_DOMAIN}/cdn-cgi/access/certs` (checking `issuer` and `audience`).

1. **Create a reusable Access policy** in Zero Trust → **Access controls** → **Policies**
   (e.g., `piano-cover-requesters`, Action: **Allow**, Include: allowed user emails).
2. **Create a Self-hosted Access application** in Zero Trust → **Access controls** → **Applications**:
   - **Public hostname:** `piano-cover.theoddssinging.workers.dev`, **Path:** `/auth/login`
   - **Cookie path attribute (`path_cookie_attribute`):** **off** (so `CF_Authorization` is sent to
     `/api/auth/me` and `/api/requests` across the whole hostname)
   - **Policy:** attach `piano-cover-requesters`
   - **Keep `/`, `/api/tracks`, `/media/*`, `/api/auth/me`, `/api/requests`, `/api/admin/*`, and `/auth/logout` public**
     so gallery visitors never hit an Access redirect and the local RTX 5090 poller keeps using
     `Authorization: Bearer <PIANO_COVER_ADMIN_TOKEN>`.
3. **Configure Worker secrets** (values pasted interactively — never committed or logged):
   ```bash
   cd web
   npx wrangler secret put CF_ACCESS_TEAM_DOMAIN   # https://<your-team>.cloudflareaccess.com
   npx wrangler secret put CF_ACCESS_AUD           # Application Audience (AUD) Tag
   npx wrangler secret put CF_ACCESS_ADMIN_EMAILS  # comma-separated admin emails
   # Optional cleanup after Zero Trust sign-in works:
   npx wrangler secret delete PIANO_COVER_SESSION_SECRET
   ```
4. **Manage allowed users** by editing the reusable Access policy in Cloudflare Zero Trust
   (`POST /api/auth/login` and `/api/admin/users*` now return `410 Gone`).

## Cron Schedule, Monitoring & Pausing

The 1-minute poller cron entry runs `scripts/run_request_poller.sh` alongside the existing
`alpaca` entries (original crontab backed up to `outputs/crontab.backup`):

```text
# piano-cover request poller (claims queued web requests; zero tokens when idle)
* * * * * /home/zhen/Documents/piano-cover/scripts/run_request_poller.sh >> /home/zhen/Documents/piano-cover/outputs/request_poller.log 2>&1
```

- **Poller log:** `outputs/request_poller.log` (quiet when queue is empty so logs stay small).
- **Per-request `agy` logs & output bundles:** `outputs/requests/<req_id>/agy.log` and
  `outputs/requests/<track_id>/result.json`.
- **Lock file:** `/tmp/piano-cover-poller.lock` (prevents overlapping runs).
- **Pause without editing crontab:** `touch ~/.config/piano-cover/poller.pause`
- **Resume:** `rm -f ~/.config/piano-cover/poller.pause`
- **Switch to direct mode (skip `agy`):** set `PIANO_COVER_POLLER_MODE=direct` in the cron
  line or environment.
- **Disable completely:** edit `crontab -e` and remove only the two `piano-cover` lines
  (preserving all `alpaca` lines).
