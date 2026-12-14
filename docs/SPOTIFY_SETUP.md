# Spotify Setup (ToS- & DRM-Compliant)

`piano-cover` integrates with Spotify in two complementary ways:

1. **Metadata & playback awareness** via the official Spotify Web API (`spotipy` + OAuth PKCE — no client secret stored).
2. **Live audio capture** via Linux **PipeWire** desktop audio loopback (`pw-record`), recording what plays through your own speakers/headphones while you listen. **No DRM is bypassed or decrypted.**

---

## Important 2026 Spotify Developer Rules

Per Spotify's Personal (formerly Development) tier updates:

- The app owner **must have a Spotify Premium subscription**.
- Personal-tier apps allow up to **5 test users** in the dashboard allowlist.
- Track search is capped at **10 results per request** (enforced automatically in `piano-cover`).
- Deprecated endpoints (`audio-features`, `audio-analysis`, `recommendations`, `preview_url`) are **not used** by `piano-cover`.

---

## 1. Install the Spotify Extra

```bash
pip install -e ".[spotify]"
```

Ensure PipeWire CLI tools are available (`pw-record`, `wpctl`, `pw-dump` — installed by default on Ubuntu 24.04 desktop).

## 2. Create a Spotify Developer App

1. Open the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and sign in with your **Spotify Premium** account.
2. Click **Create app**.
3. Fill in:
   - **App name:** `piano-cover-local`
   - **App description:** `Local piano cover arrangement assistant`
   - **Redirect URI:** `http://127.0.0.1:8888/callback` (exact match; Spotify requires loopback IP `127.0.0.1` instead of `localhost` for new apps)
   - **APIs used:** check **Web API**
4. Save and copy your **Client ID** (no Client Secret is needed for PKCE).

## 3. Configure `.env`

Copy `.env.example` to `.env` and fill in `SPOTIFY_CLIENT_ID`:

```bash
cp .env.example .env
```

```env
SPOTIFY_CLIENT_ID=your_client_id_here
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback
SPOTIFY_CACHE_PATH=.spotify_cache
```

`.env` and `.spotify_cache` are both git-ignored.

## 4. Verify & Use

```bash
# Authenticate (opens browser once) and show currently playing track
piano-cover spotify status

# Search Spotify catalog (capped at 10 results)
piano-cover spotify search "Clair de Lune"

# List your playlists
piano-cover spotify playlists

# Listen to Spotify playback and generate a piano cover automatically
# (Press Ctrl+C to stop early, or pass --duration 180)
piano-cover listen --spotify --style ballad --mp3
```

## Troubleshooting

- **No sound captured / silent WAV:** Verify audio is playing to the default PipeWire output sink (`wpctl status`) and check `piano-cover doctor` for `pw-record` and sink detection.
- **HTTP 403 on Spotify API:** Confirm the app owner has Spotify Premium and your Spotify user email is listed under **User Management** in the Developer Dashboard.
- **Token expired / redirect mismatch:** Delete `.spotify_cache`, verify `SPOTIFY_REDIRECT_URI` matches the dashboard exactly (`http://127.0.0.1:8888/callback`), and re-run `piano-cover spotify status`.
