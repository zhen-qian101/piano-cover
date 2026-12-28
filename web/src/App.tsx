import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { LazyMotion, MotionConfig, domMax } from "motion/react";
import {
  ACTIVE_REQUEST_STATUSES,
  ApiError,
  REQUEST_POLL_INTERVAL_MS,
  THEME_STORAGE_KEY,
  createCoverRequest,
  deleteTrack,
  fetchAuthMe,
  fetchCoverRequests,
  fetchTracksCatalog,
} from "./api";
import { ArchiveList } from "./components/ArchiveList";
import { BlogFooter } from "./components/BlogFooter";
import { BlogHeader } from "./components/BlogHeader";
import { EntryStage } from "./components/EntryStage";
import { RequestDialog } from "./components/RequestDialog";
import { RequestProgressBanner } from "./components/RequestProgressBanner";
import type { AuthUser, CoverRequest, RequestStatus, ThemeMode, Track, ViewMode } from "./types";

function readInitialTheme(): ThemeMode {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function readHashTrackId(): string {
  const raw = window.location.hash.replace(/^#/, "").trim();
  if (!raw || raw === "top" || raw === "archive") return "";
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [tracksState, setTracksState] = useState<"loading" | "ready" | "error">("loading");
  const [activeTrackId, setActiveTrackId] = useState<string>("");
  const [mode, setMode] = useState<ViewMode>("recital");
  const [focusMode, setFocusMode] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);

  const [dialogOpen, setDialogOpen] = useState(false);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authMeta, setAuthMeta] = useState<{
    configured: boolean;
    loginUrl: string;
    logoutUrl: string;
  }>({
    configured: true,
    loginUrl: "/auth/login?returnTo=%2F%3Frequest%3D1",
    logoutUrl: "/auth/logout",
  });
  const [authNotice, setAuthNotice] = useState("");
  const [requests, setRequests] = useState<CoverRequest[]>([]);
  const [requestsLoaded, setRequestsLoaded] = useState(false);
  const [requestsError, setRequestsError] = useState(false);
  const [dismissedBannerKey, setDismissedBannerKey] = useState("");
  const [retryingId, setRetryingId] = useState<string | null>(null);
  const [retryError, setRetryError] = useState("");
  const [deletingTrackId, setDeletingTrackId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState("");

  const stageRef = useRef<HTMLElement | null>(null);
  const authGenRef = useRef(0);
  const requestsInFlightRef = useRef(false);
  const hasSeenInitialRequestsRef = useRef(false);
  const previousStatusesRef = useRef<Map<string, RequestStatus>>(new Map());
  const tracksRef = useRef<Track[]>(tracks);
  tracksRef.current = tracks;
  const activeTrackIdRef = useRef(activeTrackId);
  activeTrackIdRef.current = activeTrackId;
  const authUserRef = useRef<AuthUser | null>(authUser);
  authUserRef.current = authUser;

  // Apply monochrome theme class + persist choice + sync mobile browser bar color.
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    const themeColorMeta = document.querySelector('meta[name="theme-color"]');
    if (themeColorMeta) {
      themeColorMeta.setAttribute("content", theme === "dark" ? "#090909" : "#f7f6f2");
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Private browsing may disallow localStorage.
    }
  }, [theme]);

  const handleToggleTheme = useCallback(() => {
    const nextTheme: ThemeMode = theme === "dark" ? "light" : "dark";
    const prefersReduced =
      typeof window !== "undefined" &&
      Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
    const doc = document as Document & {
      startViewTransition?: (cb: () => void) => { finished: Promise<void> };
    };
    if (!prefersReduced && typeof doc.startViewTransition === "function") {
      doc.startViewTransition(() => {
        document.documentElement.dataset.theme = nextTheme;
        flushSync(() => setTheme(nextTheme));
      });
    } else {
      setTheme(nextTheme);
    }
  }, [theme]);

  // Concert-Hall Focus Mode keyboard shortcuts (`F` to toggle, `Esc` to exit).
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (dialogOpen) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;

      if (event.code === "Escape" && focusMode) {
        event.preventDefault();
        setFocusMode(false);
        return;
      }

      if (event.code !== "KeyF") return;

      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.tagName === "BUTTON" ||
          target.tagName === "A" ||
          target.tagName === "VIDEO" ||
          target.isContentEditable)
      ) {
        return;
      }

      event.preventDefault();
      setFocusMode((prev) => !prev);
    };

    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [dialogOpen, focusMode]);

  const loadTracks = useCallback(async (options?: { silent?: boolean; selectId?: string }) => {
    const silent = Boolean(options?.silent);
    const selectId = options?.selectId;
    try {
      const fetched = await fetchTracksCatalog();
      setTracks(fetched);
      if (fetched.length === 0) {
        setActiveTrackId("");
        if (!silent) setTracksState("ready");
        return fetched;
      }
      setTracksState("ready");

      if (selectId) {
        if (fetched.some((t) => t.id === selectId)) {
          setActiveTrackId(selectId);
          history.replaceState(null, "", `#${encodeURIComponent(selectId)}`);
        }
        return fetched;
      }

      const currentId = activeTrackIdRef.current;
      if (silent && currentId && fetched.some((t) => t.id === currentId)) {
        return fetched;
      }

      const hashId = readHashTrackId();
      const matched = hashId ? fetched.find((t) => t.id === hashId) : undefined;
      setActiveTrackId(matched ? matched.id : fetched[0].id);
      return fetched;
    } catch {
      if (!silent) setTracksState("error");
      return [] as Track[];
    }
  }, []);

  const clearAuthAndQueue = useCallback((notice = "") => {
    setAuthUser(null);
    setAuthNotice(notice);
    setRequests([]);
    setRequestsLoaded(false);
    setRequestsError(false);
    setRetryError("");
    setDeleteError("");
    hasSeenInitialRequestsRef.current = false;
    previousStatusesRef.current.clear();
  }, []);

  const pollRequests = useCallback(async () => {
    if (!authUserRef.current || requestsInFlightRef.current) return;
    requestsInFlightRef.current = true;
    try {
      const next = await fetchCoverRequests();
      let shouldRefreshTracks = false;
      if (hasSeenInitialRequestsRef.current) {
        for (const req of next) {
          const prev = previousStatusesRef.current.get(req.id);
          if (req.status === "completed" && prev && ACTIVE_REQUEST_STATUSES.has(prev)) {
            shouldRefreshTracks = true;
            break;
          }
          if (
            req.status === "completed" &&
            !prev &&
            req.track_id &&
            !tracksRef.current.some((t) => t.id === req.track_id)
          ) {
            shouldRefreshTracks = true;
            break;
          }
        }
      }
      previousStatusesRef.current = new Map(next.map((r) => [r.id, r.status]));
      hasSeenInitialRequestsRef.current = true;
      setRequests(next);
      setRequestsLoaded(true);
      setRequestsError(false);
      if (shouldRefreshTracks) {
        void loadTracks({ silent: true });
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        authGenRef.current += 1;
        clearAuthAndQueue("Your Zero Trust session expired. Sign in to continue.");
        return;
      }
      setRequestsError(true);
    } finally {
      requestsInFlightRef.current = false;
    }
  }, [clearAuthAndQueue, loadTracks]);

  const checkAuth = useCallback(async () => {
    const gen = authGenRef.current;
    try {
      const res = await fetchAuthMe();
      if (gen !== authGenRef.current) return;
      setAuthMeta({
        configured: res.configured,
        loginUrl: res.loginUrl,
        logoutUrl: res.logoutUrl,
      });
      if (res.authenticated && res.user) {
        const changedUser = authUserRef.current?.username !== res.user.username;
        setAuthUser(res.user);
        setAuthNotice("");
        authUserRef.current = res.user;
        if (changedUser || !hasSeenInitialRequestsRef.current) {
          void pollRequests();
        }
      } else {
        clearAuthAndQueue("");
      }
    } catch {
      // Keep current auth state quietly on transient network failure.
    }
  }, [clearAuthAndQueue, pollRequests]);

  // Initial load: fetch catalog + check Zero Trust session + auto-open dialog after login redirect.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("request") === "1") {
      setDialogOpen(true);
      params.delete("request");
      const nextSearch = params.toString();
      const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
      history.replaceState(null, "", nextUrl);
    }
    void loadTracks();
    void checkAuth();
  }, [loadTracks, checkAuth]);

  // Sync active entry with browser URL hash changes.
  useEffect(() => {
    const onHashChange = () => {
      const hashId = readHashTrackId();
      if (!hashId) return;
      if (tracks.some((t) => t.id === hashId)) {
        setActiveTrackId(hashId);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [tracks]);

  const activeRequestCount = useMemo(
    () =>
      authUser
        ? requests.filter((r) => ACTIVE_REQUEST_STATUSES.has(r.status)).length
        : 0,
    [authUser, requests],
  );

  const bannerRequest = useMemo(() => {
    if (!authUser || requests.length === 0) return null;
    // Prefer an actively in-flight request over a newly queued one so live progress stays visible.
    const inFlight = requests.find(
      (r) => ACTIVE_REQUEST_STATUSES.has(r.status) && r.status !== "queued",
    );
    if (inFlight) return inFlight;
    const queued = requests.find((r) => r.status === "queued");
    if (queued) return queued;

    const latest = requests[0];
    if (latest.status === "completed" && !latest.track_id) return null;
    const key = `${latest.id}:${latest.updated_at || latest.created_at}`;
    if (dismissedBannerKey === key) return null;
    const ts = Date.parse(latest.updated_at || latest.created_at);
    if (Number.isFinite(ts) && Date.now() - ts <= 30 * 60 * 1000) {
      return latest;
    }
    return null;
  }, [authUser, requests, dismissedBannerKey]);

  // Poll /api/requests every 5s ONLY when authenticated AND (dialog open OR active requests) AND visible.
  useEffect(() => {
    if (!authUser) return;
    if (!dialogOpen && activeRequestCount === 0) return;

    let timerId: number | null = null;
    const startTimer = () => {
      if (timerId !== null || document.hidden) return;
      timerId = window.setInterval(() => {
        void pollRequests();
      }, REQUEST_POLL_INTERVAL_MS);
    };
    const stopTimer = () => {
      if (timerId !== null) {
        window.clearInterval(timerId);
        timerId = null;
      }
    };
    const onVisibility = () => {
      if (document.hidden) {
        stopTimer();
      } else {
        void pollRequests();
        startTimer();
      }
    };

    startTimer();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      stopTimer();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [authUser, dialogOpen, activeRequestCount, pollRequests]);

  const activeIndex = useMemo(() => {
    if (tracks.length === 0) return -1;
    const idx = tracks.findIndex((t) => t.id === activeTrackId);
    return idx >= 0 ? idx : 0;
  }, [tracks, activeTrackId]);
  const activeTrack = activeIndex >= 0 ? tracks[activeIndex] : null;

  const canDeleteTracks = authUser?.role === "admin";

  const handleSelectTrack = (track: Track) => {
    setDeleteError("");
    setActiveTrackId(track.id);
    history.replaceState(null, "", `#${encodeURIComponent(track.id)}`);
    stageRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const handleDeleteTrack = async (track: Track): Promise<boolean> => {
    if (!canDeleteTracks || deletingTrackId) return false;
    setDeletingTrackId(track.id);
    setDeleteError("");
    try {
      await deleteTrack(track.id);
      const deletedIdx = tracks.findIndex((t) => t.id === track.id);
      const remaining = tracks.filter((t) => t.id !== track.id);
      const nextId =
        activeTrackId === track.id
          ? (remaining[Math.min(Math.max(0, deletedIdx), remaining.length - 1)]?.id ?? "")
          : activeTrackId;
      setTracks(remaining);
      setActiveTrackId(nextId);
      if (nextId) {
        history.replaceState(null, "", `#${encodeURIComponent(nextId)}`);
      } else {
        history.replaceState(null, "", `${window.location.pathname}${window.location.search}`);
      }
      void loadTracks({ silent: true, selectId: nextId || undefined });
      void pollRequests();
      return true;
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        authGenRef.current += 1;
        authUserRef.current = null;
        clearAuthAndQueue("Your Zero Trust session expired. Sign in to manage entries.");
      } else {
        setDeleteError(
          err instanceof Error && err.message ? err.message : "Unable to delete entry.",
        );
      }
      return false;
    } finally {
      setDeletingTrackId(null);
    }
  };

  const handleAfterOpenCheck = useCallback(() => {
    setRetryError("");
    void checkAuth();
    if (authUserRef.current) {
      void pollRequests();
    }
  }, [checkAuth, pollRequests]);

  const handleLogoutComplete = () => {
    authGenRef.current += 1;
    authUserRef.current = null;
    clearAuthAndQueue("");
  };

  const handleSessionExpired = (message: string) => {
    authGenRef.current += 1;
    authUserRef.current = null;
    clearAuthAndQueue(message);
  };

  const handleRequestCreated = (created: CoverRequest | null) => {
    setRetryError("");
    if (created) {
      setRequests((prev) => [created, ...prev.filter((r) => r.id !== created.id)]);
      previousStatusesRef.current.set(created.id, created.status);
      hasSeenInitialRequestsRef.current = true;
      setRequestsLoaded(true);
      setRequestsError(false);
      setDismissedBannerKey("");
    }
    void pollRequests();
  };

  const handleRetryRequest = async (req: CoverRequest) => {
    if (retryingId) return;
    setRetryingId(req.id);
    setRetryError("");
    try {
      const payload: {
        query: string;
        notes?: string;
        source_url?: string;
        sheet_only?: boolean;
      } = {
        query: req.query,
      };
      if (req.notes?.trim()) payload.notes = req.notes.trim();
      if (req.source_url?.trim()) payload.source_url = req.source_url.trim();
      if (req.sheet_only) payload.sheet_only = true;
      const created = await createCoverRequest(payload);
      handleRequestCreated(created);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        authGenRef.current += 1;
        authUserRef.current = null;
        clearAuthAndQueue("Your Zero Trust session expired. Sign in to retry.");
      } else if (err instanceof ApiError) {
        setRetryError(err.message || `Unable to retry request (HTTP ${err.status}).`);
      } else {
        setRetryError("Network error while retrying request. Please try again.");
      }
    } finally {
      setRetryingId(null);
    }
  };

  const handleDismissBanner = (req: CoverRequest) => {
    setRetryError("");
    setDismissedBannerKey(`${req.id}:${req.updated_at || req.created_at}`);
  };

  const handleListenTrack = async (trackId: string): Promise<boolean> => {
    const updated = await loadTracks({ silent: true, selectId: trackId });
    if (updated.some((t) => t.id === trackId)) {
      setDialogOpen(false);
      window.requestAnimationFrame(() => {
        stageRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
      return true;
    }
    return false;
  };

  return (
    <LazyMotion features={domMax}>
      <MotionConfig reducedMotion="user">
        <div id="top" className={`page-root${focusMode ? " is-focus-mode" : ""}`}>
          <div className="paper-grain" aria-hidden="true" />

          <BlogHeader
            theme={theme}
            activeRequestCount={activeRequestCount}
            trackCount={tracks.length}
            activeTrackTitle={activeTrack?.title ?? ""}
            isPlaying={isPlaying}
            focusMode={focusMode}
            onToggleTheme={handleToggleTheme}
            onToggleFocus={() => setFocusMode((v) => !v)}
            onOpenRequest={() => setDialogOpen(true)}
          />

          {authUser && bannerRequest ? (
            <RequestProgressBanner
              request={bannerRequest}
              activeCount={activeRequestCount}
              isRetrying={retryingId === bannerRequest.id}
              retryError={retryError}
              onOpenDialog={() => setDialogOpen(true)}
              onListen={(trackId) => void handleListenTrack(trackId)}
              onRetry={handleRetryRequest}
              onDismiss={handleDismissBanner}
            />
          ) : null}

          <main className="blog-main">
            {tracksState === "loading" ? (
              <section className="state-panel shell-wide">
                <p className="eyebrow">Catalog</p>
                <h1 className="state-title">Loading monograph</h1>
                <p className="state-body">
                  Fetching solo piano arrangements, MIDI streams, and engraved scores.
                </p>
              </section>
            ) : tracksState === "error" ? (
              <section className="state-panel shell-wide">
                <p className="eyebrow">Catalog</p>
                <h1 className="state-title">Archive unavailable</h1>
                <p className="state-body">
                  Unable to load the catalog right now. Please try again shortly.
                </p>
              </section>
            ) : !activeTrack ? (
              <section className="state-panel shell-wide">
                <p className="eyebrow">Catalog</p>
                <h1 className="state-title">No entries yet</h1>
                <p className="state-body">
                  Arrangements, audio, engraved SVG scores, and video renders will appear here once
                  published.
                </p>
              </section>
            ) : (
              <>
                <EntryStage
                  track={activeTrack}
                  index={activeIndex}
                  totalTracks={tracks.length}
                  mode={mode}
                  theme={theme}
                  focusMode={focusMode}
                  dialogOpen={dialogOpen}
                  canDelete={canDeleteTracks}
                  isDeleting={deletingTrackId === activeTrack.id}
                  deleteError={deleteError}
                  onModeChange={setMode}
                  onToggleFocus={() => setFocusMode((v) => !v)}
                  onPlayingChange={setIsPlaying}
                  onDelete={handleDeleteTrack}
                  stageRef={stageRef}
                />
                <ArchiveList
                  tracks={tracks}
                  activeId={activeTrack.id}
                  canDelete={canDeleteTracks}
                  deletingTrackId={deletingTrackId}
                  onSelect={handleSelectTrack}
                  onDelete={handleDeleteTrack}
                />
              </>
            )}
          </main>

          <BlogFooter />

          <RequestDialog
            isOpen={dialogOpen}
            authUser={authUser}
            authConfigured={authMeta.configured}
            loginUrl={authMeta.loginUrl}
            logoutUrl={authMeta.logoutUrl}
            authNotice={authNotice}
            requests={requests}
            requestsLoaded={requestsLoaded}
            requestsError={requestsError}
            onClose={() => setDialogOpen(false)}
            onLogoutComplete={handleLogoutComplete}
            onSessionExpired={handleSessionExpired}
            onRequestCreated={handleRequestCreated}
            onRetryRequest={handleRetryRequest}
            retryingId={retryingId}
            retryError={retryError}
            onListenTrack={handleListenTrack}
            onAfterOpenCheck={handleAfterOpenCheck}
          />
        </div>
      </MotionConfig>
    </LazyMotion>
  );
}
