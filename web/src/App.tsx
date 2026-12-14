import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ACTIVE_REQUEST_STATUSES,
  ApiError,
  REQUEST_POLL_INTERVAL_MS,
  THEME_STORAGE_KEY,
  fetchAuthMe,
  fetchCoverRequests,
  fetchTracksCatalog,
} from "./api";
import { ArchiveList } from "./components/ArchiveList";
import { BlogFooter } from "./components/BlogFooter";
import { BlogHeader } from "./components/BlogHeader";
import { EntryStage } from "./components/EntryStage";
import { RequestDialog } from "./components/RequestDialog";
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
  const [mode, setMode] = useState<ViewMode>("video");

  const [dialogOpen, setDialogOpen] = useState(false);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authNotice, setAuthNotice] = useState("");
  const [requests, setRequests] = useState<CoverRequest[]>([]);
  const [requestsLoaded, setRequestsLoaded] = useState(false);
  const [requestsError, setRequestsError] = useState(false);

  const stageRef = useRef<HTMLElement | null>(null);
  const authGenRef = useRef(0);
  const requestsInFlightRef = useRef(false);
  const hasSeenInitialRequestsRef = useRef(false);
  const previousStatusesRef = useRef<Map<string, RequestStatus>>(new Map());
  const activeTrackIdRef = useRef(activeTrackId);
  activeTrackIdRef.current = activeTrackId;
  const authUserRef = useRef<AuthUser | null>(authUser);
  authUserRef.current = authUser;

  // Apply monochrome theme class + persist choice.
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Private browsing may disallow localStorage.
    }
  }, [theme]);

  const loadTracks = useCallback(async (options?: { silent?: boolean; selectId?: string }) => {
    const silent = Boolean(options?.silent);
    const selectId = options?.selectId;
    try {
      const fetched = await fetchTracksCatalog();
      setTracks(fetched);
      if (fetched.length === 0) {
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
        clearAuthAndQueue("Your session expired. Sign in to continue.");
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

  // Initial load: fetch catalog + check session cookie.
  useEffect(() => {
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

  const handleSelectTrack = (track: Track) => {
    setActiveTrackId(track.id);
    history.replaceState(null, "", `#${encodeURIComponent(track.id)}`);
    stageRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const handleAfterOpenCheck = useCallback(() => {
    void checkAuth();
    if (authUserRef.current) {
      void pollRequests();
    }
  }, [checkAuth, pollRequests]);

  const handleAuthSuccess = (user: AuthUser) => {
    authGenRef.current += 1;
    authUserRef.current = user;
    setAuthUser(user);
    setAuthNotice("");
    setRequestsLoaded(false);
    setRequestsError(false);
    void pollRequests();
  };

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
    if (created) {
      setRequests((prev) => [created, ...prev.filter((r) => r.id !== created.id)]);
      previousStatusesRef.current.set(created.id, created.status);
      hasSeenInitialRequestsRef.current = true;
      setRequestsLoaded(true);
      setRequestsError(false);
    }
    void pollRequests();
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
    <div id="top" className="page-root">
      <BlogHeader
        theme={theme}
        activeRequestCount={activeRequestCount}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
        onOpenRequest={() => setDialogOpen(true)}
      />

      <main className="blog-main shell">
        {tracksState === "loading" ? (
          <section className="state-panel">
            <h1 className="state-title">Loading entries</h1>
            <p className="state-body">Fetching solo piano arrangements and engraved scores.</p>
          </section>
        ) : tracksState === "error" ? (
          <section className="state-panel">
            <h1 className="state-title">Archive unavailable</h1>
            <p className="state-body">
              Unable to load the catalog right now. Please try again shortly.
            </p>
          </section>
        ) : !activeTrack ? (
          <section className="state-panel">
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
              mode={mode}
              dialogOpen={dialogOpen}
              onModeChange={setMode}
              stageRef={stageRef}
            />
            <ArchiveList
              tracks={tracks}
              activeId={activeTrack.id}
              onSelect={handleSelectTrack}
            />
          </>
        )}
      </main>

      <BlogFooter />

      <RequestDialog
        isOpen={dialogOpen}
        authUser={authUser}
        authNotice={authNotice}
        requests={requests}
        requestsLoaded={requestsLoaded}
        requestsError={requestsError}
        onClose={() => setDialogOpen(false)}
        onAuthSuccess={handleAuthSuccess}
        onLogoutComplete={handleLogoutComplete}
        onSessionExpired={handleSessionExpired}
        onRequestCreated={handleRequestCreated}
        onListenTrack={handleListenTrack}
        onAfterOpenCheck={handleAfterOpenCheck}
      />
    </div>
  );
}
