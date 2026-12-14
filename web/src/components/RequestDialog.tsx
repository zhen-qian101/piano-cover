import { useEffect, useRef, useState } from "react";
import {
  ACTIVE_REQUEST_STATUSES,
  ApiError,
  PROGRESS_STEPS,
  REQUEST_STATUS_LABELS,
  createCoverRequest,
  formatRelativeTime,
  formatSourceKind,
  getRequestProgress,
  isHttpUrl,
  login,
  logout,
} from "../api";
import type { AuthUser, CoverRequest } from "../types";

interface RequestDialogProps {
  isOpen: boolean;
  authUser: AuthUser | null;
  authNotice: string;
  requests: CoverRequest[];
  requestsLoaded: boolean;
  requestsError: boolean;
  onClose: () => void;
  onAuthSuccess: (user: AuthUser) => void;
  onLogoutComplete: () => void;
  onSessionExpired: (message: string) => void;
  onRequestCreated: (created: CoverRequest | null) => void;
  onRetryRequest: (req: CoverRequest) => Promise<void>;
  retryingId: string | null;
  onListenTrack: (trackId: string) => Promise<boolean>;
  onAfterOpenCheck: () => void;
}

function CloseIcon() {
  return (
    <svg viewBox="0 0 18 18" width="15" height="15" fill="none" aria-hidden="true">
      <path
        d="M4.5 4.5L13.5 13.5M13.5 4.5L4.5 13.5"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function RequestDialog({
  isOpen,
  authUser,
  authNotice,
  requests,
  requestsLoaded,
  requestsError,
  onClose,
  onAuthSuccess,
  onLogoutComplete,
  onSessionExpired,
  onRequestCreated,
  onRetryRequest,
  retryingId,
  onListenTrack,
  onAfterOpenCheck,
}: RequestDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const usernameRef = useRef<HTMLInputElement | null>(null);
  const passwordRef = useRef<HTMLInputElement | null>(null);
  const queryRef = useRef<HTMLInputElement | null>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const pointerDownOnBackdropRef = useRef(false);
  const isOpenRef = useRef(isOpen);
  isOpenRef.current = isOpen;
  const programmaticCloseRef = useRef(false);

  // Login form state
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [usernameErr, setUsernameErr] = useState("");
  const [passwordErr, setPasswordErr] = useState("");
  const [authStatus, setAuthStatus] = useState<{ text: string; tone: "neutral" | "error" }>({
    text: "",
    tone: "neutral",
  });
  const [isSigningIn, setIsSigningIn] = useState(false);
  const [isSigningOut, setIsSigningOut] = useState(false);

  // Cover request form state
  const [query, setQuery] = useState("");
  const [notes, setNotes] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [sheetOnly, setSheetOnly] = useState(false);
  const [queryErr, setQueryErr] = useState("");
  const [notesErr, setNotesErr] = useState("");
  const [urlErr, setUrlErr] = useState("");
  const [formStatus, setFormStatus] = useState<{
    text: string;
    tone: "neutral" | "error" | "success";
  }>({ text: "", tone: "neutral" });
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [loadingTrackId, setLoadingTrackId] = useState<string | null>(null);

  // Open/close native <dialog> and restore focus cleanly.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (isOpen) {
      if (!dialog.open) {
        const active = document.activeElement;
        restoreFocusRef.current =
          active instanceof HTMLElement &&
          active !== document.body &&
          active !== document.documentElement
            ? active
            : document.querySelector<HTMLElement>(".nav-request-btn");
        if (formStatus.tone === "success") {
          setFormStatus({ text: "", tone: "neutral" });
        }
        dialog.showModal();
        if (authUser) {
          queryRef.current?.focus();
        } else {
          usernameRef.current?.focus();
        }
        onAfterOpenCheck();
      }
    } else if (dialog.open) {
      programmaticCloseRef.current = true;
      dialog.close();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen]);

  // Move focus to song query right after sign-in while dialog stays open.
  const prevAuthRef = useRef<AuthUser | null>(authUser);
  useEffect(() => {
    if (isOpen && !prevAuthRef.current && authUser) {
      queryRef.current?.focus();
    } else if (isOpen && prevAuthRef.current && !authUser) {
      usernameRef.current?.focus();
    }
    prevAuthRef.current = authUser;
  }, [isOpen, authUser]);

  // Sync external session-expiry notice.
  useEffect(() => {
    if (authNotice) {
      setAuthStatus({ text: authNotice, tone: "error" });
    }
  }, [authNotice]);

  const handleNativeClose = () => {
    const dialog = dialogRef.current;
    const wasProgrammatic = programmaticCloseRef.current;
    programmaticCloseRef.current = false;

    // Ignore stale queued `close` events if the dialog was already re-opened.
    if (dialog?.open) return;

    if (!wasProgrammatic && isOpenRef.current) {
      onClose();
    }

    const target = restoreFocusRef.current;
    restoreFocusRef.current = null;
    if (!isOpenRef.current && target && document.contains(target)) {
      target.focus();
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog || e.target !== dialog) {
      pointerDownOnBackdropRef.current = false;
      return;
    }
    const rect = dialog.getBoundingClientRect();
    pointerDownOnBackdropRef.current =
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom;
  };

  const handleDialogClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    if (e.target === dialogRef.current && pointerDownOnBackdropRef.current) {
      onClose();
    }
    pointerDownOnBackdropRef.current = false;
  };

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSigningIn) return;

    const u = username.trim();
    let valid = true;
    if (!u) {
      setUsernameErr("Enter your username.");
      valid = false;
    } else {
      setUsernameErr("");
    }
    if (!password) {
      setPasswordErr("Enter your password.");
      valid = false;
    } else {
      setPasswordErr("");
    }
    if (!valid) {
      setAuthStatus({ text: "", tone: "neutral" });
      return;
    }

    setIsSigningIn(true);
    setAuthStatus({ text: "", tone: "neutral" });
    try {
      const user = await login(u, password);
      setUsername("");
      setPassword("");
      setAuthStatus({ text: "", tone: "neutral" });
      onAuthSuccess(user);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 429) {
          setAuthStatus({
            text: err.message || "Too many failed attempts. Please wait a few minutes.",
            tone: "error",
          });
        } else if (err.status === 401) {
          setPassword("");
          setAuthStatus({
            text: err.message || "Invalid username or password.",
            tone: "error",
          });
          passwordRef.current?.focus();
        } else {
          setAuthStatus({
            text: err.message || `Unable to sign in (HTTP ${err.status}).`,
            tone: "error",
          });
        }
      } else {
        setAuthStatus({
          text: "Network error. Check your connection and try again.",
          tone: "error",
        });
      }
    } finally {
      setIsSigningIn(false);
    }
  };

  const handleLogoutClick = async () => {
    if (isSigningOut) return;
    setIsSigningOut(true);
    try {
      await logout();
    } catch {
      // Clear local session state regardless.
    } finally {
      setIsSigningOut(false);
      setQuery("");
      setNotes("");
      setSourceUrl("");
      setSheetOnly(false);
      setQueryErr("");
      setNotesErr("");
      setUrlErr("");
      setFormStatus({ text: "", tone: "neutral" });
      setAuthStatus({ text: "", tone: "neutral" });
      onLogoutComplete();
    }
  };

  const handleRequestSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmitting) return;

    const q = query.trim();
    const n = notes.trim();
    const s = sourceUrl.trim();

    let valid = true;
    if (q.length < 2 || q.length > 200) {
      setQueryErr("Enter a song and artist (2–200 characters).");
      valid = false;
    } else {
      setQueryErr("");
    }
    if (n.length > 300) {
      setNotesErr("Keep arrangement notes within 300 characters.");
      valid = false;
    } else {
      setNotesErr("");
    }
    if (s && !isHttpUrl(s)) {
      setUrlErr("Use a valid http:// or https:// URL.");
      valid = false;
    } else {
      setUrlErr("");
    }
    if (!valid) {
      setFormStatus({ text: "", tone: "neutral" });
      return;
    }

    setIsSubmitting(true);
    setFormStatus({ text: "", tone: "neutral" });
    try {
      const created = await createCoverRequest({
        query: q,
        ...(n ? { notes: n } : {}),
        ...(s ? { source_url: s } : {}),
        ...(sheetOnly ? { sheet_only: true } : {}),
      });
      setQuery("");
      setNotes("");
      setSourceUrl("");
      setSheetOnly(false);
      setFormStatus({
        text: sheetOnly
          ? "Queued. Searching open sheet music only."
          : "Queued. Searching open sheet music first.",
        tone: "success",
      });
      onRequestCreated(created);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          onSessionExpired("Your session expired. Sign in to submit your request.");
        } else if (err.status === 429) {
          setFormStatus({
            text: err.message || "Rate limit reached. Please wait before submitting again.",
            tone: "error",
          });
        } else if (err.status === 400) {
          setFormStatus({
            text: err.message || "Please check your request details and try again.",
            tone: "error",
          });
        } else {
          setFormStatus({
            text: err.message || `Unable to submit request (HTTP ${err.status}).`,
            tone: "error",
          });
        }
      } else {
        setFormStatus({
          text: "Network error. Check your connection and try again.",
          tone: "error",
        });
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleListen = async (trackId: string) => {
    setLoadingTrackId(trackId);
    try {
      const found = await onListenTrack(trackId);
      if (!found) {
        setFormStatus({
          text: "Entry is still syncing to the archive. Try again shortly.",
          tone: "neutral",
        });
      }
    } finally {
      setLoadingTrackId(null);
    }
  };

  const activeCount = requests.filter((r) => ACTIVE_REQUEST_STATUSES.has(r.status)).length;
  const queueMeta =
    requestsError && !requestsLoaded
      ? "Unavailable"
      : !requestsLoaded
        ? "Checking…"
        : requests.length === 0
          ? "Idle · 5s poll"
          : activeCount > 0
            ? `${activeCount} active · 5s poll`
            : `${requests.length} recent`;

  return (
    <dialog
      ref={dialogRef}
      id="request-cover-dialog"
      className="request-dialog"
      aria-labelledby="request-dialog-title"
      aria-describedby="request-dialog-subtitle"
      onClose={handleNativeClose}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onPointerDown={handlePointerDown}
      onClick={handleDialogClick}
    >
      <div className="dialog-inner">
        <div className="dialog-head">
          <div>
            <h2 id="request-dialog-title" className="dialog-title">
              Request a cover
            </h2>
            <p id="request-dialog-subtitle" className="dialog-subtitle">
              Searches open sheet music (symbolic &amp; PDF) first; otherwise transcribes a solo
              piano cover (or full audio) and publishes it here.
            </p>
          </div>
          <button
            type="button"
            className="dialog-close"
            aria-label="Close dialog"
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </div>

        {!authUser ? (
          <div className="auth-panel">
            <p className="auth-caption">
              Sign in to submit a cover request and follow the live queue.
            </p>
            <form className="auth-form" noValidate onSubmit={handleLoginSubmit}>
              <div className="field">
                <div className="field-label-row">
                  <label className="field-label" htmlFor="login-username-input">
                    Username
                  </label>
                </div>
                <input
                  ref={usernameRef}
                  id="login-username-input"
                  name="username"
                  type="text"
                  className="field-input"
                  required
                  autoComplete="username"
                  autoCapitalize="none"
                  spellCheck={false}
                  aria-invalid={usernameErr ? "true" : undefined}
                  aria-describedby="login-username-error"
                  value={username}
                  onChange={(e) => {
                    setUsername(e.target.value);
                    if (usernameErr) setUsernameErr("");
                  }}
                />
                {usernameErr ? (
                  <p id="login-username-error" className="field-error">
                    {usernameErr}
                  </p>
                ) : null}
              </div>

              <div className="field">
                <div className="field-label-row">
                  <label className="field-label" htmlFor="login-password-input">
                    Password
                  </label>
                </div>
                <input
                  ref={passwordRef}
                  id="login-password-input"
                  name="password"
                  type="password"
                  className="field-input"
                  required
                  autoComplete="current-password"
                  aria-invalid={passwordErr ? "true" : undefined}
                  aria-describedby="login-password-error"
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (passwordErr) setPasswordErr("");
                  }}
                />
                {passwordErr ? (
                  <p id="login-password-error" className="field-error">
                    {passwordErr}
                  </p>
                ) : null}
              </div>

              <div className="form-footer">
                <p
                  className="form-status"
                  role="status"
                  aria-live="polite"
                  data-tone={authStatus.tone !== "neutral" ? authStatus.tone : undefined}
                >
                  {authStatus.text}
                </p>
                <button type="submit" className="submit-btn" disabled={isSigningIn}>
                  {isSigningIn ? "Signing in…" : "Sign in"}
                </button>
              </div>
            </form>
          </div>
        ) : (
          <div className="request-workspace">
            <div className="session-strip">
              <span className="session-identity">
                Signed in as <strong className="session-username">{authUser.username}</strong>
              </span>
              <button
                type="button"
                className="signout-btn"
                disabled={isSigningOut}
                onClick={() => void handleLogoutClick()}
              >
                Sign out
              </button>
            </div>

            <form className="request-form" noValidate onSubmit={handleRequestSubmit}>
              <div className="field">
                <div className="field-label-row">
                  <label className="field-label" htmlFor="request-query-input">
                    Song &amp; artist
                  </label>
                  <span className="field-hint">Required</span>
                </div>
                <input
                  ref={queryRef}
                  id="request-query-input"
                  name="query"
                  type="text"
                  className="field-input"
                  required
                  minLength={2}
                  maxLength={200}
                  autoComplete="off"
                  placeholder="River Flows in You — Yiruma"
                  aria-invalid={queryErr ? "true" : undefined}
                  aria-describedby="request-query-error"
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    if (queryErr) setQueryErr("");
                  }}
                />
                {queryErr ? (
                  <p id="request-query-error" className="field-error">
                    {queryErr}
                  </p>
                ) : null}
              </div>

              <div className="field">
                <div className="field-label-row">
                  <label className="field-label" htmlFor="request-notes-input">
                    Arrangement note
                  </label>
                  <span className="field-hint">Optional</span>
                </div>
                <textarea
                  id="request-notes-input"
                  name="notes"
                  rows={1}
                  maxLength={300}
                  className="field-textarea"
                  placeholder="Rich ballad, standout vocal"
                  aria-invalid={notesErr ? "true" : undefined}
                  aria-describedby="request-notes-error"
                  value={notes}
                  onChange={(e) => {
                    setNotes(e.target.value);
                    if (notesErr) setNotesErr("");
                  }}
                />
                {notesErr ? (
                  <p id="request-notes-error" className="field-error">
                    {notesErr}
                  </p>
                ) : null}
              </div>

              <div className="field">
                <div className="field-label-row">
                  <label className="field-label" htmlFor="request-url-input">
                    Reference URL
                  </label>
                  <span className="field-hint">Optional · sheet URL (.pdf/.musicxml/.mid) or YouTube link</span>
                </div>
                <input
                  id="request-url-input"
                  name="source_url"
                  type="url"
                  inputMode="url"
                  className="field-input"
                  autoComplete="off"
                  placeholder="https://..."
                  aria-invalid={urlErr ? "true" : undefined}
                  aria-describedby="request-url-error"
                  value={sourceUrl}
                  onChange={(e) => {
                    setSourceUrl(e.target.value);
                    if (urlErr) setUrlErr("");
                  }}
                />
                {urlErr ? (
                  <p id="request-url-error" className="field-error">
                    {urlErr}
                  </p>
                ) : null}
              </div>

              <div className="field field-checkbox">
                <label className="checkbox-label" htmlFor="request-sheet-only-input">
                  <input
                    id="request-sheet-only-input"
                    name="sheet_only"
                    type="checkbox"
                    className="checkbox-input"
                    checked={sheetOnly}
                    onChange={(e) => setSheetOnly(e.target.checked)}
                  />
                  <span>Sheet music only — skip audio/video fallback if no public score is found</span>
                </label>
              </div>

              <div className="form-footer">
                <p
                  className="form-status"
                  role="status"
                  aria-live="polite"
                  data-tone={formStatus.tone !== "neutral" ? formStatus.tone : undefined}
                >
                  {formStatus.text}
                </p>
                <button type="submit" className="submit-btn" disabled={isSubmitting}>
                  {isSubmitting ? "Submitting…" : "Submit request"}
                </button>
              </div>
            </form>

            <section className="queue-section" aria-label="Request queue">
              <div className="queue-head">
                <h3 className="eyebrow">Request Queue</h3>
                <span className="queue-meta">{queueMeta}</span>
              </div>

              {requestsError && !requestsLoaded ? (
                <p className="queue-empty">Request queue is temporarily unavailable.</p>
              ) : !requestsLoaded ? (
                <p className="queue-empty">Loading recent requests…</p>
              ) : requests.length === 0 ? (
                <p className="queue-empty">No requests yet.</p>
              ) : (
                <ul className="queue-list">
                  {requests.map((req) => {
                    const statusGroup = ACTIVE_REQUEST_STATUSES.has(req.status)
                      ? req.status === "queued"
                        ? "queued"
                        : "active"
                      : req.status;
                    const sourceLabel = formatSourceKind(req.source_kind);
                    const relTime = formatRelativeTime(req.updated_at || req.created_at);
                    const details: string[] = [];
                    if (req.stage_message?.trim() && req.status !== "failed") {
                      details.push(req.stage_message.trim());
                    }
                    if (req.sheet_only) details.push("Sheet only");
                    if (sourceLabel) details.push(sourceLabel);
                    if (relTime) details.push(relTime);

                    const canListen = req.status === "completed" && Boolean(req.track_id);
                    const progress = getRequestProgress(req);
                    const isRetryingThis = retryingId === req.id;

                    return (
                      <li key={req.id} className="queue-item">
                        <div className="queue-row-top">
                          <span className="queue-query">{req.query}</span>
                          <span className="status-pill" data-status={statusGroup}>
                            <span className="status-dot" aria-hidden="true" />
                            <span>
                              {progress.isActive
                                ? `${REQUEST_STATUS_LABELS[req.status]} · ${progress.percent}%`
                                : REQUEST_STATUS_LABELS[req.status]}
                            </span>
                          </span>
                        </div>

                        <div className="queue-progress">
                          <div
                            className="progress-track"
                            role="progressbar"
                            aria-label={`${req.query} progress`}
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={progress.percent}
                          >
                            <div
                              className={`progress-fill${
                                progress.isActive
                                  ? " progress-fill--active"
                                  : progress.isFailed
                                    ? " progress-fill--failed"
                                    : ""
                              }`}
                              style={{ width: `${progress.percent}%` }}
                            />
                          </div>
                          <ol className="progress-steps" aria-label="Pipeline stages">
                            {PROGRESS_STEPS.map((label, idx) => {
                              const stateClass = progress.isFailed
                                ? " is-failed"
                                : progress.isDone || idx < progress.stepIndex
                                  ? " is-done"
                                  : idx === progress.stepIndex
                                    ? " is-current"
                                    : "";
                              return (
                                <li key={label} className={`progress-step${stateClass}`}>
                                  {label}
                                </li>
                              );
                            })}
                          </ol>
                        </div>

                        {details.length > 0 || canListen ? (
                          <div className="queue-row-meta">
                            <span className="queue-details">{details.join(" · ")}</span>
                            {canListen && req.track_id ? (
                              <button
                                type="button"
                                className="listen-btn"
                                disabled={loadingTrackId === req.track_id}
                                onClick={() => void handleListen(req.track_id as string)}
                              >
                                {loadingTrackId === req.track_id ? "Loading…" : "Listen →"}
                              </button>
                            ) : null}
                          </div>
                        ) : null}

                        {req.status === "failed" ? (
                          <div className="queue-error-row">
                            <p className="queue-error">
                              {req.error_message?.trim() || "Conversion failed."}
                            </p>
                            <button
                              type="button"
                              className="queue-retry-btn"
                              disabled={isRetryingThis}
                              onClick={() => void onRetryRequest(req)}
                            >
                              {isRetryingThis ? "Retrying…" : "Retry"}
                            </button>
                          </div>
                        ) : null}
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>
          </div>
        )}
      </div>
    </dialog>
  );
}
