import { REQUEST_STATUS_LABELS, getRequestProgress } from "../api";
import type { CoverRequest } from "../types";

interface RequestProgressBannerProps {
  request: CoverRequest;
  activeCount: number;
  isRetrying: boolean;
  retryError?: string;
  onOpenDialog: () => void;
  onListen: (trackId: string) => void;
  onRetry: (req: CoverRequest) => Promise<void>;
  onDismiss: (req: CoverRequest) => void;
}

export function RequestProgressBanner({
  request,
  activeCount,
  isRetrying,
  retryError,
  onOpenDialog,
  onListen,
  onRetry,
  onDismiss,
}: RequestProgressBannerProps) {
  const progress = getRequestProgress(request);
  const statusLabel = REQUEST_STATUS_LABELS[request.status];
  const rightReadout = progress.isActive
    ? `${statusLabel} · ${progress.percent}%`
    : progress.isDone
      ? "Ready"
      : "Failed";

  const detailText = progress.isFailed
    ? retryError?.trim() ||
      request.error_message?.trim() ||
      request.stage_message?.trim() ||
      "Conversion failed."
    : request.stage_message?.trim() ||
      (progress.isDone ? "Published and ready to play." : "Waiting for local worker…");

  const extraActive = activeCount > 1 ? activeCount - 1 : 0;

  return (
    <aside
      className="progress-banner-wrap shell-wide"
      role="status"
      aria-live="polite"
      aria-label="Cover request progress"
    >
      <div
        className="progress-banner"
        data-state={progress.isFailed ? "failed" : progress.isDone ? "completed" : "active"}
      >
        <div className="progress-banner-top">
          <div className="progress-banner-title-group">
            <span
              className={`progress-banner-dot${
                progress.isActive
                  ? " progress-banner-dot--active"
                  : progress.isFailed
                    ? " progress-banner-dot--failed"
                    : " progress-banner-dot--done"
              }`}
              aria-hidden="true"
            />
            <span className="progress-banner-title">{request.query}</span>
            {extraActive > 0 ? (
              <span className="progress-banner-extra">+{extraActive} more</span>
            ) : null}
          </div>
          <span className="progress-banner-readout">{rightReadout}</span>
        </div>

        <div
          className="progress-track"
          role="progressbar"
          aria-label={`${request.query} progress`}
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

        <div className="progress-banner-bottom">
          <p className={`progress-banner-detail${progress.isFailed ? " is-error" : ""}`}>
            {detailText}
          </p>
          <div className="progress-banner-actions">
            {progress.isDone && request.track_id ? (
              <button
                type="button"
                className="banner-action-btn banner-action-btn--primary"
                onClick={() => onListen(request.track_id as string)}
              >
                Listen →
              </button>
            ) : null}
            {progress.isFailed ? (
              <button
                type="button"
                className="banner-action-btn banner-action-btn--primary"
                disabled={isRetrying}
                onClick={() => void onRetry(request)}
              >
                {isRetrying ? "Retrying…" : "Retry"}
              </button>
            ) : null}
            <button type="button" className="banner-action-btn" onClick={onOpenDialog}>
              Queue
            </button>
            {!progress.isActive ? (
              <button
                type="button"
                className="banner-action-btn"
                onClick={() => onDismiss(request)}
              >
                Dismiss
              </button>
            ) : null}
          </div>
        </div>
      </div>
    </aside>
  );
}
