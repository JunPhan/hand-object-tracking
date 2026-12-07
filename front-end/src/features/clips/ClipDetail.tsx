import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { Button } from '../../components/ui/Button';
import { FormError } from '../../components/ui/Field';
import type { Camera, Clip, ClipReview, ItemState } from '../../domain/types';
import { itemNo } from '../../domain/types';
import { clipFileName, formatBytes, formatClipRange, formatClipTime, formatSeconds, REVIEW_LABEL } from './clipFormat';

interface ClipDetailProps {
  clip: Clip;
  camera: Camera | undefined; // the registered camera, if it still exists
  canReview: boolean; // did the server follow the items right?
  canDelete: boolean;
  keeper?: Clip; // this clip repeats that one (domain/clips findDuplicates)
  getBlob: (id: string) => Promise<Blob | null>;
  onReview: (review: ClipReview) => Promise<void>;
  onDelete: () => void;
  onShowKeeper?: (clip: Clip) => void;
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-[10px] uppercase tracking-[0.16em] text-dim">{label}</dt>
      <dd className="min-w-0 tabular-nums text-ink">{children}</dd>
    </>
  );
}

// How an item's way ended, in the clip's Items row: the state's own name, the same word as
// the Monitor (ItemTrails) and the clip video (follow.draw). held: still in hand when the clip ended.
const ITEM_ENDED: Record<ItemState, string> = {
  held: 'held',
  placed: 'placed',
  returned: 'returned',
  paid: 'paid',
  gone: 'gone',
  lost: 'lost',
};

// m:ss from the start of the clip, e.g. 80000 -> "1:20".
function formatMark(ms: number) {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// Player, facts and verdict for one clip.
export function ClipDetail({
  clip,
  camera,
  canReview,
  canDelete,
  keeper,
  getBlob,
  onReview,
  onDelete,
  onShowKeeper,
}: ClipDetailProps) {
  const [video, setVideo] = useState<{ id: string; url: string | null } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  // Jump the player to a moment (ms from the start of the clip) and play.
  const seekTo = (ms: number) => {
    const el = videoRef.current;
    if (!el) return;
    el.currentTime = ms / 1000;
    void el.play();
  };

  // The object URL lives exactly as long as this clip is on screen.
  useEffect(() => {
    let active = true;
    let url: string | null = null;
    getBlob(clip.id).then(
      (blob) => {
        if (!active) return;
        url = blob ? URL.createObjectURL(blob) : null;
        setVideo({ id: clip.id, url });
      },
      () => {
        if (active) setVideo({ id: clip.id, url: null });
      },
    );
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [clip.id, getBlob]);

  const loaded = video?.id === clip.id ? video : null; // null while loading

  // Pressing the verdict that is already set takes it back.
  const handleReview = async (review: ClipReview) => {
    setBusy(true);
    setError(null);
    try {
      await onReview(clip.review === review ? 'pending' : review);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save the review.');
    } finally {
      setBusy(false);
    }
  };

  const handleDownload = () => {
    if (!loaded?.url) return;
    const link = document.createElement('a');
    link.href = loaded.url;
    link.download = clipFileName(clip);
    link.click();
  };

  const verdictClass = (review: ClipReview) => {
    if (clip.review !== review) return '';
    return review === 'false_alarm' ? 'border-alarm! bg-alarm/10! text-alarm!' : 'border-ink! text-ink!';
  };

  return (
    <div className="flex flex-col">
      <div className="flex aspect-video max-h-[55vh] w-full items-center justify-center bg-black">
        {loaded === null ? (
          <span className="text-[12px] text-dim">Loading video…</span>
        ) : loaded.url ? (
          <video
            ref={videoRef}
            key={clip.id}
            src={loaded.url}
            controls
            autoPlay
            muted
            playsInline
            className="h-full w-full"
          />
        ) : (
          <span className="text-[12px] text-alarm">The video file is missing from storage.</span>
        )}
      </div>

      <div className="space-y-4 p-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div className="text-[12px] text-ink">
            <span className="text-ink">{clip.label}</span> ·{' '}
            {clip.parts?.length ? clip.parts.map((p) => p.cameraName).join(' → ') : (camera?.name ?? clip.cameraName)}
            {camera?.location ? <span className="text-dim"> · {camera.location}</span> : null}
          </div>
          <span className="text-[10px] uppercase tracking-[0.16em] text-dim">
            {clip.trigger === 'sensor' ? 'sensor' : `${clip.items?.length ?? 0} item(s) followed`}
          </span>
        </div>

        <dl className="grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-4 gap-y-1.5 text-[12px]">
          <Row label="Time">{formatClipRange(clip)}</Row>
          {keeper && (
            <Row label="Duplicate">
              <span className="text-dim">Every item here is also in </span>
              <button
                type="button"
                onClick={() => onShowKeeper?.(keeper)}
                className="border border-line px-1.5 py-0.5 text-[11px] text-ink hover:bg-white/5"
              >
                {formatClipTime(keeper.startedAt)} ·{' '}
                {keeper.parts?.length ? keeper.parts.map((p) => p.cameraName).join(' → ') : keeper.cameraName}
              </button>
            </Row>
          )}
          <Row label="Length">{formatSeconds(clip.durationMs)}</Row>
          {clip.parts && clip.parts.length > 1 && (
            <Row label="Cameras">
              <div className="flex flex-wrap items-center gap-1.5">
                {clip.parts.map((p, i) => (
                  <span key={`${p.cameraId}-${p.offsetMs}`} className="flex items-center gap-1.5">
                    {i > 0 && <span className="text-dim">→</span>}
                    <button
                      type="button"
                      onClick={() => seekTo(p.offsetMs)}
                      className="border border-line px-1.5 py-0.5 text-[11px] text-ink hover:bg-white/5"
                    >
                      {p.cameraName} {formatMark(p.offsetMs)}
                    </button>
                  </span>
                ))}
              </div>
            </Row>
          )}
          {clip.sensorName && (
            <Row label="Sensor">
              {clip.trigger === 'sensor' ? `${clip.sensorName} triggered it` : `${clip.sensorName} also fired`}
            </Row>
          )}
          {clip.items?.length ? (
            <Row label="Items">
              <div className="space-y-1">
                {clip.items.map((it) => (
                  <div key={it.id} className="flex flex-wrap items-center gap-1.5">
                    <span className="text-dim">{`Item ${itemNo(it)} · ${it.trackId !== null ? `#${it.trackId}` : 'person not told'}${[it.name, it.colour].some(Boolean) ? ` · ${[it.name, it.colour].filter(Boolean).join(' ')}` : ''}${it.from ? ` · from ${it.from}` : ''}${it.certain ? '' : ' (unsure)'}`}</span>
                    <button
                      type="button"
                      onClick={() => seekTo(it.pickOffsetMs)}
                      className="border border-line px-1.5 py-0.5 text-[11px] text-ink hover:bg-white/5"
                    >
                      taken {formatMark(it.pickOffsetMs)}
                    </button>
                    {it.endOffsetMs !== null ? (
                      <button
                        type="button"
                        onClick={() => seekTo(it.endOffsetMs ?? 0)}
                        className="border border-line px-1.5 py-0.5 text-[11px] text-ink hover:bg-white/5"
                      >
                        {ITEM_ENDED[it.state]} {formatMark(it.endOffsetMs)}
                      </button>
                    ) : (
                      <span className="text-dim">{ITEM_ENDED[it.state]}</span>
                    )}
                  </div>
                ))}
              </div>
            </Row>
          ) : null}
          {clip.description && <Row label="Note">{clip.description}</Row>}
          <Row label="File">
            {formatBytes(clip.sizeBytes)} · {clip.mimeType.split(';')[0]}
          </Row>
          <Row label="Review">
            {REVIEW_LABEL[clip.review]}
            {clip.reviewedBy && clip.reviewedAt && (
              <span className="text-dim">
                {' '}
                · {clip.reviewedBy}, {formatClipTime(clip.reviewedAt)}
              </span>
            )}
          </Row>
        </dl>

        {canReview && (
          <div className="flex flex-wrap gap-2" role="group" aria-label="Review">
            <Button
              variant="ghost"
              aria-pressed={clip.review === 'confirmed'}
              className={verdictClass('confirmed')}
              disabled={busy}
              onClick={() => void handleReview('confirmed')}
            >
              Correct
            </Button>
            <Button
              variant="ghost"
              aria-pressed={clip.review === 'false_alarm'}
              className={verdictClass('false_alarm')}
              disabled={busy}
              onClick={() => void handleReview('false_alarm')}
            >
              Wrong
            </Button>
          </div>
        )}
        <FormError message={error} />

        <div className="flex flex-wrap gap-2 border-t border-line pt-4">
          <Button
            variant="ghost"
            onClick={handleDownload}
            disabled={loaded === null}
            disabledReason={loaded && !loaded.url ? 'The video file is missing from storage.' : null}
          >
            Download clip
          </Button>
          {canDelete && (
            <Button variant="danger" onClick={onDelete}>
              Delete clip
            </Button>
          )}
        </div>

        <div className="text-[11px] text-dim">
          ↑ ↓ previous / next clip{canReview ? ' · C correct · W wrong (again to undo)' : ''}
          {canDelete ? ' · X tick for delete' : ''}
        </div>
      </div>
    </div>
  );
}