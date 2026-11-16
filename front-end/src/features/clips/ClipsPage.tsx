import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { useSearchParams } from 'react-router';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { ConfirmDialog } from '../../components/ui/ConfirmDialog';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import type { Clip, ClipReview } from '../../domain/types';
import { useCan } from '../auth/authContext';
import { useCameraRegistry } from '../cameras/cameraRegistryContext';
import { ClipDetail } from './ClipDetail';
import { formatBytes, formatClipTime, formatSeconds } from './clipFormat';
import {
  cameraOptions,
  hasFilters,
  matchesFilters,
  PERIOD_LABEL,
  readFilters,
  type ClipFilters,
  type PeriodFilter,
} from './clipFilters';
import { useClipLibrary } from './clipLibraryContext';

const REVIEW_BADGE: Record<ClipReview, { label: string; tone: 'ink' | 'dim' | 'alarm' }> = {
  pending: { label: 'New', tone: 'ink' },
  confirmed: { label: 'Correct', tone: 'ink' },
  false_alarm: { label: 'Wrong', tone: 'alarm' },
};

function FilterSelect({ label, value, onChange, children }: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  children: ReactNode;
}) {
  return (
    <label className="flex items-center gap-2 text-[10px] uppercase tracking-[0.16em] text-dim">
      {label}
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="border border-line bg-plate px-2 py-1 text-[11px] normal-case tracking-normal text-ink"
      >
        {children}
      </select>
    </label>
  );
}

// Keys typed into a form control, or a focused video's seek arrows, are not ours.
function isTypingTarget(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|SELECT|TEXTAREA|VIDEO)$/.test(target.tagName));
}

// Every clip: filter, play, review (the items followed right / wrong), download, delete.
export function ClipsPage() {
  const library = useClipLibrary();
  const { cameras } = useCameraRegistry();
  const canReview = useCan('clips.review');
  const canDelete = useCan('clips.delete');
  const [params, setParams] = useSearchParams();
  const [deleting, setDeleting] = useState<Clip | null>(null);
  // "Today" and friends count from when the page opened.
  const [now] = useState(() => Date.now());

  const filters = useMemo(() => readFilters(params), [params]);
  const filtered = useMemo(
    () => library.clips.filter((clip) => matchesFilters(clip, filters, now)),
    [library.clips, filters, now],
  );
  const selected = filtered.find((c) => c.id === params.get('clip')) ?? filtered[0] ?? null;
  const selectedIndex = selected ? filtered.indexOf(selected) : -1;
  const totalBytes = library.clips.reduce((sum, c) => sum + c.sizeBytes, 0);
  const cameraChoices = cameraOptions(library.clips, cameras);

  const updateParams = (changes: Record<string, string | null>) => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        for (const [key, value] of Object.entries(changes)) {
          if (value === null || value === 'all') next.delete(key);
          else next.set(key, value);
        }
        return next;
      },
      { replace: true },
    );
  };
  const setFilter = (key: keyof ClipFilters, value: string) => updateParams({ [key]: value });
  const select = (clip: Clip | null | undefined) => {
    if (clip) updateParams({ clip: clip.id });
  };

  // The neighbour to show once `clip` leaves the list.
  const neighbourOf = (clip: Clip) => {
    const index = filtered.indexOf(clip);
    return filtered[index + 1] ?? filtered[index - 1] ?? null;
  };

  const handleReview = async (clip: Clip, review: ClipReview) => {
    const neighbour = neighbourOf(clip);
    const updated = await library.review(clip.id, review);
    // Reviewing through the "Not reviewed" list moves straight on to the next.
    if (!matchesFilters(updated, filters, now)) updateParams({ clip: neighbour?.id ?? null });
  };

  const handleDelete = async (clip: Clip) => {
    const neighbour = neighbourOf(clip);
    await library.remove(clip.id);
    updateParams({ clip: neighbour?.id ?? null });
  };

  // ↑/↓ (or K/J) walk the list; T and F set the verdict.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
      if (isTypingTarget(event.target) || document.querySelector('dialog[open]')) return;
      const key = event.key.toLowerCase();
      if (key === 'arrowdown' || key === 'j') {
        event.preventDefault();
        select(filtered[selectedIndex + 1]);
      } else if (key === 'arrowup' || key === 'k') {
        event.preventDefault();
        select(filtered[selectedIndex - 1]);
      } else if (selected && canReview && (key === 'c' || key === 'w')) {
        const verdict: ClipReview = key === 'c' ? 'confirmed' : 'false_alarm';
        void handleReview(selected, selected.review === verdict ? 'pending' : verdict).catch(() => {});
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  // Keep the selected row in view as the arrows move it.
  useEffect(() => {
    if (selected) document.getElementById(`clip-row-${selected.id}`)?.scrollIntoView({ block: 'nearest' });
  }, [selected]);

  const selectedCamera = selected?.cameraId ? cameras.find((c) => c.id === selected.cameraId) : undefined;

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line px-4 py-3">
        <div className="mr-auto text-[10px] uppercase tracking-[0.16em] text-dim">
          Clips · {library.clips.length} · {formatBytes(totalBytes)}
          {library.pendingCount > 0 && <span className="text-ink"> · {library.pendingCount} not reviewed</span>}
        </div>
        <FilterSelect label="Camera" value={filters.camera} onChange={(v) => setFilter('camera', v)}>
          <option value="all">All cameras</option>
          {cameraChoices.map((option) => (
            <option key={option.key} value={option.key}>
              {option.label}
            </option>
          ))}
          {filters.camera !== 'all' && !cameraChoices.some((o) => o.key === filters.camera) && (
            <option value={filters.camera}>
              {cameras.find((c) => c.id === filters.camera)?.name ?? 'Unknown camera'}
            </option>
          )}
        </FilterSelect>
        <FilterSelect label="Review" value={filters.review} onChange={(v) => setFilter('review', v)}>
          <option value="all">All</option>
          <option value="pending">Not reviewed</option>
          <option value="confirmed">Correct</option>
          <option value="false_alarm">Wrong</option>
        </FilterSelect>
        <FilterSelect label="When" value={filters.period} onChange={(v) => setFilter('period', v)}>
          {(Object.keys(PERIOD_LABEL) as PeriodFilter[]).map((period) => (
            <option key={period} value={period}>
              {PERIOD_LABEL[period]}
            </option>
          ))}
        </FilterSelect>
      </div>

      {library.error && <div className="px-4 py-3 text-[12px] text-alarm">{library.error}</div>}

      {library.loading ? (
        <div className="px-4 py-8 text-[12px] text-dim">Loading clips…</div>
      ) : library.clips.length === 0 ? (
        <div className="px-4 py-8 text-[12px] text-dim">
          No clips yet. Each time someone picks up an item, the server saves a clip of its way here, from a moment before the pick to a moment after it is put down.
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col md:flex-row">
          <div className="max-h-[40vh] min-h-0 overflow-y-auto border-b border-line md:max-h-none md:w-[480px] md:shrink-0 md:border-b-0 md:border-r">
            {filtered.length === 0 ? (
              <div className="space-y-3 px-4 py-8 text-[12px] text-dim">
                <div>No clips match these filters.</div>
                {hasFilters(filters) && (
                  <Button variant="ghost" onClick={() => updateParams({ camera: null, review: null, period: null })}>
                    Clear filters
                  </Button>
                )}
              </div>
            ) : (
              <table className={tableClass}>
                <thead className="sticky top-0 bg-console">
                  <tr>
                    <th className={thClass}>Time</th>
                    <th className={thClass}>Camera</th>
                    <th className={`${thClass} text-right`}>Length</th>
                    <th className={`${thClass} text-right`}>Items</th>
                    <th className={thClass}>Review</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((clip) => {
                    const isSelected = clip.id === selected?.id;
                    const badge = REVIEW_BADGE[clip.review];
                    return (
                      <tr
                        key={clip.id}
                        id={`clip-row-${clip.id}`}
                        onClick={() => select(clip)}
                        aria-selected={isSelected}
                        className={`cursor-pointer ${isSelected ? 'bg-plate' : 'hover:bg-plate/60'}`}
                      >
                        <td className={`${tdClass} border-l-2 ${isSelected ? 'border-l-ink text-ink' : 'border-l-transparent'}`}>
                          {/* focusable handle for the row; its click bubbles to the row */}
                          <button type="button" className="text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink">
                            {formatClipTime(clip.startedAt)}
                          </button>
                        </td>
                        <td className={`${tdClass} max-w-[120px] truncate text-dim`}>
                          {cameras.find((c) => c.id === clip.cameraId)?.name ?? clip.cameraName}
                        </td>
                        <td className={`${tdClass} text-right text-dim`}>{formatSeconds(clip.durationMs)}</td>
                        <td className={`${tdClass} text-right`}>
                          {clip.trigger === 'sensor' ? 'sensor' : (clip.items?.length ?? 0)}
                        </td>
                        <td className={tdClass}>
                          <Badge tone={badge.tone}>{badge.label}</Badge>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>

          <div className="min-h-0 min-w-0 flex-1 overflow-y-auto">
            {selected ? (
              <ClipDetail
                clip={selected}
                camera={selectedCamera}
                canReview={canReview}
                canDelete={canDelete}
                getBlob={library.getBlob}
                onReview={(review) => handleReview(selected, review)}
                onDelete={() => setDeleting(selected)}
              />
            ) : (
              <div className="px-4 py-8 text-[12px] text-dim">—</div>
            )}
          </div>
        </div>
      )}

      {deleting && (
        <ConfirmDialog
          title="Delete clip"
          message={`Delete the clip from ${formatClipTime(deleting.startedAt)} (${deleting.cameraName})? The video is removed from this browser and can't be recovered.`}
          confirmLabel="Delete clip"
          onConfirm={() => handleDelete(deleting)}
          onClose={() => setDeleting(null)}
        />
      )}
    </div>
  );
}
