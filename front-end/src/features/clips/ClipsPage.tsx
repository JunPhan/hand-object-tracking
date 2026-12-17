import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { useSearchParams } from 'react-router';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { ConfirmDialog } from '../../components/ui/ConfirmDialog';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import { clipSummary, clipWords } from '../../domain/clips';
import type { Clip, ClipReview } from '../../domain/types';
import { useCan } from '../auth/authContext';
import { useCameraRegistry } from '../cameras/cameraRegistryContext';
import { ClipAccessDialog } from './ClipAccessDialog';
import { ClipDetail } from './ClipDetail';
import { formatBytes, formatClipTime, formatSeconds } from './clipFormat';
import {
  cameraOptions,
  CLEARED_FILTERS,
  hasFilters,
  matchesFilters,
  PERIOD_LABEL,
  readFilters,
  type ClipFacts,
  type ClipFilters,
  type PeriodFilter,
} from './clipFilters';
import { useClipLibrary } from './clipLibraryContext';

const REVIEW_BADGE: Record<ClipReview, { label: string; tone: 'ink' | 'dim' | 'alarm' }> = {
  pending: { label: 'New', tone: 'ink' },
  confirmed: { label: 'Correct', tone: 'ink' },
  false_alarm: { label: 'Wrong', tone: 'alarm' },
};

const controlClass = 'border border-line bg-plate px-2 py-1 text-[11px] normal-case tracking-normal text-ink';
const tickClass = 'h-3.5 w-3.5 cursor-pointer accent-[var(--color-ink)]';

function FilterSelect({ label, value, onChange, children }: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  children: ReactNode;
}) {
  return (
    <label className="flex items-center gap-2 text-[10px] uppercase tracking-[0.16em] text-dim">
      {label}
      <select value={value} onChange={(event) => onChange(event.target.value)} className={controlClass}>
        {children}
      </select>
    </label>
  );
}

// Search: runs on Enter or the magnifier, not on every key (a day holds
// hundreds of clips). Emptying the box shows every clip again at once.
function SearchBox({ initial, onSearch }: { initial: string; onSearch: (q: string) => void }) {
  const [draft, setDraft] = useState(initial);
  return (
    <form
      role="search"
      className="flex items-center gap-2 text-[10px] uppercase tracking-[0.16em] text-dim"
      onSubmit={(event) => {
        event.preventDefault();
        onSearch(draft);
      }}
    >
      <label htmlFor="clip-search">Search</label>
      <div className="flex">
        <input
          id="clip-search"
          type="search"
          value={draft}
          onChange={(event) => {
            setDraft(event.target.value);
            if (!event.target.value && initial) onSearch('');
          }}
          placeholder="món 12, #754, bottle, xanh…"
          className={`${controlClass} w-48`}
        />
        <button
          type="submit"
          aria-label="Search"
          title="Search (Enter)"
          className="border border-l-0 border-line bg-plate px-2 text-dim hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink"
        >
          <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
            <circle cx="7" cy="7" r="4.5" />
            <path d="M10.5 10.5 14 14" />
          </svg>
        </button>
      </div>
    </form>
  );
}

// Keys typed into a form control, or a focused video's seek arrows, are not ours.
function isTypingTarget(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|SELECT|TEXTAREA|VIDEO)$/.test(target.tagName));
}

const ROW_GUESS_PX = 33; // a row's height until the first one drawn is measured
const OVERSCAN = 20; // rows drawn above and below the ones in sight

// Only the rows in sight (and a margin) are drawn, with empty space for the
// rest: the server keeps thousands of clips, and drawing them all made every
// click and arrow key redraw the whole table.
function useRowWindow(count: number) {
  const [box, setBox] = useState<HTMLDivElement | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const attachBox = useCallback((el: HTMLDivElement | null) => {
    boxRef.current = el;
    setBox(el);
  }, []);
  const [view, setView] = useState({ top: 0, height: 800 });
  const [rowPx, setRowPx] = useState(ROW_GUESS_PX);
  const [headPx, setHeadPx] = useState(0);

  useEffect(() => {
    if (!box) return;
    let frame = 0;
    const read = () => {
      frame = 0;
      setView({ top: box.scrollTop, height: box.clientHeight });
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(read);
    };
    const observer = new ResizeObserver(read); // also fires once on observe
    observer.observe(box);
    box.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      box.removeEventListener('scroll', onScroll);
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [box]);

  // The second row drawn measures the row pitch (its top minus the first's).
  const measureRow = useCallback((row: HTMLTableRowElement | null) => {
    const prev = row?.previousElementSibling;
    if (!row || !(prev instanceof HTMLElement)) return;
    const pitch = row.getBoundingClientRect().top - prev.getBoundingClientRect().top;
    if (pitch > 0) setRowPx(pitch);
  }, []);
  const measureHead = useCallback((head: HTMLTableSectionElement | null) => {
    if (head) setHeadPx(head.getBoundingClientRect().height);
  }, []);

  // Scroll just enough to show row `index` (the arrows move the selection).
  const reveal = useCallback(
    (index: number) => {
      const box = boxRef.current;
      if (!box || index < 0) return;
      const top = index * rowPx; // below the sticky header
      if (top < box.scrollTop) box.scrollTop = top;
      else if (headPx + top + rowPx > box.scrollTop + box.clientHeight)
        box.scrollTop = headPx + top + rowPx - box.clientHeight;
    },
    [rowPx, headPx],
  );

  const first = Math.max(0, Math.floor((view.top - headPx) / rowPx) - OVERSCAN);
  const last = Math.min(count, Math.ceil((view.top + view.height - headPx) / rowPx) + OVERSCAN);
  return {
    attachBox,
    measureRow,
    measureHead,
    reveal,
    first,
    last,
    padTop: first * rowPx,
    padBottom: Math.max(0, count - last) * rowPx,
  };
}

function Spacer({ px, cols }: { px: number; cols: number }) {
  if (px <= 0) return null;
  return (
    <tr aria-hidden="true">
      <td colSpan={cols} style={{ height: px, padding: 0, border: 0 }} />
    </tr>
  );
}

function countClips(n: number): string {
  return `${n} clip${n === 1 ? '' : 's'}`;
}

// Every clip: filter, search, play, review (the items followed right / wrong),
// download, delete; and the day's cleanup of clips that repeat another.
export function ClipsPage() {
  const library = useClipLibrary();
  const { cameras } = useCameraRegistry();
  const canReview = useCan('clips.review');
  const canDelete = useCan('clips.delete');
  const canAudit = useCan('clips.audit');
  const [showAccess, setShowAccess] = useState(false);
  const [params, setParams] = useSearchParams();
  const [deleting, setDeleting] = useState<Clip | null>(null);
  const [ticked, setTicked] = useState<Set<string>>(() => new Set());
  const [deletingMany, setDeletingMany] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  // "Today" and friends count from when the page opened.
  const [now] = useState(() => Date.now());

  // The filters without ?clip=, so picking a clip does not re-filter the list.
  const filterQuery = (() => {
    const rest = new URLSearchParams(params);
    rest.delete('clip');
    return rest.toString();
  })();
  const filters = useMemo(() => readFilters(new URLSearchParams(filterQuery)), [filterQuery]);
  const { duplicates } = library;

  // What each clip can be searched by, worked out once per list (not per keystroke).
  const facts = useMemo(() => {
    const out = new Map<string, ClipFacts>();
    for (const clip of library.clips) {
      const names = [clip.cameraName, ...(clip.parts ?? []).map((p) => p.cameraName)];
      for (const id of clip.cameraIds ?? (clip.cameraId ? [clip.cameraId] : [])) {
        const camera = cameras.find((c) => c.id === id);
        if (camera) names.push(camera.name);
      }
      out.set(clip.id, { duplicate: duplicates.has(clip.id), words: clipWords(clip, names) });
    }
    return out;
  }, [library.clips, cameras, duplicates]);
  const factsOf = (clip: Clip): ClipFacts =>
    facts.get(clip.id) ?? { duplicate: duplicates.has(clip.id), words: clipWords(clip, [clip.cameraName]) };

  const filtered = useMemo(
    () =>
      library.clips.filter((clip) =>
        matchesFilters(clip, filters, now, facts.get(clip.id) ?? { duplicate: false, words: [] }),
      ),
    [library.clips, filters, now, facts],
  );
  const selected = filtered.find((c) => c.id === params.get('clip')) ?? filtered[0] ?? null;
  const selectedIndex = selected ? filtered.indexOf(selected) : -1;
  const totalBytes = library.clips.reduce((sum, c) => sum + c.sizeBytes, 0);
  const cameraChoices = cameraOptions(library.clips, cameras);

  // Ticks on clips that are gone (deleted elsewhere) or filtered away do not count.
  const tickedClips = filtered.filter((c) => ticked.has(c.id));
  const tickedBytes = tickedClips.reduce((sum, c) => sum + c.sizeBytes, 0);
  const tickedCorrect = tickedClips.filter((c) => c.review === 'confirmed').length;
  const duplicatesInView = filtered.filter((c) => duplicates.has(c.id) && c.review !== 'confirmed');
  const allTicked = filtered.length > 0 && tickedClips.length === filtered.length;

  const updateParams = (changes: Record<string, string | null>) => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        for (const [key, value] of Object.entries(changes)) {
          if (value === null || value === 'all' || value === '') next.delete(key);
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

  const toggleTick = (id: string) => {
    setNotice(null);
    setTicked((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };
  const tickAll = () => {
    setNotice(null);
    setTicked(allTicked ? new Set() : new Set(filtered.map((c) => c.id)));
  };
  const tickDuplicates = () => {
    setNotice(null);
    setTicked(new Set(duplicatesInView.map((c) => c.id)));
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
    if (!matchesFilters(updated, filters, now, factsOf(updated))) updateParams({ clip: neighbour?.id ?? null });
  };

  const handleDelete = async (clip: Clip) => {
    const neighbour = neighbourOf(clip);
    await library.remove(clip.id);
    updateParams({ clip: neighbour?.id ?? null });
  };

  const handleDeleteMany = async () => {
    const ids = tickedClips.map((c) => c.id);
    const { deleted, kept } = await library.removeMany(ids);
    const gone = new Set(deleted);
    const bytes = tickedClips.filter((c) => gone.has(c.id)).reduce((sum, c) => sum + c.sizeBytes, 0);
    if (selected && gone.has(selected.id)) {
      const after = filtered.slice(selectedIndex + 1).find((c) => !gone.has(c.id));
      const before = filtered.slice(0, selectedIndex).reverse().find((c) => !gone.has(c.id));
      updateParams({ clip: (after ?? before)?.id ?? null });
    }
    setTicked(new Set());
    setNotice(
      `Deleted ${countClips(deleted.length)} (${formatBytes(bytes)}).` +
        (kept.length ? ` Kept ${countClips(kept.length)} reviewed Correct.` : ''),
    );
  };

  // ↑/↓ (or K/J) walk the list; C and W set the verdict; X ticks the clip.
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
      } else if (selected && key === 'x') {
        if (canDelete) toggleTick(selected.id);
        else setNotice('Only an admin can tick clips to delete them.');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  // Keep the selected row in view as the arrows move it.
  const { attachBox, measureRow, measureHead, reveal, first, last, padTop, padBottom } = useRowWindow(filtered.length);
  useEffect(() => {
    reveal(selectedIndex);
  }, [selected?.id, selectedIndex, reveal]);

  const selectedCamera = selected?.cameraId ? cameras.find((c) => c.id === selected.cameraId) : undefined;
  const keeperId = selected ? duplicates.get(selected.id) : undefined;
  const keeper = keeperId ? library.clips.find((c) => c.id === keeperId) : undefined;

  const showKeeper = (clip: Clip) => {
    // the clip to keep may be filtered away (e.g. "Only duplicates"): show it anyway
    if (!filtered.includes(clip)) updateParams({ ...CLEARED_FILTERS, day: filters.day || null, clip: clip.id });
    else select(clip);
  };

  const noTicksReason = 'Tick clips first (the box on a row, X, or Select duplicates).';

  return (
    <div className="flex h-full flex-col">
      <div className="px-4 pt-3 text-[10px] uppercase tracking-[0.16em] text-dim">
        Clips · {library.clips.length} · {formatBytes(totalBytes)}
        {library.pendingCount > 0 && <span className="text-ink"> · {library.pendingCount} not reviewed</span>}
      </div>
      {/* the filters, one row (scrolls sideways on a narrow screen) */}
      <div className="flex items-center gap-x-4 overflow-x-auto border-b border-line px-4 pb-3 pt-2 [&>*]:shrink-0">
        <SearchBox key={filters.q} initial={filters.q} onSearch={(q) => setFilter('q', q.trim())} />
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
        <FilterSelect
          label="When"
          value={filters.day ? 'day' : filters.period}
          onChange={(v) => updateParams({ period: v === 'day' ? null : v, day: null })}
        >
          {(Object.keys(PERIOD_LABEL) as PeriodFilter[]).map((period) => (
            <option key={period} value={period}>
              {PERIOD_LABEL[period]}
            </option>
          ))}
          {filters.day && <option value="day">The day picked</option>}
        </FilterSelect>
        <label className="flex items-center gap-2 text-[10px] uppercase tracking-[0.16em] text-dim">
          Day
          <input
            type="date"
            value={filters.day}
            onChange={(event) => updateParams({ day: event.target.value || null, period: null })}
            className={controlClass}
          />
        </label>
      </div>

      {/* duplicates and the cleanup */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-2 text-[11px]">
        <FilterSelect label="Duplicates" value={filters.dup} onChange={(v) => setFilter('dup', v)}>
          <option value="all">Show</option>
          <option value="only">Only duplicates</option>
          <option value="hide">Hide</option>
        </FilterSelect>
        {canDelete && library.clips.length > 0 && (
          <>
            <Button
              variant="ghost"
              className="px-2! py-1!"
              onClick={tickDuplicates}
              disabledReason={
                duplicatesInView.length ? null : 'No duplicates in this view: no clip here repeats a bigger one of its day.'
              }
            >
              Select duplicates ({duplicatesInView.length})
            </Button>
            <Button
              variant="danger"
              className="px-2! py-1!"
              onClick={() => setDeletingMany(true)}
              disabledReason={
                !tickedClips.length
                  ? noTicksReason
                  : tickedClips.length === tickedCorrect
                    ? 'Every ticked clip is reviewed Correct, and Correct clips are kept.'
                    : null
              }
            >
              Delete {countClips(tickedClips.length)}
            </Button>
            {tickedClips.length > 0 && (
              <>
                <span className="text-dim">{formatBytes(tickedBytes)}</span>
                <button type="button" onClick={() => setTicked(new Set())} className="text-dim underline hover:text-ink">
                  Clear ticks
                </button>
              </>
            )}
          </>
        )}
        {notice && (
          <span role="status" className={canDelete ? 'text-ink' : 'text-dim'}>
            {notice}
          </span>
        )}
        {canAudit && (
          <Button variant="ghost" className="ml-auto px-2! py-1!" onClick={() => setShowAccess(true)}>
            Access log
          </Button>
        )}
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
          <div
            ref={attachBox}
            className="max-h-[40vh] min-h-0 overflow-y-auto border-b border-line md:max-h-none md:w-[560px] md:shrink-0 md:border-b-0 md:border-r lg:w-[720px]">
            {filtered.length === 0 ? (
              <div className="space-y-3 px-4 py-8 text-[12px] text-dim">
                <div>No clips match these filters.</div>
                {hasFilters(filters) && (
                  <Button variant="ghost" onClick={() => updateParams(CLEARED_FILTERS)}>
                    Clear filters
                  </Button>
                )}
              </div>
            ) : (
              <table className={tableClass}>
                <thead ref={measureHead} className="sticky top-0 bg-console">
                  <tr>
                    {canDelete && (
                      <th className={`${thClass} w-8`}>
                        <input
                          type="checkbox"
                          checked={allTicked}
                          onChange={tickAll}
                          aria-label={allTicked ? 'Untick every clip shown' : 'Tick every clip shown'}
                          title={allTicked ? 'Untick every clip shown' : 'Tick every clip shown'}
                          className={tickClass}
                        />
                      </th>
                    )}
                    <th className={thClass}>Time</th>
                    <th className={thClass}>Camera</th>
                    <th className={thClass}>Description</th>
                    <th className={`${thClass} text-right`}>Length</th>
                    <th className={thClass}>Review</th>
                  </tr>
                </thead>
                <tbody>
                  <Spacer px={padTop} cols={canDelete ? 6 : 5} />
                  {filtered.slice(first, last).map((clip, i) => {
                    const isSelected = clip.id === selected?.id;
                    const badge = REVIEW_BADGE[clip.review];
                    const summary = clipSummary(clip);
                    const duplicate = duplicates.has(clip.id);
                    return (
                      <tr
                        key={clip.id}
                        ref={i === 1 ? measureRow : undefined}
                        id={`clip-row-${clip.id}`}
                        onClick={() => select(clip)}
                        aria-selected={isSelected}
                        className={`cursor-pointer ${isSelected ? 'bg-plate' : 'hover:bg-plate/60'}`}
                      >
                        {canDelete && (
                          <td
                            className={`${tdClass} border-l-2 ${isSelected ? 'border-l-ink' : 'border-l-transparent'}`}
                            onClick={(event) => event.stopPropagation()}
                          >
                            <input
                              type="checkbox"
                              checked={ticked.has(clip.id)}
                              onChange={() => toggleTick(clip.id)}
                              aria-label={`Tick the clip from ${formatClipTime(clip.startedAt)}`}
                              className={tickClass}
                            />
                          </td>
                        )}
                        <td
                          className={`${tdClass} whitespace-nowrap ${canDelete ? '' : `border-l-2 ${isSelected ? 'border-l-ink' : 'border-l-transparent'}`} ${isSelected ? 'text-ink' : ''}`}
                        >
                          {/* focusable handle for the row; its click bubbles to the row */}
                          <button type="button" className="text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink">
                            {formatClipTime(clip.startedAt)}
                          </button>
                        </td>
                        <td className={`${tdClass} max-w-[110px] truncate text-dim`}>
                          {clip.parts && clip.parts.length > 1
                            ? clip.parts.map((p) => p.cameraName).join(' → ')
                            : (cameras.find((c) => c.id === clip.cameraId)?.name ?? clip.cameraName)}
                        </td>
                        <td className={`${tdClass} max-w-[260px]`} title={clip.description || summary}>
                          <div className="flex items-center gap-1.5">
                            {duplicate && <Badge tone="dim">Dup</Badge>}
                            <span className="truncate">{summary}</span>
                          </div>
                        </td>
                        <td className={`${tdClass} text-right text-dim`}>{formatSeconds(clip.durationMs)}</td>
                        <td className={tdClass}>
                          <Badge tone={badge.tone}>{badge.label}</Badge>
                        </td>
                      </tr>
                    );
                  })}
                  <Spacer px={padBottom} cols={canDelete ? 6 : 5} />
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
                keeper={keeper}
                getBlob={library.getBlob}
                onReview={(review) => handleReview(selected, review)}
                onDelete={() => setDeleting(selected)}
                onShowKeeper={showKeeper}
              />
            ) : (
              <div className="px-4 py-8 text-[12px] text-dim">—</div>
            )}
          </div>
        </div>
      )}

      {showAccess && <ClipAccessDialog onClose={() => setShowAccess(false)} />}
      {deleting && (
        <ConfirmDialog
          title="Delete clip"
          message={`Delete the clip from ${formatClipTime(deleting.startedAt)} (${deleting.cameraName})? The video is removed from the server and can't be recovered.`}
          confirmLabel="Delete clip"
          onConfirm={() => handleDelete(deleting)}
          onClose={() => setDeleting(null)}
        />
      )}
      {deletingMany && (
        <ConfirmDialog
          title="Delete clips"
          message={
            `Delete ${countClips(tickedClips.length - tickedCorrect)} (${formatBytes(
              tickedClips.filter((c) => c.review !== 'confirmed').reduce((sum, c) => sum + c.sizeBytes, 0),
            )})? The videos are removed from the server and can't be recovered.` +
            (tickedCorrect ? ` ${countClips(tickedCorrect)} reviewed Correct ${tickedCorrect === 1 ? 'is' : 'are'} kept.` : '')
          }
          confirmLabel={`Delete ${countClips(tickedClips.length - tickedCorrect)}`}
          onConfirm={handleDeleteMany}
          onClose={() => setDeletingMany(false)}
        />
      )}
    </div>
  );
}
