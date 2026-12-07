import { clipDay, matchesSearch } from '../../domain/clips';
import type { Camera, Clip, ClipReview } from '../../domain/types';

// The Clips page's filters, kept in the URL (?camera=&review=&period=&day=&dup=&q=)
// so a filtered view survives navigation and can be linked to.

export type ReviewFilter = 'all' | ClipReview;
export type PeriodFilter = 'all' | 'today' | '7d' | '30d';
export type DuplicateFilter = 'all' | 'only' | 'hide';

export interface ClipFilters {
  camera: string; // 'all' or a clipCameraKey()
  review: ReviewFilter;
  period: PeriodFilter;
  day: string; // 'YYYY-MM-DD' (one day, instead of period) or ''
  dup: DuplicateFilter;
  q: string; // search words (domain/clips matchesSearch)
}

// What filtering needs to know about a clip beyond the clip itself.
export interface ClipFacts {
  duplicate: boolean; // domain/clips findDuplicates
  words: string[]; // domain/clips clipWords
}

const REVIEW_FILTERS: readonly ReviewFilter[] = ['all', 'pending', 'confirmed', 'false_alarm'];
const PERIOD_FILTERS: readonly PeriodFilter[] = ['all', 'today', '7d', '30d'];
const DUPLICATE_FILTERS: readonly DuplicateFilter[] = ['all', 'only', 'hide'];
const DAY_MS = 24 * 60 * 60 * 1000;

export const PERIOD_LABEL: Record<PeriodFilter, string> = {
  all: 'All time',
  today: 'Today',
  '7d': 'Last 7 days',
  '30d': 'Last 30 days',
};

export function readFilters(params: URLSearchParams): ClipFilters {
  const review = params.get('review') as ReviewFilter | null;
  const period = params.get('period') as PeriodFilter | null;
  const dup = params.get('dup') as DuplicateFilter | null;
  const day = params.get('day') ?? '';
  return {
    camera: params.get('camera') || 'all',
    review: review && REVIEW_FILTERS.includes(review) ? review : 'all',
    period: period && PERIOD_FILTERS.includes(period) ? period : 'all',
    day: /^\d{4}-\d{2}-\d{2}$/.test(day) ? day : '',
    dup: dup && DUPLICATE_FILTERS.includes(dup) ? dup : 'all',
    q: params.get('q') ?? '',
  };
}

export function hasFilters(filters: ClipFilters): boolean {
  return (
    filters.camera !== 'all' ||
    filters.review !== 'all' ||
    filters.period !== 'all' ||
    filters.day !== '' ||
    filters.dup !== 'all' ||
    filters.q.trim() !== ''
  );
}

// Every filter param, cleared (for "Clear filters").
export const CLEARED_FILTERS = { camera: null, review: null, period: null, day: null, dup: null, q: null };

// Clips of a deleted camera, or from before cameras were registered, are
// grouped by the name they were saved under.
export function clipCameraKey(clip: Clip): string {
  return clip.cameraId ?? `name:${clip.cameraName}`;
}

function periodStart(period: PeriodFilter, now: number): number {
  if (period === 'all') return 0;
  if (period === 'today') {
    const midnight = new Date(now);
    midnight.setHours(0, 0, 0, 0);
    return midnight.getTime();
  }
  return now - (period === '7d' ? 7 : 30) * DAY_MS;
}

// Every camera a clip shows: a journey clip shows several.
export function clipCameraKeys(clip: Clip): string[] {
  return clip.cameraIds?.length ? clip.cameraIds : [clipCameraKey(clip)];
}

// Does the clip show this camera (a journey clip: at any point)?
export function clipShowsCamera(clip: Clip, cameraId: string): boolean {
  return clip.cameraId === cameraId || (clip.cameraIds?.includes(cameraId) ?? false);
}

export function matchesFilters(clip: Clip, filters: ClipFilters, now: number, facts: ClipFacts): boolean {
  return (
    (filters.camera === 'all' || clipCameraKeys(clip).includes(filters.camera)) &&
    (filters.review === 'all' || clip.review === filters.review) &&
    (filters.day ? clipDay(clip.startedAt) === filters.day : clip.startedAt >= periodStart(filters.period, now)) &&
    (filters.dup === 'all' || facts.duplicate === (filters.dup === 'only')) &&
    (filters.q.trim() === '' || matchesSearch(facts.words, filters.q))
  );
}

// One option per camera that has clips, named as the camera is now.
export function cameraOptions(clips: Clip[], cameras: Camera[]): { key: string; label: string }[] {
  const options = new Map<string, string>();
  for (const clip of clips) {
    for (const key of clipCameraKeys(clip)) {
      if (options.has(key)) continue;
      const camera = cameras.find((c) => c.id === key);
      const saved = clip.parts?.find((p) => p.cameraId === key)?.cameraName ?? clip.cameraName;
      options.set(key, camera ? camera.name : `${saved}${key.startsWith('name:') ? '' : ' (removed)'}`);
    }
  }
  return [...options].map(([key, label]) => ({ key, label })).sort((a, b) => a.label.localeCompare(b.label));
}
