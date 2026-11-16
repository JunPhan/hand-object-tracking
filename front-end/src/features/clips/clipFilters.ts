import type { Camera, Clip, ClipReview } from '../../domain/types';

// The Clips page's filters, kept in the URL (?camera=&review=&period=) so a
// filtered view survives navigation and can be linked to.

export type ReviewFilter = 'all' | ClipReview;
export type PeriodFilter = 'all' | 'today' | '7d' | '30d';

export interface ClipFilters {
  camera: string; // 'all' or a clipCameraKey()
  review: ReviewFilter;
  period: PeriodFilter;
}

const REVIEW_FILTERS: readonly ReviewFilter[] = ['all', 'pending', 'confirmed', 'false_alarm'];
const PERIOD_FILTERS: readonly PeriodFilter[] = ['all', 'today', '7d', '30d'];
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
  return {
    camera: params.get('camera') || 'all',
    review: review && REVIEW_FILTERS.includes(review) ? review : 'all',
    period: period && PERIOD_FILTERS.includes(period) ? period : 'all',
  };
}

export function hasFilters(filters: ClipFilters): boolean {
  return filters.camera !== 'all' || filters.review !== 'all' || filters.period !== 'all';
}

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

export function matchesFilters(clip: Clip, filters: ClipFilters, now: number): boolean {
  return (
    (filters.camera === 'all' || clipCameraKey(clip) === filters.camera) &&
    (filters.review === 'all' || clip.review === filters.review) &&
    clip.startedAt >= periodStart(filters.period, now)
  );
}

// One option per camera that has clips, named as the camera is now.
export function cameraOptions(clips: Clip[], cameras: Camera[]): { key: string; label: string }[] {
  const options = new Map<string, string>();
  for (const clip of clips) {
    const key = clipCameraKey(clip);
    if (options.has(key)) continue;
    const camera = clip.cameraId ? cameras.find((c) => c.id === clip.cameraId) : undefined;
    options.set(key, camera ? camera.name : `${clip.cameraName}${clip.cameraId ? ' (removed)' : ''}`);
  }
  return [...options].map(([key, label]) => ({ key, label })).sort((a, b) => a.label.localeCompare(b.label));
}
