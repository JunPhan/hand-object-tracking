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

// Every camera a clip shows: a journey clip shows several.
export function clipCameraKeys(clip: Clip): string[] {
  return clip.cameraIds?.length ? clip.cameraIds : [clipCameraKey(clip)];
}

// Does the clip show this camera (a journey clip: at any point)?
export function clipShowsCamera(clip: Clip, cameraId: string): boolean {
  return clip.cameraId === cameraId || (clip.cameraIds?.includes(cameraId) ?? false);
}

export function matchesFilters(clip: Clip, filters: ClipFilters, now: number): boolean {
  return (
    (filters.camera === 'all' || clipCameraKeys(clip).includes(filters.camera)) &&
    (filters.review === 'all' || clip.review === filters.review) &&
    clip.startedAt >= periodStart(filters.period, now)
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
