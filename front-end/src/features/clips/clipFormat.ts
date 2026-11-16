import type { Clip, ClipReview } from '../../domain/types';

// Shared by the Clips page and the monitor's clip list and player. Clips
// outlive the session, so times carry the date too.

function pad(n: number): string {
  return String(n).padStart(2, '0');
}

export function formatClipTime(ms: number): string {
  const d = new Date(ms);
  return `${pad(d.getDate())}/${pad(d.getMonth() + 1)} ${d.toLocaleTimeString('en-GB', { hour12: false })}`;
}

// 29/09/2026 22:15:14 – 22:15:24
export function formatClipRange(clip: Clip): string {
  const start = new Date(clip.startedAt);
  const end = new Date(clip.endedAt);
  const time = (d: Date) => d.toLocaleTimeString('en-GB', { hour12: false });
  return `${pad(start.getDate())}/${pad(start.getMonth() + 1)}/${start.getFullYear()} ${time(start)} – ${time(end)}`;
}

export function formatSeconds(ms: number): string {
  return `${Math.round(ms / 1000)}s`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// Did the server follow the items right? (stored as confirmed / false_alarm)
export const REVIEW_LABEL: Record<ClipReview, string> = {
  pending: 'Not reviewed',
  confirmed: 'Correct',
  false_alarm: 'Wrong',
};

export function clipFileName(clip: Clip): string {
  const d = new Date(clip.startedAt);
  const stamp = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}_${pad(d.getHours())}-${pad(d.getMinutes())}-${pad(d.getSeconds())}`;
  const slug = clip.label.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'clip';
  const extension = clip.mimeType.includes('mp4') ? 'mp4' : 'webm';
  return `${slug}-${stamp}.${extension}`;
}
