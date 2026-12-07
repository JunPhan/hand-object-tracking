import { useEffect, useMemo, useState } from 'react';
import type { ClipItem } from '../../domain/types';
import { itemNo } from '../../domain/types';
import type { ReactNode } from 'react';
import { getServerClient } from '../../api/serverClient';
import type { CameraHealth, ItemEvent } from '../../api/types';
import { NO_LIVE, WallContext, type CameraLive, type EventLogEntry } from './wallContext';

const EVENT_LIMIT = 100;

function statusEntry(status: CameraHealth): EventLogEntry | null {
  const base = { id: `status-${crypto.randomUUID()}`, timestampMs: Date.now() };
  if (status.state === 'live') return { ...base, kind: 'status', message: 'Camera chạy' };
  if (status.state === 'error') return { ...base, kind: 'error', message: status.error ?? 'Camera lỗi' };
  if (status.state === 'connecting') return { ...base, kind: 'status', message: status.error ?? 'Đang kết nối…' };
  if (status.state === 'disabled') return { ...base, kind: 'status', message: 'Đã tắt' };
  return null;
}

function append(live: CameraLive | undefined, entry: EventLogEntry): CameraLive {
  const prev = live ?? NO_LIVE;
  return { events: [...prev.events, entry].slice(-EVENT_LIMIT) };
}

// The log is in short Vietnamese, the same words as the picture (ItemTrails) and the
// clip table (domain/clips clipSummary): Món N, lấy, vào, đặt lại, mang ra, còn cầm.
const STATE_VI: Record<ClipItem['state'], string> = {
  held: 'còn cầm',
  placed: 'đặt lại',
  returned: 'trả lại',
  paid: 'đã trả',
  gone: 'mang ra',
  lost: 'mất',
};

function itemCount(n: number): string {
  return `${n} món`;
}

function who(person: number | null): string {
  return person !== null ? `#${person}` : 'ai đó';
}

// "trái", "giữa", "trên phải": where in the picture, in words.
function where(x: number | null, y: number | null): string {
  if (x === null || y === null) return '';
  const col = x < 0.33 ? 'trái' : x > 0.67 ? 'phải' : 'giữa';
  const row = y < 0.33 ? 'trên ' : y > 0.67 ? 'dưới ' : '';
  return ` · ${row}${col}`;
}

function mmss(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// One item in a saved clip: "Món 12 #4 đặt lại 0:07" (còn cầm: still in hand when the
// clip ended), the words of the picture (ItemTrails).
function clipItemText(it: ClipItem): string {
  const end = it.endOffsetMs === null ? STATE_VI.held : `${STATE_VI[it.state]} ${mmss(it.endOffsetMs)}`;
  return `Món ${itemNo(it)} ${who(it.trackId)} ${end}`;
}

function itemEntry(cameraId: string, ev: ItemEvent, picked: Map<string, number>): EventLogEntry {
  const key = `${cameraId}:${ev.item}`;
  const base = { id: `item-${crypto.randomUUID()}`, timestampMs: Math.round(ev.t * 1000), kind: 'item' as const };
  const item = ev.item !== null ? `Món ${ev.no ?? ev.item}` : 'Một món';
  if (ev.type === 'pick') {
    picked.set(key, ev.t);
    return { ...base, tone: 'held', message: `${item} lấy · ${who(ev.person)}${where(ev.x, ev.y)}` };
  }
  if (ev.type === 'carried_in') {
    picked.set(key, ev.t);
    const from = ev.fromCamera ? ` từ ${ev.fromCamera}` : '';
    return { ...base, tone: 'held', message: `${item} vào${from} · ${who(ev.person)}` };
  }
  const since = picked.get(key);
  picked.delete(key);
  const held = since !== undefined ? ` · cầm ${mmss((ev.t - since) * 1000)}` : '';
  // the end of a way: the same word as on the picture (ItemTrails)
  if (ev.type === 'placed') {
    return { ...base, tone: 'placed', message: `${item} đặt lại · ${who(ev.person)}${where(ev.x, ev.y)}${held}` };
  }
  return { ...base, tone: 'gone', highlight: true, message: `${item} mang ra · ${who(ev.person)}${held}` };
}

export function WallProvider({ children }: { children: ReactNode }) {
  const [live, setLive] = useState<Record<string, CameraLive>>({});

  useEffect(() => {
    const client = getServerClient();
    // Only state changes go in the log, not the fps ticks in between.
    const lastState: Record<string, string> = {};
    const picked = new Map<string, number>(); // "camera:item" -> when it was picked up (server s)
    const offs = [
      client.on('status', ({ cameraId, status }) => {
        const key = `${status.state}|${status.error ?? ''}`;
        if (lastState[cameraId] === key) return;
        lastState[cameraId] = key;
        const entry = statusEntry(status);
        if (entry) setLive((prev) => ({ ...prev, [cameraId]: append(prev[cameraId], entry) }));
      }),
      // A linked sensor's trigger shows in its camera's log.
      client.on('sensorEvent', (event) => {
        if (!event.cameraId || (event.kind !== 'triggered' && event.kind !== 'cleared')) return;
        const entry: EventLogEntry = {
          id: `sensor-${event.id}`,
          timestampMs: event.ts,
          kind: 'sensor',
          highlight: event.kind === 'triggered',
          message: `${event.sensorName}: ${event.message}`,
        };
        setLive((prev) => ({ ...prev, [event.cameraId as string]: append(prev[event.cameraId as string], entry) }));
      }),
      client.on('itemEvent', ({ cameraId, event }) => {
        const entry = itemEntry(cameraId, event, picked);
        setLive((prev) => ({ ...prev, [cameraId]: append(prev[cameraId], entry) }));
      }),
      client.on('clip', (event) => {
        if (event.kind !== 'saved') return;
        const { clip } = event;
        if (!clip.cameraId) return;
        const items = clip.items ?? [];
        const what =
          clip.trigger === 'sensor'
            ? (clip.sensorName ?? 'cảm biến')
            : items.length > 0 && items.length <= 3
              ? items.map(clipItemText).join('; ')
              : itemCount(items.length);
        const entry: EventLogEntry = {
          id: `clip-${clip.id}`,
          timestampMs: Date.now(),
          kind: 'clip',
          message: `Lưu clip · ${Math.round(clip.durationMs / 1000)}s · ${what}`,
        };
        setLive((prev) => ({ ...prev, [clip.cameraId as string]: append(prev[clip.cameraId as string], entry) }));
      }),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  const value = useMemo(() => ({ live }), [live]);
  return <WallContext.Provider value={value}>{children}</WallContext.Provider>;
}
