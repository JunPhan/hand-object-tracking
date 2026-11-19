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
  if (status.state === 'live') return { ...base, kind: 'status', message: 'Camera live' };
  if (status.state === 'error') return { ...base, kind: 'error', message: status.error ?? 'Camera error' };
  if (status.state === 'connecting') return { ...base, kind: 'status', message: status.error ?? 'Connecting…' };
  if (status.state === 'disabled') return { ...base, kind: 'status', message: 'Turned off' };
  return null;
}

function append(live: CameraLive | undefined, entry: EventLogEntry): CameraLive {
  const prev = live ?? NO_LIVE;
  return { events: [...prev.events, entry].slice(-EVENT_LIMIT) };
}

function itemCount(n: number): string {
  return `${n} item${n === 1 ? '' : 's'}`;
}

function who(person: number | null): string {
  return person !== null ? `#${person}` : 'someone';
}

// "left", "centre", "upper right": where in the picture, in words.
function where(x: number | null, y: number | null): string {
  if (x === null || y === null) return '';
  const col = x < 0.33 ? 'left' : x > 0.67 ? 'right' : 'centre';
  const row = y < 0.33 ? 'upper ' : y > 0.67 ? 'lower ' : '';
  return row && col === 'centre' ? ` · ${row.trim()} centre` : ` · ${row}${col}`;
}

function mmss(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

const END_WORDS: Record<string, string> = {
  placed: 'put down',
  gone: 'carried out',
  returned: 'put back',
  paid: 'paid',
  lost: 'lost',
};

// One item in a saved clip: "item 12 #4 put down at 0:07".
function clipItemText(it: ClipItem): string {
  const end =
    it.endOffsetMs === null
      ? 'still held at the end'
      : `${END_WORDS[it.state] ?? it.state} at ${mmss(it.endOffsetMs)}`;
  return `item ${itemNo(it)} ${who(it.trackId)} ${end}`;
}

function itemEntry(cameraId: string, ev: ItemEvent, picked: Map<string, number>): EventLogEntry {
  const key = `${cameraId}:${ev.item}`;
  const base = { id: `item-${crypto.randomUUID()}`, timestampMs: Math.round(ev.t * 1000), kind: 'item' as const };
  const item = ev.item !== null ? `Item ${ev.no ?? ev.item}` : 'An item';
  if (ev.type === 'pick') {
    picked.set(key, ev.t);
    return { ...base, tone: 'held', message: `${item} picked up by ${who(ev.person)}${where(ev.x, ev.y)}` };
  }
  if (ev.type === 'carried_in') {
    picked.set(key, ev.t);
    const from = ev.fromCamera ? ` from ${ev.fromCamera}` : '';
    return { ...base, tone: 'held', message: `${item} carried in${from} by ${who(ev.person)}` };
  }
  const since = picked.get(key);
  picked.delete(key);
  const held = since !== undefined ? ` · held ${mmss((ev.t - since) * 1000)}` : '';
  if (ev.type === 'placed') {
    return { ...base, tone: 'placed', message: `${item} put down by ${who(ev.person)}${where(ev.x, ev.y)}${held}` };
  }
  return { ...base, tone: 'gone', highlight: true, message: `${item} carried out by ${who(ev.person)}${held}` };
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
            ? (clip.sensorName ?? 'sensor')
            : items.length > 0 && items.length <= 3
              ? items.map(clipItemText).join('; ')
              : itemCount(items.length);
        const entry: EventLogEntry = {
          id: `clip-${clip.id}`,
          timestampMs: Date.now(),
          kind: 'clip',
          message: `Clip saved · ${Math.round(clip.durationMs / 1000)}s · ${what}`,
        };
        setLive((prev) => ({ ...prev, [clip.cameraId as string]: append(prev[clip.cameraId as string], entry) }));
      }),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  const value = useMemo(() => ({ live }), [live]);
  return <WallContext.Provider value={value}>{children}</WallContext.Provider>;
}
