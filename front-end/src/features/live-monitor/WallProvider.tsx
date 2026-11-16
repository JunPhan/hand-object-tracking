import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { getServerClient } from '../../api/serverClient';
import type { CameraHealth } from '../../api/types';
import { NO_LIVE, WallContext, type CameraLive, type EventLogEntry } from './wallContext';

const EVENT_LIMIT = 50;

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

export function WallProvider({ children }: { children: ReactNode }) {
  const [live, setLive] = useState<Record<string, CameraLive>>({});

  useEffect(() => {
    const client = getServerClient();
    // Only state changes go in the log, not the fps ticks in between.
    const lastState: Record<string, string> = {};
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
      client.on('clip', (event) => {
        if (event.kind !== 'saved') return;
        const { clip } = event;
        if (!clip.cameraId) return;
        const what = clip.trigger === 'sensor' ? (clip.sensorName ?? 'sensor') : itemCount(clip.items?.length ?? 0);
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
