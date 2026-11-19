import { useCallback, useState } from 'react';
import type { Camera } from '../../domain/types';

// How the camera wall is laid out. Each viewer picks their own; kept in this
// browser only, like the overlay layers (nothing on the server depends on it).
export type WallLayout = 'auto' | '1' | '2' | '4' | '9'; // auto: as many tiles as cameras shown

export interface WallPrefs {
  layout: WallLayout;
  hideOff: boolean; // cameras turned off get no tile
  order: string[]; // camera ids, first tile first (dragged into place)
}

export const DEFAULT_WALL: WallPrefs = { layout: 'auto', hideOff: false, order: [] };

const KEY = 'anomaly.wall';
// What a dragged tile (or a "No tile" camera in the toolbar) carries: its camera id.
export const CAMERA_DRAG_TYPE = 'application/x-camera-id';
const LAYOUTS: WallLayout[] = ['auto', '1', '2', '4', '9'];

function load(): WallPrefs {
  try {
    const raw = window.localStorage.getItem(KEY);
    if (!raw) return DEFAULT_WALL;
    const saved = JSON.parse(raw) as Partial<WallPrefs>;
    return {
      layout: LAYOUTS.includes(saved.layout as WallLayout) ? (saved.layout as WallLayout) : DEFAULT_WALL.layout,
      hideOff: typeof saved.hideOff === 'boolean' ? saved.hideOff : DEFAULT_WALL.hideOff,
      order: Array.isArray(saved.order) ? saved.order.filter((id): id is string => typeof id === 'string') : [],
    };
  } catch {
    return DEFAULT_WALL;
  }
}

export function useWallPrefs() {
  const [prefs, setPrefs] = useState<WallPrefs>(load);
  const update = useCallback((patch: Partial<WallPrefs>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      try {
        window.localStorage.setItem(KEY, JSON.stringify(next));
      } catch {
        // storage blocked (private window): the choice lasts until the page closes
      }
      return next;
    });
  }, []);
  return [prefs, update] as const;
}

// The cameras in the viewer's order: the ones they placed first, then any
// camera added since (in the server's order). Deleted cameras simply drop out.
export function orderCameras(cameras: Camera[], order: string[]): Camera[] {
  const rank = new Map(order.map((id, i) => [id, i]));
  return [...cameras].sort((a, b) => (rank.get(a.id) ?? Infinity) - (rank.get(b.id) ?? Infinity));
}

// The full order `ids` with `moved` put at position `to` among `wall` (the
// cameras that may get a tile, in order). Cameras outside `wall` (hidden while
// turned off) keep their places, so showing them again finds them where they were.
export function moveCamera(ids: string[], wall: string[], moved: string, to: number): string[] {
  const from = wall.indexOf(moved);
  if (from < 0) return ids;
  const next = [...wall];
  next.splice(from, 1);
  next.splice(Math.max(0, Math.min(to, next.length)), 0, moved);
  const onWall = new Set(wall);
  let k = 0;
  return ids.map((id) => (onWall.has(id) ? next[k++] : id));
}

// How many tiles a layout holds; null = no limit (auto).
export function slotsOf(layout: WallLayout): number | null {
  return layout === 'auto' ? null : Number(layout);
}

export function gridClass(tiles: number): string {
  if (tiles <= 1) return 'md:grid-cols-1 md:grid-rows-1';
  if (tiles === 2) return 'md:grid-cols-2 md:grid-rows-1';
  if (tiles <= 4) return 'md:grid-cols-2 md:grid-rows-2';
  if (tiles <= 9) return 'md:grid-cols-3 md:grid-rows-3';
  return 'md:grid-cols-3 md:auto-rows-[minmax(240px,1fr)]';
}
