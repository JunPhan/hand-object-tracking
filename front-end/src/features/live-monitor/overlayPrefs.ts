import { useCallback, useState } from 'react';

// What the camera tiles draw over the picture. Each viewer picks their own;
// the choice is kept in this browser only (a convenience, nothing depends on it).
export type PeopleLayer = 'skeleton' | 'box' | 'off'; // skeleton = box + bones + joints
export type PathLayer = 'all' | 'moving' | 'off'; // moving = only items in someone's hand now

export interface OverlayPrefs {
  people: PeopleLayer;
  zones: boolean;
  paths: PathLayer;
}

// Calm by default: people as boxes, every item path.
export const DEFAULT_OVERLAY: OverlayPrefs = { people: 'box', zones: true, paths: 'all' };

const KEY = 'anomaly.overlay';

function load(): OverlayPrefs {
  try {
    const raw = window.localStorage.getItem(KEY);
    return raw ? { ...DEFAULT_OVERLAY, ...(JSON.parse(raw) as Partial<OverlayPrefs>) } : DEFAULT_OVERLAY;
  } catch {
    return DEFAULT_OVERLAY;
  }
}

export function useOverlayPrefs() {
  const [prefs, setPrefs] = useState<OverlayPrefs>(load);
  const update = useCallback((patch: Partial<OverlayPrefs>) => {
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
