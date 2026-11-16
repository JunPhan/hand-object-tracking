import { createContext, useContext } from 'react';

export interface EventLogEntry {
  id: string;
  timestampMs: number;
  kind: 'error' | 'status' | 'clip' | 'sensor';
  message: string;
  highlight?: boolean; // a linked sensor that triggered
}

// What one camera has been saying: its log.
export interface CameraLive {
  events: EventLogEntry[]; // oldest first
}

// Every camera's log, gathered for the whole app while signed in (camera
// state changes, clips saved, linked sensors). Pictures are not here: only
// the tiles on screen fetch those (useCameraFeed).
export interface Wall {
  live: Record<string, CameraLive>;
}

export const WallContext = createContext<Wall | null>(null);

export function useWall(): Wall {
  const wall = useContext(WallContext);
  if (!wall) throw new Error('useWall needs a WallProvider above it');
  return wall;
}

export const NO_LIVE: CameraLive = { events: [] };
