import { createContext, useContext } from 'react';
import type { SensorEvent, SensorLive } from '../../api/types';
import type { NewSensor, Sensor, SensorPatch } from '../../domain/types';

// The sensors the server runs, their live readings and the event log, shared
// by the Sensors page, the sidebar and the cameras' logs.
export interface SensorBoard {
  sensors: Sensor[];
  live: Record<string, SensorLive>;
  events: SensorEvent[]; // newest first
  loading: boolean;
  error: string | null;
  triggeredCount: number;
  create: (sensor: NewSensor) => Promise<Sensor>;
  update: (id: string, patch: SensorPatch) => Promise<Sensor>;
  remove: (id: string) => Promise<void>;
  trigger: (id: string) => Promise<void>;
  deviceAccess: (id: string) => Promise<{ token: string; url: string | null }>;
}

export const SensorContext = createContext<SensorBoard | null>(null);

export function useSensors(): SensorBoard {
  const board = useContext(SensorContext);
  if (!board) throw new Error('useSensors needs a SensorProvider above it');
  return board;
}

export const NO_SENSOR_LIVE: SensorLive = { status: 'waiting', triggered: false, latest: null, history: [] };
