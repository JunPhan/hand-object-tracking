// Pure sensor rules and words, shared by the Sensors page and the API layer.
// Mirrors TYPES in back-end/sensors.py.
import type { SensorType } from './types';

interface SensorTypeInfo {
  label: string;
  kind: 'bool' | 'number';
  unit: string | null;
  onWord: string; // value true / triggered, short, for the card
  offWord: string;
  triggeredText: string; // the event line
  threshold?: { label: string; unit: string; hint: string; fallback: number };
  // temperature / humidity: an alarm below this too; empty = none (fallback: a new sensor's value)
  low?: { label: string; hint: string; fallback: number | null };
}

export const SENSOR_TYPES: Record<SensorType, SensorTypeInfo> = {
  door: {
    label: 'Door contact',
    kind: 'bool',
    unit: null,
    onWord: 'Open',
    offWord: 'Closed',
    triggeredText: 'Door opened',
  },
  motion: {
    label: 'Motion (PIR)',
    kind: 'bool',
    unit: null,
    onWord: 'Motion',
    offWord: 'Still',
    triggeredText: 'Motion detected',
  },
  eas_gate: {
    label: 'EAS anti-theft gate',
    kind: 'bool',
    unit: null,
    onWord: 'Alarm',
    offWord: 'Quiet',
    triggeredText: 'EAS alarm: tagged item at the gate',
  },
  shelf_weight: {
    label: 'Shelf weight',
    kind: 'number',
    unit: 'g',
    onWord: 'Item taken',
    offWord: 'Full',
    triggeredText: 'Weight dropped: item taken',
    threshold: {
      label: 'Weight drop that counts',
      unit: 'g',
      hint: 'Triggers when the shelf gets this much lighter than it usually holds.',
      fallback: 150,
    },
  },
  temperature: {
    label: 'Temperature',
    kind: 'number',
    unit: '°C',
    onWord: 'Too high',
    offWord: 'Normal',
    triggeredText: 'Temperature too high',
    threshold: {
      label: 'Highest allowed temperature',
      unit: '°C',
      hint: 'Triggers above this (after 2 readings in a row), e.g. 32 °C for a room with a GPU running; clears 1 °C below.',
      fallback: 35,
    },
    low: {
      label: 'Lowest allowed temperature',
      hint: 'Triggers below this, e.g. 2 °C for a fridge. Empty: no low limit.',
      fallback: null,
    },
  },
  humidity: {
    label: 'Humidity',
    kind: 'number',
    unit: '%',
    onWord: 'Too humid',
    offWord: 'Normal',
    triggeredText: 'Humidity too high',
    threshold: {
      label: 'Highest allowed humidity',
      unit: '%',
      hint: 'Triggers above this (70 %: moisture on electronics), after 2 readings in a row; clears 3 % below.',
      fallback: 70,
    },
    low: {
      label: 'Lowest allowed humidity',
      hint: 'Triggers below this (30 %: static on electronics). Empty: no low limit.',
      fallback: 30,
    },
  },
};

export const SENSOR_TYPE_ORDER: SensorType[] = ['eas_gate', 'door', 'motion', 'shelf_weight', 'temperature', 'humidity'];

// "alarm above 32 °C", "alarm below 30 % or above 70 %": what a card says it watches for.
export function alarmText(type: SensorType, threshold: number | null, low: number | null): string | null {
  const info = SENSOR_TYPES[type];
  if (threshold === null || !info.threshold) return null;
  if (type === 'shelf_weight') return `alarm at −${threshold} g`;
  const unit = info.threshold.unit;
  return low !== null ? `alarm below ${low} ${unit} or above ${threshold} ${unit}` : `alarm above ${threshold} ${unit}`;
}

export function sensorTopic(id: string): string {
  return `anomaly/sensors/${id}`;
}

// The reading as the card shows it: "Open", "2,381 g", "26.4 °C", "61 %".
export function formatSensorValue(type: SensorType, value: number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '—';
  const info = SENSOR_TYPES[type];
  if (info.kind === 'bool') return value ? info.onWord : info.offWord;
  const n = Number(value);
  const digits = type === 'temperature' ? 1 : 0;
  return `${n.toLocaleString('en-GB', { minimumFractionDigits: digits, maximumFractionDigits: digits })} ${info.unit}`;
}
