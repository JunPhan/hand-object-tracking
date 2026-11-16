// Pure sensor rules and words, shared by the Sensors page and the API layer.
// Mirrors TYPES in back-end/sf_sensors.py.
import type { SensorType } from './types';

interface SensorTypeInfo {
  label: string;
  kind: 'bool' | 'number';
  unit: string | null;
  onWord: string; // value true / triggered, short, for the card
  offWord: string;
  triggeredText: string; // the event line
  threshold?: { label: string; unit: string; hint: string; fallback: number };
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
      hint: 'Triggers above this, e.g. 8 °C for a fridge, 35 °C for a server corner.',
      fallback: 35,
    },
  },
};

export const SENSOR_TYPE_ORDER: SensorType[] = ['eas_gate', 'door', 'motion', 'shelf_weight', 'temperature'];

export function sensorTopic(id: string): string {
  return `anomaly/sensors/${id}`;
}

// The reading as the card shows it: "Open", "2,381 g", "26.4 °C".
export function formatSensorValue(type: SensorType, value: number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '—';
  const info = SENSOR_TYPES[type];
  if (info.kind === 'bool') return value ? info.onWord : info.offWord;
  const n = Number(value);
  const digits = type === 'temperature' ? 1 : 0;
  return `${n.toLocaleString('en-GB', { minimumFractionDigits: digits, maximumFractionDigits: digits })} ${info.unit}`;
}
