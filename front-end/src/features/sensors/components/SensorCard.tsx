import type { ReactNode } from 'react';
import type { SensorLive } from '../../../api/types';
import { Badge } from '../../../components/ui/Badge';
import { Sparkline } from '../../../components/ui/Sparkline';
import { formatSensorValue, SENSOR_TYPES, sensorTopic } from '../../../domain/sensors';
import type { Sensor } from '../../../domain/types';

interface SensorCardProps {
  sensor: Sensor;
  live: SensorLive;
  cameraName: string | null; // the linked camera, if any
  actions?: ReactNode;
}

function clock(ms: number): string {
  return new Date(ms).toLocaleTimeString('en-GB', { hour12: false });
}

function StatusBadge({ sensor, live }: { sensor: Sensor; live: SensorLive }) {
  if (!sensor.enabled) return <Badge tone="dim">Off</Badge>;
  if (live.status === 'offline') return <Badge tone="alarm">Offline</Badge>;
  if (live.status === 'waiting') return <Badge tone="dim">Waiting</Badge>;
  if (live.triggered) return <Badge tone="alarm">Triggered</Badge>;
  return <Badge tone="ink">Online</Badge>;
}

// One sensor as a console tile: type, name, live value, trend, battery, the
// camera it makes record, and what the admin can do with it.
export function SensorCard({ sensor, live, cameraName, actions }: SensorCardProps) {
  const info = SENSOR_TYPES[sensor.type];
  const value = live.latest?.value;
  const alarm = sensor.enabled && live.triggered;
  const values = live.history.map(([, v]) => v);

  let waitingText: string | null = null;
  if (!sensor.enabled) waitingText = 'Turned off.';
  else if (live.status === 'waiting')
    waitingText = sensor.feed === 'sim' ? 'Starting the simulator…' : 'Waiting for the device’s first reading.';

  return (
    <div
      className={`flex flex-col gap-3 border bg-plate p-4 ${alarm ? 'border-alarm ring-1 ring-inset ring-alarm' : 'border-line'} ${
        sensor.enabled ? '' : 'opacity-60'
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[10px] uppercase tracking-[0.16em] text-dim">{info.label}</div>
          <div className="truncate text-[13px] text-ink">{sensor.name}</div>
          {sensor.location && <div className="truncate text-[11px] text-dim">{sensor.location}</div>}
        </div>
        <StatusBadge sensor={sensor} live={live} />
      </div>

      <div className="flex items-baseline justify-between gap-2">
        <span
          className={`text-[24px] font-medium leading-none tabular-nums ${alarm ? 'text-alarm' : live.status === 'online' ? 'text-ink' : 'text-dim'}`}
        >
          {waitingText ? '—' : formatSensorValue(sensor.type, value)}
        </span>
        {sensor.threshold !== null && info.threshold && (
          <span className="text-[11px] text-dim">
            {sensor.type === 'shelf_weight' ? `alarm at −${sensor.threshold} g` : `alarm above ${sensor.threshold} °C`}
          </span>
        )}
      </div>

      {waitingText ? (
        <div className="flex h-10 items-center text-[11px] text-dim">{waitingText}</div>
      ) : (
        <Sparkline
          values={values}
          step={info.kind === 'bool'}
          threshold={sensor.type === 'temperature' ? sensor.threshold : null}
          alarm={alarm}
        />
      )}

      <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-dim">
        <span>{sensor.feed === 'sim' ? 'Simulated' : 'Device'}</span>
        {live.latest?.battery !== null && live.latest?.battery !== undefined && (
          <span className={live.latest.battery < 20 ? 'text-alarm' : ''}>Battery {live.latest.battery}%</span>
        )}
        {live.latest && <span className="tabular-nums">Last {clock(live.latest.ts)}</span>}
        {cameraName && <span>Records on {cameraName}</span>}
        {sensor.feed === 'external' && <span className="break-all">{sensorTopic(sensor.id)}</span>}
      </div>

      {actions && <div className="flex flex-wrap gap-2 border-t border-line pt-3">{actions}</div>}
    </div>
  );
}
