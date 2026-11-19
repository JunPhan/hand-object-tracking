import { Link } from 'react-router';
import type { ConnectionState } from '../../../api/serverClient';

// One temperature / humidity sensor as the wall shows it.
export interface ClimateReading {
  id: string;
  label: string; // "Temp · Lab"
  value: string; // "28.7 °C", "61 %", or "—" before the first reading
  state: 'ok' | 'alarm' | 'offline' | 'waiting';
  alarm?: 'high' | 'low' | null; // which limit, when state is alarm
}

interface StatusBarProps {
  connection: ConnectionState;
  camerasLive: number;
  camerasOn: number;
  totalFps: number;
  climate?: ClimateReading[]; // the room's temperature / humidity sensors (Sensors page)
}

const CLIMATE_TEXT: Record<ClimateReading['state'], string> = {
  ok: 'text-ink',
  alarm: 'text-alarm',
  offline: 'text-dim',
  waiting: 'text-dim',
};

// The wall's chrome: server link, cameras live, frames analysed, and the
// room's temperature / humidity (red over the threshold, dim when offline).
export function StatusBar({ connection, camerasLive, camerasOn, totalFps, climate = [] }: StatusBarProps) {
  const dot = connection !== 'open' ? 'bg-alarm' : 'bg-amber';
  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-line bg-plate px-4 py-2 text-[10px] uppercase tracking-[0.16em] text-dim">
      <span className={`inline-block h-1.5 w-1.5 rounded-full ${dot}`} />
      <span className={connection === 'open' ? '' : 'text-alarm'}>
        {connection === 'open' ? 'Server connected' : connection === 'connecting' ? 'Connecting to server' : 'Server unreachable'}
      </span>
      <span className="text-line">/</span>
      <span className="tabular-nums">
        Cameras live {camerasLive}/{camerasOn}
      </span>
      <span className="text-line">/</span>
      <span className="tabular-nums">{totalFps.toFixed(0)} frames/s analysed</span>
      {climate.length > 0 && (
        <Link
          to="/sensors"
          title="Open the Sensors page"
          className="ml-auto flex flex-wrap items-center gap-x-3 gap-y-1 hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink"
        >
          {climate.map((c) => (
            <span key={c.id} className="flex items-baseline gap-1.5">
              <span>{c.label}</span>
              <span className={`text-[12px] normal-case tracking-normal tabular-nums ${CLIMATE_TEXT[c.state]}`}>
                {c.value}
              </span>
              {c.state === 'alarm' && <span className="text-alarm">{c.alarm === 'low' ? 'too low' : 'too high'}</span>}
              {c.state === 'offline' && <span>offline</span>}
            </span>
          ))}
        </Link>
      )}
    </div>
  );
}
