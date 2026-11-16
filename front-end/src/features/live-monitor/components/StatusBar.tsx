import type { ConnectionState } from '../../../api/serverClient';

interface StatusBarProps {
  connection: ConnectionState;
  camerasLive: number;
  camerasOn: number;
  totalFps: number;
}

// The wall's chrome: server link, cameras live, frames analysed.
export function StatusBar({ connection, camerasLive, camerasOn, totalFps }: StatusBarProps) {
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
    </div>
  );
}
