import type { EventLogEntry } from '../wallContext';

interface EventLogProps {
  events: EventLogEntry[];
}

const VISIBLE_ROWS = 7;
const ALWAYS_VISIBLE_ROWS = 3;

function formatTime(ms: number): string {
  return new Date(ms).toLocaleTimeString('en-GB', { hour12: false });
}

export function EventLog({ events }: EventLogProps) {
  const visible = events.slice(-VISIBLE_ROWS).reverse();

  return (
    <div className="flex-1 overflow-hidden p-4">
      <div className="text-[10px] uppercase tracking-[0.16em] text-dim">
        Event log
      </div>
      <div className="mt-3 space-y-1 text-[12px]">
        {visible.length === 0 && <div className="text-dim">—</div>}
        {visible.map((event, index) => (
          <div
            key={event.id}
            className={`flex justify-between gap-2 tabular-nums ${
              index >= ALWAYS_VISIBLE_ROWS ? 'hidden md:flex' : 'flex'
            } ${
              event.kind === 'error' || event.highlight
                ? 'text-alarm'
                : event.kind === 'status'
                  ? 'text-dim'
                  : 'text-ink'
            }`}
          >
            <span>{formatTime(event.timestampMs)}</span>
            <span className="truncate text-right">
              {event.kind === 'error' ? `ERROR ${event.message}` : event.message}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
