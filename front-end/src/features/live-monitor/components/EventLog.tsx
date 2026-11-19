import type { EventLogEntry } from '../wallContext';

interface EventLogProps {
  events: EventLogEntry[];
}

const ALWAYS_VISIBLE_ROWS = 3; // below md: the newest 3 (the clips list sits under the log)

const TONE: Record<NonNullable<EventLogEntry['tone']>, string> = {
  held: 'text-amber',
  placed: 'text-placed',
  gone: 'text-alarm',
};

function formatTime(ms: number): string {
  return new Date(ms).toLocaleTimeString('en-GB', { hour12: false });
}

export function EventLog({ events }: EventLogProps) {
  const visible = [...events].reverse(); // newest first; the panel scrolls

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      <div className="text-[10px] uppercase tracking-[0.16em] text-dim">
        Event log
      </div>
      <div className="mt-3 space-y-1 text-[12px]">
        {visible.length === 0 && <div className="text-dim">—</div>}
        {visible.map((event, index) => (
          <div
            key={event.id}
            className={`flex items-start justify-between gap-3 tabular-nums ${
              index >= ALWAYS_VISIBLE_ROWS ? 'hidden md:flex' : 'flex'
            } ${
              event.tone
                ? TONE[event.tone]
                : event.kind === 'error' || event.highlight
                  ? 'text-alarm'
                  : event.kind === 'status'
                    ? 'text-dim'
                    : 'text-ink'
            }`}
          >
            <span className="shrink-0">{formatTime(event.timestampMs)}</span>
            <span className="text-right">
              {event.kind === 'error' ? `ERROR ${event.message}` : event.message}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
