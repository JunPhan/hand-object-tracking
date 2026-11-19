import type { ItemState, TrackedItem } from '../../../domain/types';
import { itemNo } from '../../../domain/types';

// What the end marker of an item's way says.
const ENDED: Record<Exclude<ItemState, 'held'>, string> = {
  placed: 'put down here',
  returned: 'put back',
  paid: 'paid',
  gone: 'carried out',
  lost: 'last seen in hand',
};

// Items taken, as the server follows them: a red ring with a cross where each
// was taken from, the way it went (in the hand that holds it), a frame around
// the item while it is held, and where its way ended (a green dot where it was
// put down). Coordinates 0-1 on the stage.
export function ItemTrails({ items }: { items?: TrackedItem[] }) {
  if (!items?.length) return null;
  return (
    <>
      <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
        {items.map((it) => {
          if (it.path.length < 2) return null;
          const points = it.path.map(([x, y]) => `${x},${y}`).join(' ');
          const held = it.state === 'held';
          return (
            <g key={it.id}>
              <polyline
                points={points}
                fill="none"
                stroke="black"
                strokeOpacity={0.5}
                strokeWidth={2.5}
                strokeLinejoin="round"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
              <polyline
                points={points}
                fill="none"
                stroke={held ? 'var(--color-amber)' : 'var(--color-ink)'}
                strokeWidth={held ? 1.25 : 1}
                strokeDasharray={held ? undefined : '4 3'}
                strokeLinejoin="round"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
            </g>
          );
        })}
      </svg>
      {items.map((it) => {
        const [sx, sy] = it.path[0] ?? [0, 0];
        const now = it.path[it.path.length - 1];
        const name = `item ${itemNo(it)}`; // the detector's guess at what it is stays in the tooltip: often wrong
        // still in hand: who holds it, where it came from, and how sure the server is that it is an item at all
        const who = it.trackId !== null ? `#${it.trackId}` : '#…';
        const holding = `${name} · ${who}${it.from ? ` · from ${it.from}` : ''}${it.certain ? '' : ' · unsure'}`;
        const ended = it.endedIn ? `${ENDED[it.state as Exclude<ItemState, 'held'>]} (${it.endedIn})` : null;
        return (
          <div key={it.id}>
            {it.path.length > 0 && (
              <span
                title={it.from ? `Item ${itemNo(it)} came into this picture here, from ${it.from}` : `Item ${itemNo(it)} was taken from here`}
                className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                style={{ left: `${sx * 100}%`, top: `${sy * 100}%` }}
              >
                <svg viewBox="0 0 12 12" className="block h-3 w-3 text-alarm" aria-hidden="true">
                  <circle cx="6" cy="6" r="5" fill="none" stroke="black" strokeWidth="2.5" />
                  <circle cx="6" cy="6" r="5" fill="none" stroke="currentColor" strokeWidth="1.25" />
                  <path d="M3.5 3.5 8.5 8.5 M3.5 8.5 8.5 3.5" stroke="currentColor" strokeWidth="1.25" />
                </svg>
                {it.state === 'held' && (
                  <span className="absolute left-4 top-1/2 -translate-y-1/2 whitespace-nowrap bg-alarm px-1 text-[10px] font-bold text-black">
                    {it.from ? `${name} came in here` : `${name} taken`}
                  </span>
                )}
              </span>
            )}
            {it.box && (
              <div
                title={it.label ? `The detector's guess: ${it.label}` : undefined}
                className={`pointer-events-none absolute border ${it.state === 'held' ? 'border-amber' : 'border-ink'}`}
                style={{
                  left: `${it.box[0] * 100}%`,
                  top: `${it.box[1] * 100}%`,
                  width: `${(it.box[2] - it.box[0]) * 100}%`,
                  height: `${(it.box[3] - it.box[1]) * 100}%`,
                }}
              >
                {it.state === 'held' && (
                  <span className="absolute -top-4 left-0 whitespace-nowrap bg-amber px-1 text-[10px] font-bold text-black">
                    {holding}
                  </span>
                )}
              </div>
            )}
            {it.state === 'held' && !it.box && now && (
              <div
                className="pointer-events-none absolute h-[5cqmin] w-[5cqmin] -translate-x-1/2 -translate-y-1/2 border border-amber"
                style={{ left: `${now[0] * 100}%`, top: `${now[1] * 100}%` }}
              >
                <span className="absolute -top-4 left-0 whitespace-nowrap bg-amber px-1 text-[10px] font-bold text-black">
                  {holding}
                </span>
              </div>
            )}
            {it.state !== 'held' && it.end && (
              <div
                className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                style={{
                  left: `${it.end[0] * 100}%`,
                  top: `${it.end[1] * 100}%`,
                }}
              >
                {it.state === 'placed' ? (
                  <span className="block h-2.5 w-2.5 rounded-full border border-black bg-placed" />
                ) : (
                  <span className="block h-2 w-2 border border-black bg-ink" />
                )}
                {/* the server drops a long-ended item's way: then only its number, the rest on hover */}
                <span
                  title={`${name} · ${ended ?? ENDED[it.state]}`}
                  className={`absolute left-4 top-1/2 -translate-y-1/2 whitespace-nowrap px-1 text-[10px] font-bold text-black ${
                    it.state === 'placed' ? 'bg-placed' : 'bg-ink'
                  }`}
                >
                  {it.path.length > 0 ? `${name} · ${ended ?? ENDED[it.state]}` : `${itemNo(it)}`}
                </span>
              </div>
            )}
          </div>
        );
      })}
    </>
  );
}
