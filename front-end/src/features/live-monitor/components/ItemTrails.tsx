import type { ItemState, TrackedItem } from '../../../domain/types';
import { itemNo } from '../../../domain/types';
import { itemLooks } from '../../../domain/clips';

// What the end marker of an item's way says: the state's own name, the same word as the
// clip video (follow.draw) and the clip's Items row (ClipDetail), so one word means one thing.
const ENDED: Record<Exclude<ItemState, 'held'>, string> = {
  placed: 'placed',
  returned: 'returned',
  paid: 'paid',
  gone: 'gone',
  lost: 'lost',
};

// The colour the server measured on the item's newest look, beside its words: a
// wrong word with a right swatch is the naming; a wrong swatch is the box (off the
// item) or the camera's colours (Cameras → Picture colours).
function Swatch({ it }: { it: TrackedItem }) {
  if (!it.swatch) return null;
  const now = it.colourNow && it.colourNow !== it.colour ? ` (now ${it.colourNow})` : '';
  return (
    <>
      <span
        className="ml-1 inline-block h-2 w-2 border border-black align-middle"
        style={{ backgroundColor: it.swatch }}
        title={`Measured on its newest look: ${it.swatch}${it.colourNow ? `, "${it.colourNow}"` : ''}`}
      />
      {now}
    </>
  );
}

// Items taken, as the server follows them: a red ring with a cross where each
// was taken from, the way it went (in the hand that holds it), a frame around
// the item while it is held, and where its way ended (a green dot where it was
// put down). Coordinates 0-1 on the stage.
//
// The server analyses ~8 frames/s a camera while the picture runs at up to 25: the item's
// box and dot glide between two analysed frames (GLIDE) instead of jumping; none with
// reduced motion.
const GLIDE = 'transition-[left,top,width,height] duration-150 ease-linear motion-reduce:transition-none';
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
        const name = `item ${itemNo(it)}`;
        // still in hand: who holds it, what the models guess it is (name, colour), where it came
        // from, and how sure the server is that it is an item at all
        const who = it.trackId !== null ? `#${it.trackId}` : '#…';
        const looks = itemLooks({ name: it.name, colour: it.colour }); // name: CLIP once put down; never the detector's guess
        const holding = `${name} · ${who}${looks ? ` · ${looks}` : ''}${it.from ? ` · from ${it.from}` : ''}${it.certain ? '' : ' · unsure'}`;
        // put down where nothing new lies (its box slid onto a wall, a chair, a person): where it
        // lies is not known; a hollow dot while its way shows, then nothing
        const unsure = it.state === 'placed' && !!it.placeUnsure;
        const ended = unsure
          ? 'placed?'
          : it.state === 'placed' && it.settling
            ? 'settling' // let go: the server still follows it; where it lies is final a moment later
            : it.endedIn
            ? `${ENDED[it.state as Exclude<ItemState, 'held'>]} (${it.endedIn})`
            : null;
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
                className={`pointer-events-none absolute border ${GLIDE} ${it.state === 'held' ? 'border-amber' : 'border-ink'}`}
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
                    <Swatch it={it} />
                  </span>
                )}
              </div>
            )}
            {it.state === 'held' && !it.box && now && (
              <div
                className={`pointer-events-none absolute h-[5cqmin] w-[5cqmin] -translate-x-1/2 -translate-y-1/2 border border-amber ${GLIDE}`}
                style={{ left: `${now[0] * 100}%`, top: `${now[1] * 100}%` }}
              >
                <span className="absolute -top-4 left-0 whitespace-nowrap bg-amber px-1 text-[10px] font-bold text-black">
                  {holding}
                  <Swatch it={it} />
                </span>
              </div>
            )}
            {it.state !== 'held' && it.end && !(unsure && it.path.length === 0) && (
              <div
                className={`pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 ${GLIDE}`}
                style={{
                  left: `${it.end[0] * 100}%`,
                  top: `${it.end[1] * 100}%`,
                }}
              >
                {unsure ? (
                  <span className="block h-2.5 w-2.5 rounded-full border-2 border-placed bg-transparent" />
                ) : it.state === 'placed' ? (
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
