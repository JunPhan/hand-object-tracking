import type { ItemState, TrackedItem } from '../../../domain/types';
import { itemNo } from '../../../domain/types';
import { itemLooks } from '../../../domain/clips';

// What the end marker of an item's way says, in short Vietnamese: one word per state
// (placed, gone...), the same words as the clip table (domain/clips clipSummary).
const ENDED: Record<Exclude<ItemState, 'held'>, string> = {
  placed: 'đặt lại',
  returned: 'trả lại',
  paid: 'đã trả',
  gone: 'mang ra',
  lost: 'mất',
};

// The colour the server measured on the item's newest look, beside its words: a
// wrong word with a right swatch is the naming; a wrong swatch is the box (off the
// item) or the camera's colours (Cameras → Picture colours).
function Swatch({ it }: { it: TrackedItem }) {
  if (!it.swatch) return null;
  const now = it.colourNow && it.colourNow !== it.colour ? ` (giờ ${it.colourNow})` : '';
  return (
    <>
      <span
        className="ml-0.5 inline-block h-1.5 w-1.5 border border-black align-middle"
        style={{ backgroundColor: it.swatch }}
        title={`Màu đo ở lần nhìn mới nhất: ${it.swatch}${it.colourNow ? `, "${it.colourNow}"` : ''}`}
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
// Labels in small type (8px), whatever they say: a crowded picture's labels covered the
// people (2026-12-14). idOnly (View → Item labels: ID): each label is the item's number
// only, and the pick ring has none.
const TAG = 'whitespace-nowrap px-0.5 text-[8px] leading-tight font-bold text-black';
export function ItemTrails({ items, idOnly = false }: { items?: TrackedItem[]; idOnly?: boolean }) {
  if (!items?.length) return null;
  const tag = TAG;
  const above = '-top-3';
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
        const name = `Món ${itemNo(it)}`;
        // still in hand: who holds it, what the models guess it is (name, colour), where it came
        // from, and how sure the server is that it is an item at all
        const who = it.trackId !== null ? `#${it.trackId}` : '#…';
        const looks = itemLooks({ name: it.name, colour: it.colour }); // name: CLIP once put down; never the detector's guess
        const holding = idOnly
          ? `${itemNo(it)}`
          : `${name} · ${who}${looks ? ` · ${looks}` : ''}${it.from ? ` · từ ${it.from}` : ''}${it.certain ? '' : ' · chưa chắc'}`;
        // put down where nothing new lies (its box slid onto a wall, a chair, a person): where it
        // lies is not known; a hollow dot while its way shows, then nothing
        const unsure = it.state === 'placed' && !!it.placeUnsure;
        const ended = unsure
          ? 'đặt lại?'
          : it.state === 'placed' && it.settling
            ? 'đang đặt' // let go: the server still follows it; where it lies is final a moment later
            : it.endedIn
            ? `${ENDED[it.state as Exclude<ItemState, 'held'>]} (${it.endedIn})`
            : null;
        return (
          <div key={it.id}>
            {it.path.length > 0 && (
              <span
                title={it.from ? `${name} vào hình ở đây, từ ${it.from}` : `${name} được lấy ở đây`}
                className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                style={{ left: `${sx * 100}%`, top: `${sy * 100}%` }}
              >
                <svg viewBox="0 0 12 12" className="block h-3 w-3 text-alarm" aria-hidden="true">
                  <circle cx="6" cy="6" r="5" fill="none" stroke="black" strokeWidth="2.5" />
                  <circle cx="6" cy="6" r="5" fill="none" stroke="currentColor" strokeWidth="1.25" />
                  <path d="M3.5 3.5 8.5 8.5 M3.5 8.5 8.5 3.5" stroke="currentColor" strokeWidth="1.25" />
                </svg>
                {it.state === 'held' && !idOnly && (
                  <span className={`absolute left-3 top-1/2 -translate-y-1/2 bg-alarm ${tag}`}>
                    {it.from ? `${name} vào` : `${name} lấy`}
                  </span>
                )}
              </span>
            )}
            {it.box && (
              <div
                title={it.label ? `Model đoán: ${it.label}` : undefined}
                className={`pointer-events-none absolute border ${GLIDE} ${it.state === 'held' ? 'border-amber' : 'border-ink'}`}
                style={{
                  left: `${it.box[0] * 100}%`,
                  top: `${it.box[1] * 100}%`,
                  width: `${(it.box[2] - it.box[0]) * 100}%`,
                  height: `${(it.box[3] - it.box[1]) * 100}%`,
                }}
              >
                {it.state === 'held' && (
                  <span className={`absolute ${above} left-0 bg-amber ${tag}`}>
                    {holding}
                    {!idOnly && <Swatch it={it} />}
                  </span>
                )}
              </div>
            )}
            {it.state === 'held' && !it.box && now && (
              <div
                className={`pointer-events-none absolute h-[5cqmin] w-[5cqmin] -translate-x-1/2 -translate-y-1/2 border border-amber ${GLIDE}`}
                style={{ left: `${now[0] * 100}%`, top: `${now[1] * 100}%` }}
              >
                <span className={`absolute ${above} left-0 bg-amber ${tag}`}>
                  {holding}
                  {!idOnly && <Swatch it={it} />}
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
                  className={`absolute left-3 top-1/2 -translate-y-1/2 ${tag} ${
                    it.state === 'placed' ? 'bg-placed' : 'bg-ink'
                  }`}
                >
                  {it.path.length > 0 && !idOnly ? `${name} · ${ended ?? ENDED[it.state]}` : `${itemNo(it)}`}
                </span>
              </div>
            )}
          </div>
        );
      })}
    </>
  );
}
