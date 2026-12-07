import type { Clip, ClipItem } from './types';
import { itemNo } from './types';

// Pure rules about saved clips: which ones repeat another, a one-line summary
// for the table, and the search over what a clip shows.

// The local day a clip started on, "2026-11-22".
export function clipDay(ms: number): string {
  const d = new Date(ms);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

// Which clip of two to keep: a journey clip, then more items, then longer, then
// the id (a strict order, so two clips can never each be the other's duplicate).
function outranks(a: Clip, b: Clip): boolean {
  const key = (c: Clip) => [c.cameraIds?.length ? 1 : 0, c.items?.length ?? 0, c.durationMs];
  const ka = key(a);
  const kb = key(b);
  for (let i = 0; i < ka.length; i += 1) if (ka[i] !== kb[i]) return ka[i] > kb[i];
  return a.id > b.id;
}

const SAME_MOMENT_MS = 2000; // clocks of two cameras' clips, and their pre-roll, differ this much

// Are the item's pick and end (in `clip`) inside the time `other` covers?
function shownDuring(clip: Clip, it: ClipItem, other: Clip): boolean {
  const pick = clip.startedAt + it.pickOffsetMs;
  const end = clip.startedAt + (it.endOffsetMs ?? clip.durationMs);
  return pick >= other.startedAt - SAME_MOMENT_MS && end <= other.endedAt + SAME_MOMENT_MS;
}

// A clip is a duplicate when every item it shows is also in another clip of
// the same day that outranks it, at the same moments (the same item seen by
// two cameras, saved twice). -> clip id -> the id of the clip to keep instead.
export function findDuplicates(clips: Clip[]): Map<string, string> {
  const withItems = clips.filter((c) => c.trigger !== 'sensor' && c.items?.length);
  const byItem = new Map<string, Clip[]>(); // `${day}:${item id}` -> clips showing it
  for (const clip of withItems) {
    const day = clipDay(clip.startedAt);
    for (const it of clip.items ?? []) {
      const key = `${day}:${it.id}`;
      const list = byItem.get(key);
      if (list) list.push(clip);
      else byItem.set(key, [clip]);
    }
  }
  const out = new Map<string, string>();
  for (const clip of withItems) {
    const day = clipDay(clip.startedAt);
    const items = clip.items ?? [];
    const ids = new Set(items.map((it) => it.id));
    let keeper: Clip | null = null;
    for (const other of byItem.get(`${day}:${items[0].id}`) ?? []) {
      if (other === clip || !outranks(other, clip)) continue;
      const has = new Set((other.items ?? []).map((it) => it.id));
      if (![...ids].every((id) => has.has(id))) continue;
      // ... at the same moments: the same item taken again later (or carried
      // back in) is another event, not the same one saved twice
      if (!items.every((it) => shownDuring(clip, it, other))) continue;
      if (!keeper || outranks(other, keeper)) keeper = other;
    }
    if (keeper) out.set(clip.id, keeper.id);
  }
  // A keeper that is itself a duplicate: point at the clip finally kept.
  for (const [id, keeperId] of out) {
    let k = keeperId;
    for (let hops = 0; out.has(k) && hops < 20; hops += 1) k = out.get(k) as string;
    out.set(id, k);
  }
  return out;
}

const ENDED_VI: Partial<Record<ClipItem['state'], string>> = {
  placed: 'đặt lại',
  gone: 'mang ra',
  held: 'còn cầm',
};

// What the models guess an item is: "bottle xanh lá" (name, colour; either may be missing).
export function itemLooks(it: { name?: string | null; colour?: string | null }): string {
  return [it.name, it.colour].filter(Boolean).join(' ');
}

// One line for the clip table: "Món 88 #754 · bottle xanh lá · đặt lại";
// several items: "Món 97, 98, 99 +5 · #754, #752".
export function clipSummary(clip: Clip): string {
  if (clip.trigger === 'sensor') return clip.sensorName ? `Cảm biến ${clip.sensorName}` : 'Cảm biến';
  const items = clip.items ?? [];
  if (!items.length) return clip.description || clip.label;
  if (items.length === 1) {
    const it = items[0];
    return [
      `Món ${itemNo(it)}${it.trackId !== null ? ` #${it.trackId}` : ''}`,
      itemLooks(it),
      ENDED_VI[it.state] ?? '',
    ]
      .filter(Boolean)
      .join(' · ');
  }
  const shown = items.slice(0, 3).map((it) => itemNo(it)).join(', ');
  const more = items.length > 3 ? ` +${items.length - 3}` : '';
  const people = [...new Set(items.map((it) => it.trackId).filter((t) => t !== null))].map((t) => `#${t}`);
  const looks = [...new Set(items.map(itemLooks).filter(Boolean))].slice(0, 2).join(', ');
  return [`Món ${shown}${more}`, people.slice(0, 3).join(', '), looks].filter(Boolean).join(' · ');
}

// Lowercase, no Vietnamese marks ("xanh lá" and "xanh la" both match), đ -> d.
export function foldText(text: string): string {
  return text.normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/đ/gi, 'd').toLowerCase();
}

// Split on spaces and , ; ( ) . so a search for "12" never hits the time "0:12".
function words(text: string): string[] {
  return foldText(text).split(/[\s,;().·→]+/).filter(Boolean);
}

// Everything a clip can be found by: item numbers ("mon 12", "12", "item 12"),
// people (#754), the items' names and colours, how they ended, the cameras,
// the sensor and the description.
export function clipWords(clip: Clip, cameraNames: string[]): string[] {
  const out = new Set<string>();
  const add = (text: string | null | undefined) => {
    if (text) for (const w of words(text)) out.add(w);
  };
  for (const it of clip.items ?? []) {
    out.add(String(itemNo(it)));
    if (it.trackId !== null) out.add(`#${it.trackId}`);
    add(it.name);
    add(it.colour);
    add(ENDED_VI[it.state]);
  }
  if (clip.items?.length) ['mon', 'item'].forEach((w) => out.add(w));
  cameraNames.forEach(add);
  add(clip.sensorName);
  add(clip.description);
  add(clip.label);
  return [...out];
}

// Every word of the query starts some word of the clip; a number ("12", "#754")
// must be the whole word, so item 12 does not also find 120 and 121.
export function matchesSearch(clipWordList: string[], query: string): boolean {
  return words(query).every((q) =>
    /^#?\d+$/.test(q) ? clipWordList.includes(q) : clipWordList.some((w) => w.startsWith(q)),
  );
}
