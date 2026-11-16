import { useEffect, useRef, useState } from 'react';
import type { ShelfZone, ZonePoint } from '../../domain/types';

// shelf: a surface items are taken from (used when the server runs with
// --surfaces zones; by default the whole picture is one). checkout: a floor
// where items count as paid.
export type ZoneKind = 'shelf' | 'checkout';

export interface ZoneDraft {
  closed: ShelfZone[]; // shelf zones
  checkout: ShelfZone[];
  current: ZonePoint[]; // the open shape, of `kind`
  kind: ZoneKind; // what the next closed shape becomes
}

const NOTICE_MS = 3500;

export const ZONE_KIND_WORD: Record<ZoneKind, string> = { shelf: 'shelf', checkout: 'checkout floor' };

function listOf(draft: ZoneDraft): ShelfZone[] {
  return draft.kind === 'shelf' ? draft.closed : draft.checkout;
}

function withList(draft: ZoneDraft, list: ShelfZone[]): ZoneDraft {
  return draft.kind === 'shelf' ? { ...draft, closed: list } : { ...draft, checkout: list };
}

// Why each action can't run on this draft; null = it can. Shared by the
// toolbar buttons and the keys, so both explain themselves the same way.
// Undo and clear act on the kind being drawn.
export function zoneActionBlocked(draft: ZoneDraft, action: 'close' | 'undo' | 'clear' | 'save'): string | null {
  const pending = draft.current.length;
  const empty = pending === 0 && listOf(draft).length === 0;
  const word = draft.kind === 'shelf' ? 'shelf' : 'checkout';
  switch (action) {
    case 'close':
      return pending >= 3
        ? null
        : `A shape needs at least 3 points (${pending} so far): click the ${ZONE_KIND_WORD[draft.kind]} on the video.`;
    case 'undo':
      return empty ? `No ${word} zone to undo yet.` : null;
    case 'clear':
      return empty ? `No ${word} zones to clear yet.` : null;
    case 'save':
      // Saving would silently drop the unfinished shape.
      return pending > 0 && pending < 3
        ? `The open shape has only ${pending} point${pending === 1 ? '' : 's'}: add more, or press Z to remove them.`
        : null;
  }
}

// Zone drawing session, shared by the toolbar (above the video) and the
// click layer (on it). Click adds a
// point, N closes the shape and starts another, Z undoes (reopening the last
// shape when nothing is pending), S saves, Esc leaves without saving; C
// switches between shelf and checkout zones (an open shape switches with it).
// A key that can't act says why in `notice` instead of doing nothing.
export function useZoneDraft(onSave: (zones: ShelfZone[], checkout: ShelfZone[]) => void) {
  const [draft, setDraft] = useState<ZoneDraft | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const noticeTimer = useRef<number | undefined>(undefined);

  const say = (message: string) => {
    setNotice(message);
    window.clearTimeout(noticeTimer.current);
    noticeTimer.current = window.setTimeout(() => setNotice(null), NOTICE_MS);
  };
  useEffect(() => () => window.clearTimeout(noticeTimer.current), []);

  // Runs `apply` if the action is possible, otherwise explains why not.
  const attempt = (action: 'close' | 'undo' | 'clear' | 'save', apply: (d: ZoneDraft) => void) => {
    if (!draft) return;
    const blocked = zoneActionBlocked(draft, action);
    if (blocked) say(blocked);
    else {
      setNotice(null);
      apply(draft);
    }
  };

  const begin = (zones: ShelfZone[], checkout: ShelfZone[]) => {
    setNotice(null);
    setDraft({ closed: zones, checkout, current: [], kind: 'shelf' });
  };
  const cancel = () => {
    setNotice(null);
    setDraft(null);
  };

  const setKind = (kind: ZoneKind) => {
    setNotice(null);
    setDraft((d) => d && { ...d, kind });
  };
  const toggleKind = () => draft && setKind(draft.kind === 'shelf' ? 'checkout' : 'shelf');

  const addPoint = (point: ZonePoint) => {
    setNotice(null);
    setDraft((d) => d && { ...d, current: [...d.current, point] });
  };

  const closeShape = () =>
    attempt('close', (d) => setDraft({ ...withList(d, [...listOf(d), d.current]), current: [] }));

  const undo = () =>
    attempt('undo', (d) => {
      if (d.current.length > 0) setDraft({ ...d, current: d.current.slice(0, -1) });
      else {
        const list = listOf(d);
        setDraft({ ...withList(d, list.slice(0, -1)), current: list[list.length - 1] });
      }
    });

  const clear = () => attempt('clear', (d) => setDraft({ ...withList(d, []), current: [] }));

  const save = () =>
    attempt('save', (d) => {
      const done = d.current.length >= 3 ? withList(d, [...listOf(d), d.current]) : d;
      onSave(done.closed, done.checkout);
      setDraft(null);
    });

  // Rebinds every render so the keys always act on the current draft.
  useEffect(() => {
    if (!draft) return;
    const onKey = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if (key === 'n') closeShape();
      else if (key === 'z') undo();
      else if (key === 's') save();
      else if (key === 'c') toggleKind();
      else if (key === 'escape') cancel();
      else return;
      event.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  return { draft, notice, begin, cancel, setKind, addPoint, closeShape, undo, clear, save };
}
