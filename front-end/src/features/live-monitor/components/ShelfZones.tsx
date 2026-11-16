import type { MouseEvent } from 'react';
import { Button } from '../../../components/ui/Button';
import type { ShelfZone, ZonePoint } from '../../../domain/types';
import { ZONE_KIND_WORD, zoneActionBlocked, type ZoneDraft, type ZoneKind } from '../useZoneDraft';

// ZoneShapes and ZoneDrawLayer sit on the video stage, whose box is exactly
// the video frame, so 0-1 zone coordinates map straight onto it.

// Shelves in the ink colour, checkout floors in amber.
const KIND_COLOR: Record<ZoneKind, string> = { shelf: 'var(--color-ink)', checkout: 'var(--color-amber)' };

function toPoints(zone: ZonePoint[]): string {
  return zone.map(([x, y]) => `${x},${y}`).join(' ');
}

export function ZoneShapes({ zones, checkout = [] }: { zones: ShelfZone[]; checkout?: ShelfZone[] }) {
  const shapes: [ZoneKind, ShelfZone][] = [
    ...zones.map((z): [ZoneKind, ShelfZone] => ['shelf', z]),
    ...checkout.map((z): [ZoneKind, ShelfZone] => ['checkout', z]),
  ];
  return (
    <svg
      viewBox="0 0 1 1"
      preserveAspectRatio="none"
      className="pointer-events-none absolute inset-0 h-full w-full"
    >
      {shapes.map(([kind, zone], i) => (
        <polygon
          key={i}
          points={toPoints(zone)}
          fill={KIND_COLOR[kind]}
          fillOpacity={0.08}
          stroke={KIND_COLOR[kind]}
          strokeWidth={1.5}
          strokeDasharray={kind === 'checkout' ? '4 3' : undefined}
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

interface ZoneDrawLayerProps {
  draft: ZoneDraft;
  onAddPoint: (point: ZonePoint) => void;
}

export function ZoneDrawLayer({ draft, onAddPoint }: ZoneDrawLayerProps) {
  const { current } = draft;
  const color = KIND_COLOR[draft.kind];
  const handleClick = (event: MouseEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    onAddPoint([Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000]);
  };

  return (
    <div className="absolute inset-0 cursor-crosshair bg-black/30" onClick={handleClick}>
      <ZoneShapes zones={draft.closed} checkout={draft.checkout} />
      <svg
        viewBox="0 0 1 1"
        preserveAspectRatio="none"
        className="pointer-events-none absolute inset-0 h-full w-full"
      >
        {current.length > 1 && (
          <polyline
            points={toPoints(current)}
            fill="none"
            stroke={color}
            strokeWidth={1.5}
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>
      {current.map(([x, y], i) => (
        <span
          key={i}
          className="pointer-events-none absolute h-2 w-2 -translate-x-1/2 -translate-y-1/2"
          style={{ left: `${x * 100}%`, top: `${y * 100}%`, background: color }}
        />
      ))}
    </div>
  );
}

interface ZoneToolbarProps {
  draft: ZoneDraft;
  notice: string | null; // why the last key did nothing
  onKind: (kind: ZoneKind) => void;
  onCloseShape: () => void;
  onUndo: () => void;
  onClear: () => void;
  onSave: () => void;
  onCancel: () => void;
}

// Lives above the video, never on it, so no click meant for the picture can
// land on a button.
export function ZoneToolbar({ draft, notice, onKind, onCloseShape, onUndo, onClear, onSave, onCancel }: ZoneToolbarProps) {
  const pointCount = draft.current.length;
  return (
    <div className="flex flex-wrap items-center justify-end gap-2">
      <span role="status" className={`text-[11px] ${notice ? 'text-alarm' : 'text-dim'}`}>
        {notice ??
          `Click the ${ZONE_KIND_WORD[draft.kind]} on the video · ${pointCount} point${pointCount === 1 ? '' : 's'} · ` +
            `${draft.closed.length} shelf · ${draft.checkout.length} checkout`}
      </span>
      <div className="flex" role="group" aria-label="Zone kind (C switches)">
        {(['shelf', 'checkout'] as const).map((kind) => {
          const on = draft.kind === kind;
          return (
            <button
              key={kind}
              type="button"
              aria-pressed={on}
              onClick={() => onKind(kind)}
              title={kind === 'shelf' ? 'Where items are taken from' : 'Floor where items count as paid'}
              className={`border px-3 py-2 text-[12px] uppercase tracking-[0.1em] transition-colors ${
                on ? '' : 'border-line text-dim hover:text-ink'
              }`}
              style={on ? { borderColor: KIND_COLOR[kind], color: KIND_COLOR[kind] } : undefined}
            >
              {kind === 'shelf' ? 'Shelf' : 'Checkout'} {kind === draft.kind ? '' : '(C)'}
            </button>
          );
        })}
      </div>
      <Button variant="ghost" onClick={onCloseShape} disabledReason={zoneActionBlocked(draft, 'close')}>
        Close shape (N)
      </Button>
      <Button variant="ghost" onClick={onUndo} disabledReason={zoneActionBlocked(draft, 'undo')}>
        Undo (Z)
      </Button>
      <Button variant="ghost" onClick={onClear} disabledReason={zoneActionBlocked(draft, 'clear')}>
        Clear
      </Button>
      <Button onClick={onSave} disabledReason={zoneActionBlocked(draft, 'save')}>
        Save zones (S)
      </Button>
      <Button variant="ghost" onClick={onCancel}>
        Cancel (Esc)
      </Button>
    </div>
  );
}
