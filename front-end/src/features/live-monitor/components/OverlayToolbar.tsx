import type { LabelLayer, OverlayPrefs, PathLayer, PeopleLayer } from '../overlayPrefs';
import type { WallLayout, WallPrefs } from '../wallPrefs';
import { CAMERA_DRAG_TYPE } from '../wallPrefs';

function Choice<T extends string | boolean>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: [T, string][];
  onChange: (value: T) => void;
}) {
  return (
    <div className="flex items-center gap-1">
      <span className="uppercase tracking-[0.16em]">{label}</span>
      {options.map(([v, text]) => (
        <button
          key={String(v)}
          type="button"
          aria-pressed={v === value}
          onClick={() => onChange(v)}
          className={`border px-1.5 py-0.5 normal-case tracking-normal ${
            v === value ? 'border-ink text-ink' : 'border-line text-dim hover:text-ink'
          }`}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

const PEOPLE: [PeopleLayer, string][] = [
  ['skeleton', 'Skeleton'],
  ['box', 'Box'],
  ['off', 'Off'],
];
const PATHS: [PathLayer, string][] = [
  ['all', 'All'],
  ['moving', 'Moving'],
  ['off', 'Off'],
];
const LABELS: [LabelLayer, string][] = [
  ['full', 'Full'],
  ['id', 'ID'],
];
const LAYOUTS: [WallLayout, string][] = [
  ['auto', 'Auto'],
  ['1', '1'],
  ['2', '2'],
  ['4', '4'],
  ['9', '9'],
];
const OFF_CAMERAS: [boolean, string][] = [
  [false, 'Show'],
  [true, 'Hide'],
];

// What the tiles draw over the picture (fewer layers, less clutter), and how
// the wall is laid out: how many tiles, whether cameras turned off get one.
// The wall choices only show on the grid (wall given), not on one large camera.
export function OverlayToolbar({
  prefs,
  onChange,
  wall,
  onWallChange,
  notShown = [],
}: {
  prefs: OverlayPrefs;
  onChange: (patch: Partial<OverlayPrefs>) => void;
  wall?: WallPrefs;
  onWallChange?: (patch: Partial<WallPrefs>) => void;
  notShown?: { id: string; name: string }[]; // cameras the layout has no tile for
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-line px-4 py-1.5 text-[10px] text-dim">
      <Choice label="People" value={prefs.people} options={PEOPLE} onChange={(people) => onChange({ people })} />
      <Choice label="Item paths" value={prefs.paths} options={PATHS} onChange={(paths) => onChange({ paths })} />
      <Choice label="Item labels" value={prefs.labels} options={LABELS} onChange={(labels) => onChange({ labels })} />
      {wall && onWallChange && (
        <>
          <Choice label="Layout" value={wall.layout} options={LAYOUTS} onChange={(layout) => onWallChange({ layout })} />
          <Choice
            label="Off cameras"
            value={wall.hideOff}
            options={OFF_CAMERAS}
            onChange={(hideOff) => onWallChange({ hideOff })}
          />
          {notShown.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              <span className="uppercase tracking-[0.16em]">No tile</span>
              {notShown.map((c) => (
                <span
                  key={c.id}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(CAMERA_DRAG_TYPE, c.id);
                    e.dataTransfer.effectAllowed = 'move';
                  }}
                  title="Drag onto a tile to show this camera there"
                  className="cursor-grab border border-line px-1.5 py-0.5 normal-case tracking-normal text-ink"
                >
                  {c.name}
                </span>
              ))}
            </div>
          )}
          <span className="ml-auto">Drag a tile to move it, or Alt+←/→ on a tile.</span>
        </>
      )}
    </div>
  );
}
