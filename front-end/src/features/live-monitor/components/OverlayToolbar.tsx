import type { OverlayPrefs, PathLayer, PeopleLayer } from '../overlayPrefs';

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
const ZONES: [boolean, string][] = [
  [true, 'On'],
  [false, 'Off'],
];

// What the tiles draw over the picture: fewer layers, less clutter.
export function OverlayToolbar({
  prefs,
  onChange,
}: {
  prefs: OverlayPrefs;
  onChange: (patch: Partial<OverlayPrefs>) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-line px-4 py-1.5 text-[10px] text-dim">
      <Choice label="People" value={prefs.people} options={PEOPLE} onChange={(people) => onChange({ people })} />
      <Choice label="Item paths" value={prefs.paths} options={PATHS} onChange={(paths) => onChange({ paths })} />
      <Choice label="Zones" value={prefs.zones} options={ZONES} onChange={(zones) => onChange({ zones })} />
    </div>
  );
}
