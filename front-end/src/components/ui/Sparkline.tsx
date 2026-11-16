interface SparklineProps {
  values: number[]; // oldest first
  threshold?: number | null; // dashed alarm line
  step?: boolean; // on/off signals: square steps between 0 and 1
  alarm?: boolean; // draw in the alarm colour
  className?: string;
}

const WIDTH = 240;
const HEIGHT = 40;
const PAD = 3;

// A small trend line for a value over time (sensor readings): amber line and
// fill, red dashed threshold.
export function Sparkline({ values, threshold = null, step = false, alarm = false, className = 'h-10 w-full' }: SparklineProps) {
  const lo = step ? 0 : Math.min(...values, threshold ?? Infinity);
  const hi = step ? 1 : Math.max(...values, threshold ?? -Infinity);
  const span = hi - lo || 1;
  const y = (v: number) => PAD + (1 - (v - lo) / span) * (HEIGHT - 2 * PAD);
  const x = (i: number) => (values.length > 1 ? (i / (values.length - 1)) * WIDTH : 0);

  let line = values.map((v, i) => `${x(i)},${y(v)}`);
  if (step && values.length > 1) {
    line = values.flatMap((v, i) => (i === 0 ? [`${x(0)},${y(v)}`] : [`${x(i)},${y(values[i - 1])}`, `${x(i)},${y(v)}`]));
  }
  const color = alarm ? 'var(--color-alarm)' : 'var(--color-amber)';

  return (
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" className={className} aria-hidden="true">
      {threshold !== null && Number.isFinite(threshold) && (
        <line
          x1={0}
          x2={WIDTH}
          y1={y(threshold)}
          y2={y(threshold)}
          stroke="var(--color-alarm)"
          strokeWidth={1}
          strokeDasharray="4 3"
        />
      )}
      {values.length > 1 && (
        <>
          <polygon points={`0,${HEIGHT} ${line.join(' ')} ${WIDTH},${HEIGHT}`} fill={color} opacity={0.12} />
          <polyline points={line.join(' ')} fill="none" stroke={color} strokeWidth={1.5} />
        </>
      )}
    </svg>
  );
}
