import type { ReactNode } from 'react';

type BadgeTone = 'ink' | 'dim' | 'alarm';

const tones: Record<BadgeTone, string> = {
  ink: 'border-ink/60 text-ink',
  dim: 'border-line text-dim',
  alarm: 'border-alarm/60 text-alarm',
};

export function Badge({ tone = 'dim', children }: { tone?: BadgeTone; children: ReactNode }) {
  return (
    <span
      className={`inline-block border px-1.5 py-px text-[10px] uppercase tracking-[0.12em] ${tones[tone]}`}
    >
      {children}
    </span>
  );
}
