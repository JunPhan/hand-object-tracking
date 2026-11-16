import { useEffect, useRef, useState } from 'react';
import type { ButtonHTMLAttributes, MouseEvent } from 'react';

type ButtonVariant = 'primary' | 'ghost' | 'danger';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  // Why the button can't be used right now. A button never just does
  // nothing: with a reason it looks disabled but stays focusable, shows the
  // reason on hover, and says it out loud when pressed. Plain `disabled` is
  // only for the moment a request is in flight (with a label saying so).
  disabledReason?: string | null;
  // Show the reason as a line under the button all the time (for a screen's
  // main action), instead of a bubble on click; a click then flashes it.
  reasonInline?: boolean;
}

const base = 'border px-4 py-2 text-[12px] uppercase tracking-[0.1em] transition-colors';
const inactive = 'cursor-not-allowed opacity-50';

const variants: Record<ButtonVariant, string> = {
  primary: 'border-amber text-amber',
  ghost: 'border-line text-dim',
  danger: 'border-alarm/60 text-alarm',
};

const hovers: Record<ButtonVariant, string> = {
  primary: 'hover:bg-amber/10',
  ghost: 'hover:border-ink hover:text-ink',
  danger: 'hover:bg-alarm/10',
};

const REASON_MS = 3500;

export function Button({
  variant = 'primary',
  className = '',
  disabledReason,
  reasonInline = false,
  disabled,
  onClick,
  ...props
}: ButtonProps) {
  const [bubble, setBubble] = useState<{ left: number; top: number } | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const blocked = Boolean(disabledReason) && !disabled;

  useEffect(() => () => window.clearTimeout(timer.current), []);

  const handleClick = (event: MouseEvent<HTMLButtonElement>) => {
    if (!blocked) {
      onClick?.(event);
      return;
    }
    event.preventDefault(); // a blocked submit button must not submit
    const rect = event.currentTarget.getBoundingClientRect();
    setBubble({ left: rect.left, top: rect.bottom + 4 });
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setBubble(null), REASON_MS);
  };

  return (
    <>
      <button
        {...props}
        disabled={disabled}
        aria-disabled={blocked || undefined}
        title={blocked ? disabledReason ?? undefined : props.title}
        onClick={handleClick}
        onBlur={(event) => {
          setBubble(null);
          props.onBlur?.(event);
        }}
        className={`${base} ${variants[variant]} ${disabled || blocked ? inactive : hovers[variant]} ${className}`}
      />
      {blocked && reasonInline && (
        <span
          role="status"
          className={`block max-w-[360px] text-[11px] normal-case tracking-normal ${bubble ? 'text-alarm' : 'text-dim'}`}
        >
          {disabledReason}
        </span>
      )}
      {blocked && !reasonInline && bubble && (
        // Fixed, so it never shifts the layout it sits in (flex rows, tables, dialogs).
        <span
          role="status"
          style={{ left: Math.max(8, Math.min(bubble.left, window.innerWidth - 276)), top: bubble.top }}
          className="fixed z-50 w-max max-w-[260px] border border-line bg-plate px-2 py-1 text-[11px] normal-case leading-snug tracking-normal text-ink"
        >
          {disabledReason}
        </span>
      )}
    </>
  );
}
