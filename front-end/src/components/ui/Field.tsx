import type { InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from 'react';

const control =
  'w-full border border-line bg-plate px-2 py-1.5 text-[12px] text-ink outline-none placeholder:text-dim/50 focus:border-ink disabled:opacity-50';

interface FieldProps {
  label: string;
  error?: string | null;
  hint?: string;
  children: ReactNode;
}

// Label (10px caps) over the control, validation message under it.
export function Field({ label, error, hint, children }: FieldProps) {
  return (
    <label className="block">
      <span className="mb-1 block text-[10px] uppercase tracking-[0.16em] text-dim">{label}</span>
      {children}
      {error ? (
        <span className="mt-1 block text-[11px] text-alarm">{error}</span>
      ) : (
        hint && <span className="mt-1 block text-[11px] text-dim">{hint}</span>
      )}
    </label>
  );
}

export function Input({ className = '', ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return <input className={`${control} ${className}`} {...props} />;
}

export function Select({ className = '', ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return <select className={`${control} ${className}`} {...props} />;
}

export function Checkbox({
  label,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string }) {
  return (
    <label className="flex items-center gap-2 text-[12px] text-ink">
      <input type="checkbox" className="h-3.5 w-3.5 accent-[var(--color-ink)]" {...props} />
      {label}
    </label>
  );
}

// Form-level error, above the dialog buttons.
export function FormError({ message }: { message: string | null }) {
  if (!message) return null;
  return <div className="border border-alarm/40 bg-alarm/10 px-2 py-1.5 text-[12px] text-alarm">{message}</div>;
}
