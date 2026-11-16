import { useEffect, useRef } from 'react';
import type { ReactNode } from 'react';

interface DialogProps {
  title: string;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  width?: number; // px
}

// Native modal <dialog>: backdrop, focus trap and Esc come from the browser.
// Rendered = open; the parent unmounts it to close.
export function Dialog({ title, onClose, children, footer, width = 480 }: DialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      style={{ width }}
      className="m-auto max-w-[calc(100vw_-_2rem)] border border-line bg-console p-0 text-ink backdrop:bg-black/70"
    >
      <div className="border-b border-line bg-plate px-4 py-2 text-[10px] uppercase tracking-[0.16em] text-dim">
        {title}
      </div>
      <div className="p-4 text-[12px]">{children}</div>
      {footer && <div className="flex justify-end gap-2 border-t border-line p-4">{footer}</div>}
    </dialog>
  );
}
