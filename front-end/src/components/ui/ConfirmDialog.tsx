import { useState } from 'react';
import { Button } from './Button';
import { Dialog } from './Dialog';
import { FormError } from './Field';

interface ConfirmDialogProps {
  title: string;
  message: string; // says what will happen, in plain words
  confirmLabel: string;
  onConfirm: () => Promise<void>;
  onClose: () => void;
}

// Every delete goes through here: the consequence is spelled out, and a
// failure stays on screen instead of silently closing the dialog.
export function ConfirmDialog({ title, message, confirmLabel, onConfirm, onClose }: ConfirmDialogProps) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleConfirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong.');
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={title}
      onClose={onClose}
      width={420}
      footer={
        <>
          <Button type="button" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="button" variant="danger" onClick={handleConfirm} disabled={busy}>
            {busy ? 'Working…' : confirmLabel}
          </Button>
        </>
      }
    >
      <p className="text-ink">{message}</p>
      <div className="mt-3">
        <FormError message={error} />
      </div>
    </Dialog>
  );
}
