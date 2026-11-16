import { useState } from 'react';
import type { FormEvent } from 'react';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Field, FormError, Input } from '../../components/ui/Field';
import { MIN_PASSWORD_LENGTH } from '../../domain/permissions';
import { useAuth } from './authContext';

export function ChangePasswordDialog({ onClose }: { onClose: () => void }) {
  const { changePassword } = useAuth();
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [confirm, setConfirm] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [checks, setChecks] = useState<{ current?: string; next?: string; confirm?: string }>({});
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);

  const mismatch = confirm.length > 0 && confirm !== next;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const found = {
      current: current ? undefined : 'Enter your current password.',
      next: next.length >= MIN_PASSWORD_LENGTH ? undefined : `Use at least ${MIN_PASSWORD_LENGTH} characters.`,
      confirm: confirm === next ? undefined : "The passwords don't match.",
    };
    setChecks(found);
    if (found.current || found.next || found.confirm) return;
    setBusy(true);
    setError(null);
    try {
      await changePassword(current, next);
      setDone(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not change the password.');
    }
    setBusy(false);
  };

  return (
    <Dialog title="Change password" onClose={onClose} width={400}>
      {done ? (
        <div className="space-y-4">
          <p>Password changed. Use the new one next time you sign in.</p>
          <div className="flex justify-end">
            <Button type="button" variant="ghost" onClick={onClose}>
              Close
            </Button>
          </div>
        </div>
      ) : (
        <form onSubmit={handleSubmit} className="space-y-4">
          <Field label="Current password" error={checks.current}>
            <Input
              type="password"
              autoComplete="current-password"
              value={current}
              onChange={(e) => {
                setCurrent(e.target.value);
                setChecks((c) => ({ ...c, current: undefined }));
              }}
            />
          </Field>
          <Field label="New password" hint={`At least ${MIN_PASSWORD_LENGTH} characters.`} error={checks.next}>
            <Input
              type="password"
              autoComplete="new-password"
              value={next}
              onChange={(e) => {
                setNext(e.target.value);
                setChecks((c) => ({ ...c, next: undefined }));
              }}
            />
          </Field>
          <Field label="Repeat new password" error={mismatch ? "The passwords don't match." : checks.confirm}>
            <Input
              type="password"
              autoComplete="new-password"
              value={confirm}
              onChange={(e) => {
                setConfirm(e.target.value);
                setChecks((c) => ({ ...c, confirm: undefined }));
              }}
            />
          </Field>
          <FormError message={error} />
          <div className="flex justify-end gap-2">
            <Button type="button" variant="ghost" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" disabled={busy}>
              {busy ? 'Saving…' : 'Change password'}
            </Button>
          </div>
        </form>
      )}
    </Dialog>
  );
}
