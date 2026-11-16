import { useState } from 'react';
import type { FormEvent } from 'react';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Field, FormError, Input, Select } from '../../components/ui/Field';
import { MIN_PASSWORD_LENGTH, ROLE_LABEL, ROLES, USERNAME_PATTERN } from '../../domain/permissions';
import type { NewUser, Role, User, UserPatch } from '../../domain/types';

const ROLE_HINT: Record<Role, string> = {
  admin: 'Everything, including accounts and cameras.',
  operator: 'Runs the monitor and reviews clips.',
  viewer: 'Looks at cameras and clips only.',
};

function errorText(err: unknown, fallback: string) {
  return err instanceof Error ? err.message : fallback;
}

type Problems = Partial<Record<'username' | 'password' | 'confirm', string>>;

// Field messages for a new password and its repeat; empty when both are fine.
function passwordProblems(password: string, confirm: string): Problems {
  return {
    password: password.length >= MIN_PASSWORD_LENGTH ? undefined : `Use at least ${MIN_PASSWORD_LENGTH} characters.`,
    confirm: confirm === password ? undefined : "The passwords don't match.",
  };
}

interface UserFormDialogProps {
  user: User | null; // null = add a new account
  isSelf: boolean;
  onCreate: (input: NewUser) => Promise<void>;
  onUpdate: (patch: UserPatch) => Promise<void>;
  onClose: () => void;
}

export function UserFormDialog({ user, isSelf, onCreate, onUpdate, onClose }: UserFormDialogProps) {
  const [username, setUsername] = useState('');
  const [fullName, setFullName] = useState(user?.fullName ?? '');
  const [role, setRole] = useState<Role>(user?.role ?? 'operator');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [problems, setProblems] = useState<Problems>({});
  const [busy, setBusy] = useState(false);

  const mismatch = confirm.length > 0 && confirm !== password;
  const clearProblem = (key: keyof Problems) => setProblems((p) => ({ ...p, [key]: undefined }));

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!user) {
      const name = username.trim().toLowerCase();
      const found: Problems = {
        username: !name
          ? 'Pick a username.'
          : USERNAME_PATTERN.test(name)
            ? undefined
            : 'Use 3–32 characters: a–z, 0–9, dot, dash or underscore.',
        ...passwordProblems(password, confirm),
      };
      setProblems(found);
      if (Object.values(found).some(Boolean)) return;
    }
    setBusy(true);
    setError(null);
    try {
      if (user) await onUpdate({ fullName, role });
      else await onCreate({ username, fullName, role, password });
      onClose();
    } catch (err) {
      setError(errorText(err, 'Could not save the account.'));
      setBusy(false);
    }
  };

  return (
    <Dialog title={user ? `Edit account · ${user.username}` : 'Add account'} onClose={onClose} width={440}>
      <form onSubmit={handleSubmit} className="space-y-4">
        {!user && (
          <Field label="Username" hint="3–32 characters: a–z, 0–9, dot, dash or underscore." error={problems.username}>
            <Input
              autoFocus
              autoComplete="off"
              value={username}
              onChange={(e) => {
                setUsername(e.target.value);
                clearProblem('username');
              }}
            />
          </Field>
        )}
        <Field label="Full name">
          <Input autoFocus={Boolean(user)} value={fullName} onChange={(e) => setFullName(e.target.value)} />
        </Field>
        <Field label="Role" hint={isSelf ? "You can't change your own role." : ROLE_HINT[role]}>
          <Select value={role} onChange={(e) => setRole(e.target.value as Role)} disabled={isSelf}>
            {ROLES.map((r) => (
              <option key={r} value={r}>
                {ROLE_LABEL[r]}
              </option>
            ))}
          </Select>
        </Field>
        {!user && (
          <>
            <Field
              label="Password"
              hint={`At least ${MIN_PASSWORD_LENGTH} characters. Share it privately.`}
              error={problems.password}
            >
              <Input
                type="password"
                autoComplete="new-password"
                value={password}
                onChange={(e) => {
                  setPassword(e.target.value);
                  clearProblem('password');
                }}
              />
            </Field>
            <Field label="Repeat password" error={mismatch ? "The passwords don't match." : problems.confirm}>
              <Input
                type="password"
                autoComplete="new-password"
                value={confirm}
                onChange={(e) => {
                  setConfirm(e.target.value);
                  clearProblem('confirm');
                }}
              />
            </Field>
          </>
        )}
        <FormError message={error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" disabled={busy}>
            {busy ? 'Saving…' : user ? 'Save account' : 'Add account'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

interface ResetPasswordDialogProps {
  user: User;
  onReset: (newPassword: string) => Promise<void>;
  onClose: () => void;
}

// For someone who forgot theirs; your own goes through Change password,
// which asks for the current one.
export function ResetPasswordDialog({ user, onReset, onClose }: ResetPasswordDialogProps) {
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [problems, setProblems] = useState<Problems>({});
  const [busy, setBusy] = useState(false);
  const mismatch = confirm.length > 0 && confirm !== password;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const found = passwordProblems(password, confirm);
    setProblems(found);
    if (found.password || found.confirm) return;
    setBusy(true);
    setError(null);
    try {
      await onReset(password);
      onClose();
    } catch (err) {
      setError(errorText(err, 'Could not reset the password.'));
      setBusy(false);
    }
  };

  return (
    <Dialog title={`Reset password · ${user.username}`} onClose={onClose} width={400}>
      <form onSubmit={handleSubmit} className="space-y-4">
        <Field label="New password" hint={`At least ${MIN_PASSWORD_LENGTH} characters.`} error={problems.password}>
          <Input
            autoFocus
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(e) => {
              setPassword(e.target.value);
              setProblems((p) => ({ ...p, password: undefined }));
            }}
          />
        </Field>
        <Field label="Repeat new password" error={mismatch ? "The passwords don't match." : problems.confirm}>
          <Input
            type="password"
            autoComplete="new-password"
            value={confirm}
            onChange={(e) => {
              setConfirm(e.target.value);
              setProblems((p) => ({ ...p, confirm: undefined }));
            }}
          />
        </Field>
        <FormError message={error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" disabled={busy}>
            {busy ? 'Saving…' : 'Reset password'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
