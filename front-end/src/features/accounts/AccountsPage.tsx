import { useCallback, useEffect, useState } from 'react';
import { createAppApi } from '../../api/appApi';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { ConfirmDialog } from '../../components/ui/ConfirmDialog';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import { ROLE_LABEL } from '../../domain/permissions';
import type { User } from '../../domain/types';
import { useAuth } from '../auth/authContext';
import { ResetPasswordDialog, UserFormDialog } from './UserDialogs';

const appApi = createAppApi();

type DialogState =
  | { kind: 'add' }
  | { kind: 'edit'; user: User }
  | { kind: 'reset'; user: User }
  | { kind: 'delete'; user: User }
  | null;

// Admin only (route guard + the API both check users.manage). The safety
// rules — not yourself, always one active admin — are enforced by the API;
// the buttons only mirror them.
export function AccountsPage() {
  const { user: me } = useAuth();
  const [users, setUsers] = useState<User[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dialog, setDialog] = useState<DialogState>(null);

  const reload = useCallback(
    () =>
      appApi.users.list().then(
        (list) => {
          setUsers(list);
          setError(null);
        },
        (err: unknown) => setError(err instanceof Error ? err.message : 'Could not load accounts.'),
      ),
    [],
  );

  useEffect(() => {
    let active = true;
    appApi.users.list().then(
      (list) => {
        if (active) setUsers(list);
      },
      (err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : 'Could not load accounts.');
      },
    );
    return () => {
      active = false;
    };
  }, []);

  const toggleLock = async (user: User) => {
    try {
      await appApi.users.update(user.id, { locked: !user.locked });
      await reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not change the account.');
    }
  };

  const close = () => setDialog(null);

  return (
    <div className="h-full overflow-y-auto">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <div className="text-[10px] uppercase tracking-[0.16em] text-dim">Accounts · {users.length}</div>
        <Button onClick={() => setDialog({ kind: 'add' })}>Add account</Button>
      </div>

      {error && <div className="border-b border-line bg-alarm/10 px-4 py-2 text-[12px] text-alarm">{error}</div>}

      <table className={tableClass}>
        <thead>
          <tr>
            <th className={thClass}>Username</th>
            <th className={thClass}>Full name</th>
            <th className={thClass}>Role</th>
            <th className={thClass}>Status</th>
            <th className={thClass}>Created</th>
            <th className={thClass} />
          </tr>
        </thead>
        <tbody>
          {users.map((user) => {
            const isSelf = user.id === me?.id;
            return (
              <tr key={user.id}>
                <td className={tdClass}>
                  <span className="text-ink">{user.username}</span>
                  {isSelf && <span className="ml-2 text-[10px] uppercase tracking-[0.12em] text-dim">you</span>}
                </td>
                <td className={tdClass}>{user.fullName || <span className="text-dim">—</span>}</td>
                <td className={tdClass}>{ROLE_LABEL[user.role]}</td>
                <td className={tdClass}>
                  <Badge tone={user.locked ? 'alarm' : 'dim'}>{user.locked ? 'Locked' : 'Active'}</Badge>
                </td>
                <td className={`${tdClass} text-dim`}>{new Date(user.createdAt).toLocaleDateString('en-GB')}</td>
                <td className={`${tdClass} text-right`}>
                  <div className="flex justify-end gap-2">
                    <Button variant="ghost" onClick={() => setDialog({ kind: 'edit', user })}>
                      Edit
                    </Button>
                    <Button variant="ghost" onClick={() => setDialog({ kind: 'reset', user })}>
                      Reset password
                    </Button>
                    <Button
                      variant="ghost"
                      onClick={() => void toggleLock(user)}
                      disabledReason={isSelf ? "You can't lock your own account." : null}
                    >
                      {user.locked ? 'Unlock' : 'Lock'}
                    </Button>
                    <Button
                      variant="danger"
                      onClick={() => setDialog({ kind: 'delete', user })}
                      disabledReason={isSelf ? "You can't delete your own account." : null}
                    >
                      Delete
                    </Button>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      {(dialog?.kind === 'add' || dialog?.kind === 'edit') && (
        <UserFormDialog
          user={dialog.kind === 'edit' ? dialog.user : null}
          isSelf={dialog.kind === 'edit' && dialog.user.id === me?.id}
          onCreate={async (input) => {
            await appApi.users.create(input);
            await reload();
          }}
          onUpdate={async (patch) => {
            if (dialog.kind !== 'edit') return;
            await appApi.users.update(dialog.user.id, patch);
            await reload();
          }}
          onClose={close}
        />
      )}
      {dialog?.kind === 'reset' && (
        <ResetPasswordDialog
          user={dialog.user}
          onReset={(password) => appApi.users.resetPassword(dialog.user.id, password)}
          onClose={close}
        />
      )}
      {dialog?.kind === 'delete' && (
        <ConfirmDialog
          title="Delete account"
          message={`Delete "${dialog.user.username}"? They are signed out and can't sign in again. Their saved clips stay.`}
          confirmLabel="Delete account"
          onConfirm={async () => {
            await appApi.users.remove(dialog.user.id);
            await reload();
          }}
          onClose={close}
        />
      )}
    </div>
  );
}
