import { useEffect, useState } from 'react';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import type { ClipAccess } from '../../domain/types';
import { formatClipTime } from './clipFormat';
import { useClipLibrary } from './clipLibraryContext';

const ACTION_LABEL: Record<ClipAccess['action'], string> = {
  view: 'Opened',
  review: 'Reviewed',
  delete: 'Deleted',
};

const DETAIL_LABEL: Record<string, string> = {
  confirmed: 'Correct',
  false_alarm: 'Wrong',
  pending: 'Not reviewed',
};

// Who opened, reviewed or deleted which clip (Admin). The server keeps the log;
// the names are the accounts the browsers sent (the server has no sign-in yet).
export function ClipAccessDialog({ onClose }: { onClose: () => void }) {
  const [entries, setEntries] = useState<ClipAccess[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { accessLog } = useClipLibrary();

  useEffect(() => {
    let live = true;
    accessLog().then(
      (list) => live && setEntries(list),
      (err: unknown) => live && setError(err instanceof Error ? err.message : String(err)),
    );
    return () => {
      live = false;
    };
  }, [accessLog]);

  return (
    <Dialog
      title="Clip access log"
      onClose={onClose}
      width={760}
      footer={
        <Button variant="ghost" onClick={onClose}>
          Close
        </Button>
      }
    >
      <p className="mb-3 text-dim">
        Who opened, reviewed or deleted a clip, newest first (the last 500). Opening the same clip again within a
        minute is not listed twice. Names are the accounts signed in on each browser.
      </p>
      {error && (
        <p role="alert" className="text-alarm">
          The log could not be read: {error}
        </p>
      )}
      {!error && entries === null && <p className="text-dim">Loading…</p>}
      {entries && entries.length === 0 && <p className="text-dim">Nobody has opened a clip yet.</p>}
      {entries && entries.length > 0 && (
        <div className="max-h-[60vh] overflow-y-auto">
          <table className={tableClass}>
            <thead>
              <tr>
                <th className={thClass}>When</th>
                <th className={thClass}>Account</th>
                <th className={thClass}>Action</th>
                <th className={thClass}>Clip</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e, k) => (
                <tr key={`${e.at}-${k}`}>
                  <td className={tdClass}>{formatClipTime(e.at)}</td>
                  <td className={tdClass}>{e.user}</td>
                  <td className={tdClass}>
                    {ACTION_LABEL[e.action] ?? e.action}
                    {e.detail && <span className="text-dim"> · {DETAIL_LABEL[e.detail] ?? e.detail}</span>}
                  </td>
                  <td className={tdClass}>{e.clip ?? e.clipId ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Dialog>
  );
}
