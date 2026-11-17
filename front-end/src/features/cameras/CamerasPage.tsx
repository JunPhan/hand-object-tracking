import { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router';
import { readLegacyCameras } from '../../api/mock/legacyCameras';
import { NO_HEALTH, type CameraHealth } from '../../api/types';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { ConfirmDialog } from '../../components/ui/ConfirmDialog';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import { describeSource, turnOnReason, unwatchableReason } from '../../domain/cameras';
import type { Camera } from '../../domain/types';
import { useCan } from '../auth/authContext';
import { useClipLibrary } from '../clips/clipLibraryContext';
import { CameraFormDialog } from './CameraFormDialog';
import { ImportLegacyDialog } from './ImportLegacyDialog';
import { useCameraRegistry } from './cameraRegistryContext';

function StatusCell({ camera, health }: { camera: Camera; health: CameraHealth }) {
  if (!camera.enabled) return <Badge tone="dim">Off</Badge>;
  if (health.state === 'live') {
    return (
      <span className="flex items-center gap-2">
        <Badge tone="ink">Live</Badge>
        <span className="text-[11px] text-dim">{health.fps.toFixed(0)} fps</span>
        {health.recording && <span className="text-[11px] text-alarm">clip</span>}
      </span>
    );
  }
  return (
    <div>
      <Badge tone={health.state === 'error' ? 'alarm' : 'dim'}>{health.state === 'error' ? 'Error' : 'Connecting'}</Badge>
      {health.error && <div className="mt-1 max-w-[260px] text-[11px] text-dim">{health.error}</div>}
    </div>
  );
}

// The cameras the server runs: add, edit, turn on / off, delete (admin);
// everyone sees whether each is live.
export function CamerasPage() {
  const registry = useCameraRegistry();
  const navigate = useNavigate();
  const canManage = useCan('cameras.manage');
  const canMonitor = useCan('monitor.view');
  const [editing, setEditing] = useState<Camera | 'new' | null>(null);
  const [deleting, setDeleting] = useState<Camera | null>(null);
  const [toggleError, setToggleError] = useState<string | null>(null);
  // Cameras an earlier version registered in this browser only.
  const [legacy, setLegacy] = useState(() => readLegacyCameras());
  const [importing, setImporting] = useState(false);
  const { clips } = useClipLibrary();

  const clipCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const clip of clips) if (clip.cameraId) counts[clip.cameraId] = (counts[clip.cameraId] ?? 0) + 1;
    return counts;
  }, [clips]);

  const toggle = (camera: Camera) => {
    setToggleError(null);
    registry
      .update(camera.id, { enabled: !camera.enabled })
      .catch((err: unknown) => setToggleError(err instanceof Error ? err.message : 'Could not change the camera.'));
  };

  const healthOf = (camera: Camera) => registry.health[camera.id] ?? NO_HEALTH;

  return (
    <div className="h-full overflow-y-auto">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <div className="text-[10px] uppercase tracking-[0.16em] text-dim">
          Cameras · {registry.cameras.length} · {registry.cameras.filter((c) => healthOf(c).state === 'live').length} live
        </div>
        {canManage && (
          <Button
            onClick={() => setEditing('new')}
            disabledReason={registry.connection === 'open' ? null : 'The detection server is not reachable, so cameras can’t be added right now.'}
          >
            Add camera
          </Button>
        )}
      </div>

      {canManage && legacy.length > 0 && (
        <div className="flex flex-wrap items-center gap-3 border-b border-line bg-plate px-4 py-3 text-[12px]">
          <span className="text-ink">
            {legacy.length} camera{legacy.length === 1 ? '' : 's'} from the earlier version{' '}
            ({legacy.map((c) => c.name).join(', ')}) {legacy.length === 1 ? 'is' : 'are'} still only in this browser.
            The server runs the cameras now, so import them to keep watching.
          </span>
          <Button
            variant="ghost"
            onClick={() => setImporting(true)}
            disabledReason={registry.connection === 'open' ? null : 'The detection server is not reachable right now.'}
          >
            Import cameras
          </Button>
        </div>
      )}

      {(registry.error || toggleError) && (
        <div className="px-4 py-3 text-[12px] text-alarm">{toggleError ?? registry.error}</div>
      )}

      {!registry.loading && !registry.error && registry.cameras.length === 0 ? (
        <div className="px-4 py-8 text-[12px] text-dim">
          {canManage
            ? 'No cameras yet. Add an IP camera (RTSP), or a USB webcam on the server for a demo.'
            : 'No cameras yet.'}
        </div>
      ) : (
        <table className={tableClass}>
          <thead>
            <tr>
              <th className={thClass}>Name</th>
              <th className={thClass}>Location</th>
              <th className={thClass}>Source</th>
              <th className={thClass}>Clips</th>
              <th className={thClass}>Status</th>
              <th className={thClass} />
            </tr>
          </thead>
          <tbody>
            {registry.cameras.map((camera) => (
              <tr key={camera.id}>
                <td className={tdClass}>
                  <div className="text-ink">{camera.name}</div>
                  {camera.note && <div className="text-[11px] text-dim">{camera.note}</div>}
                </td>
                <td className={`${tdClass} text-dim`}>{camera.location || '—'}</td>
                <td className={tdClass}>
                  <span title={camera.source === 'rtsp' ? camera.url : undefined}>{describeSource(camera)}</span>
                </td>
                <td className={tdClass}>
                  {clipCounts[camera.id] ? (
                    <Link to={`/clips?camera=${camera.id}`} className="underline hover:text-ink">
                      {clipCounts[camera.id]}
                    </Link>
                  ) : (
                    0
                  )}
                </td>
                <td className={tdClass}>
                  <StatusCell camera={camera} health={healthOf(camera)} />
                </td>
                <td className={`${tdClass} text-right`}>
                  <div className="flex justify-end gap-2">
                    {canMonitor && (
                      <Button
                        variant="ghost"
                        onClick={() => navigate(`/monitor?camera=${camera.id}`)}
                        disabledReason={unwatchableReason(camera)}
                      >
                        Monitor
                      </Button>
                    )}
                    {canManage && (
                      <>
                        <Button
                          variant="ghost"
                          onClick={() => toggle(camera)}
                          disabledReason={camera.enabled ? null : turnOnReason(registry.cameras, camera)}
                        >
                          {camera.enabled ? 'Turn off' : 'Turn on'}
                        </Button>
                        <Button variant="ghost" onClick={() => setEditing(camera)}>
                          Edit
                        </Button>
                        <Button variant="danger" onClick={() => setDeleting(camera)}>
                          Delete
                        </Button>
                      </>
                    )}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {editing && (
        <CameraFormDialog
          camera={editing === 'new' ? null : editing}
          cameras={registry.cameras}
          health={editing === 'new' ? null : healthOf(editing)}
          onSave={async (input) => {
            if (editing === 'new') await registry.create(input);
            else await registry.update(editing.id, input);
          }}
          onClose={() => setEditing(null)}
        />
      )}
      {importing && (
        <ImportLegacyDialog
          cameras={legacy}
          onDone={() => {
            setImporting(false);
            setLegacy([]);
          }}
          onClose={() => setImporting(false)}
        />
      )}
      {deleting && (
        <ConfirmDialog
          title="Delete camera"
          message={`Delete "${deleting.name}"? The server stops watching it; its saved clips stay.`}
          confirmLabel="Delete camera"
          onConfirm={() => registry.remove(deleting.id)}
          onClose={() => setDeleting(null)}
        />
      )}
    </div>
  );
}
