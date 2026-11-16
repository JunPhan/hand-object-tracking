import { useState } from 'react';
import { Link } from 'react-router';
import type { SensorEvent } from '../../api/types';
import { Button } from '../../components/ui/Button';
import { ConfirmDialog } from '../../components/ui/ConfirmDialog';
import type { Sensor } from '../../domain/types';
import { useCan } from '../auth/authContext';
import { useCameraRegistry } from '../cameras/cameraRegistryContext';
import { SensorCard } from './components/SensorCard';
import { NO_SENSOR_LIVE, useSensors } from './sensorContext';
import { SensorFormDialog } from './SensorFormDialog';

function eventTone(event: SensorEvent): string {
  if (event.kind === 'triggered' || event.kind === 'offline') return 'text-alarm';
  if (event.kind === 'online') return 'text-ink';
  return 'text-dim';
}

function formatTime(ms: number): string {
  const d = new Date(ms);
  return `${String(d.getDate()).padStart(2, '0')}/${String(d.getMonth() + 1).padStart(2, '0')} ${d.toLocaleTimeString('en-GB', { hour12: false })}`;
}

// IoT sensors next to the cameras: live values, trends, events; admins add,
// edit, turn off and delete; operators can fire a simulated one for a demo.
export function SensorsPage() {
  const board = useSensors();
  const { cameras, connection } = useCameraRegistry();
  const canManage = useCan('sensors.manage');
  const canTest = useCan('sensors.test');
  const [editing, setEditing] = useState<Sensor | 'new' | null>(null);
  const [deleting, setDeleting] = useState<Sensor | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const cameraName = (id: string | null) => (id ? (cameras.find((c) => c.id === id)?.name ?? null) : null);
  const online = board.sensors.filter((s) => s.enabled && board.live[s.id]?.status === 'online').length;

  const run = (action: Promise<unknown>) => {
    setActionError(null);
    action.catch((err: unknown) => setActionError(err instanceof Error ? err.message : 'Something went wrong.'));
  };

  const triggerReason = (sensor: Sensor): string | null => {
    if (sensor.feed !== 'sim') return 'A real device triggers by itself; only simulated sensors can be fired from here.';
    if (!sensor.enabled) return 'The sensor is turned off.';
    return null;
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <div className="text-[10px] uppercase tracking-[0.16em] text-dim">
          Sensors · {board.sensors.length} · {online} online
          {board.triggeredCount > 0 && <span className="text-alarm"> · {board.triggeredCount} triggered</span>}
        </div>
        {canManage && (
          <Button
            onClick={() => setEditing('new')}
            disabledReason={connection === 'open' ? null : 'The detection server is not reachable, so sensors can’t be added right now.'}
          >
            Add sensor
          </Button>
        )}
      </div>

      {(board.error || actionError) && <div className="px-4 py-3 text-[12px] text-alarm">{actionError ?? board.error}</div>}

      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        <div className="min-h-0 flex-1 overflow-y-auto p-4">
          {board.loading ? (
            <div className="text-[12px] text-dim">Loading sensors…</div>
          ) : board.sensors.length === 0 ? (
            <div className="space-y-2 text-[12px] text-dim">
              <div>No sensors yet.</div>
              <div>
                Add a simulated one (an EAS gate linked to the exit camera makes a good demo), or connect a device that
                sends readings.
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {board.sensors.map((sensor) => (
                <SensorCard
                  key={sensor.id}
                  sensor={sensor}
                  live={board.live[sensor.id] ?? NO_SENSOR_LIVE}
                  cameraName={cameraName(sensor.cameraId)}
                  actions={
                    canTest || canManage ? (
                      <>
                        {canTest && (
                          <Button
                            variant="ghost"
                            onClick={() => run(board.trigger(sensor.id))}
                            disabledReason={triggerReason(sensor)}
                          >
                            Trigger now
                          </Button>
                        )}
                        {canManage && (
                          <>
                            <Button variant="ghost" onClick={() => run(board.update(sensor.id, { enabled: !sensor.enabled }))}>
                              {sensor.enabled ? 'Turn off' : 'Turn on'}
                            </Button>
                            <Button variant="ghost" onClick={() => setEditing(sensor)}>
                              Edit
                            </Button>
                            <Button variant="danger" onClick={() => setDeleting(sensor)}>
                              Delete
                            </Button>
                          </>
                        )}
                      </>
                    ) : undefined
                  }
                />
              ))}
            </div>
          )}
        </div>

        <div className="flex max-h-[40vh] w-full flex-col border-t border-line md:max-h-none md:w-[340px] md:border-l md:border-t-0">
          <div className="px-4 pt-4 text-[10px] uppercase tracking-[0.16em] text-dim">Sensor events</div>
          <div className="min-h-0 flex-1 overflow-y-auto p-4 pt-3 text-[12px]">
            {board.events.length === 0 && <div className="text-dim">—</div>}
            {board.events.map((event) => {
              const camera = event.kind === 'triggered' ? cameraName(event.cameraId) : null;
              return (
                <div key={event.id} className="border-b border-line py-1.5 last:border-b-0">
                  <div className="flex justify-between gap-2 tabular-nums text-dim">
                    <span>{formatTime(event.ts)}</span>
                    <span className="truncate text-right text-ink">{event.sensorName}</span>
                  </div>
                  <div className={eventTone(event)}>{event.message}</div>
                  {camera && event.cameraId && (
                    <Link to={`/monitor?camera=${event.cameraId}`} className="text-[11px] text-dim underline hover:text-ink">
                      {camera} records a clip
                    </Link>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {editing && (
        <SensorFormDialog
          sensor={editing === 'new' ? null : editing}
          cameras={cameras}
          onSave={async (input) => {
            if (editing === 'new') await board.create(input);
            else await board.update(editing.id, input);
          }}
          onClose={() => setEditing(null)}
        />
      )}
      {deleting && (
        <ConfirmDialog
          title="Delete sensor"
          message={`Delete "${deleting.name}"? The server stops listening to it; its past events stay in the log.`}
          confirmLabel="Delete sensor"
          onConfirm={() => board.remove(deleting.id)}
          onClose={() => setDeleting(null)}
        />
      )}
    </div>
  );
}
