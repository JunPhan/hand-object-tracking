import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { markLegacyCamerasImported, type LegacyCamera } from '../../api/mock/legacyCameras';
import { browserCameraLabels } from '../../capture/browserCameras';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Checkbox, FormError } from '../../components/ui/Field';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import { matchUsbIndex, streamHost } from '../../domain/cameras';
import { useCameraRegistry } from './cameraRegistryContext';
import { useUsbDevices } from './useUsbDevices';

interface ImportLegacyDialogProps {
  cameras: LegacyCamera[];
  onDone: () => void; // all imported
  onClose: () => void;
}

// Copies cameras registered in this browser (earlier version) to the server:
// a webcam becomes the server's USB camera with the same name, an IP camera
// keeps its address. Names, notes, on/off and shelf zones come along; the
// old records stay in the browser untouched.
export function ImportLegacyDialog({ cameras, onDone, onClose }: ImportLegacyDialogProps) {
  const registry = useCameraRegistry();
  const { devices, error: devicesError } = useUsbDevices(true);
  const [labels, setLabels] = useState<Record<string, string>>({});
  const [include, setInclude] = useState<Record<string, boolean>>({});
  const [usbChoice, setUsbChoice] = useState<Record<string, string>>({});
  const [rowErrors, setRowErrors] = useState<Record<string, string>>({});
  const [imported, setImported] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let live = true;
    browserCameraLabels().then((found) => {
      if (live) setLabels(found);
    });
    return () => {
      live = false;
    };
  }, []);

  // The user's pick, else the server device whose name matches the old webcam's.
  const usbFor = (camera: LegacyCamera): string => {
    if (usbChoice[camera.id] !== undefined) return usbChoice[camera.id];
    const label = camera.deviceId ? labels[camera.deviceId] : undefined;
    const match = label && devices ? matchUsbIndex(label, devices) : null;
    return match === null ? '' : String(match);
  };
  const included = (camera: LegacyCamera) => include[camera.id] ?? true;
  // Without the server's list (older server, or none found), plain numbers still work.
  const usbOptions =
    devices && devices.length
      ? devices
      : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((index) => ({ index, name: `USB camera ${index}`, usedBy: null }));
  const todo = cameras.filter((c) => included(c) && !imported[c.id]);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const missing: Record<string, string> = {};
    for (const camera of todo) {
      if (camera.source === 'device' && usbFor(camera) === '') missing[camera.id] = `Pick the server's USB camera for "${camera.name}".`;
    }
    setRowErrors(missing);
    if (Object.keys(missing).length) return;

    setBusy(true);
    const errors: Record<string, string> = {};
    const done: Record<string, boolean> = { ...imported };
    for (const camera of todo) {
      try {
        const created = await registry.create({
          name: camera.name,
          location: camera.location,
          note: camera.note,
          enabled: camera.enabled,
          source: camera.source === 'rtsp' ? 'rtsp' : 'usb',
          url: camera.source === 'rtsp' ? (camera.rtspUrl ?? '') : `usb:${usbFor(camera)}`,
        });
        if (camera.zones.length) await registry.setZones(created.id, camera.zones);
        done[camera.id] = true;
      } catch (err) {
        errors[camera.id] = err instanceof Error ? err.message : 'Could not import this camera.';
      }
    }
    setImported(done);
    setRowErrors(errors);
    setBusy(false);
    if (Object.keys(errors).length === 0) {
      markLegacyCamerasImported();
      onDone();
    }
  };

  return (
    <Dialog title="Import cameras from the earlier version" onClose={onClose} width={720}>
      <form onSubmit={handleSubmit} className="space-y-4">
        <p className="text-[12px] text-dim">
          These cameras were registered in this browser. The server runs the cameras now, so they are copied to it: a
          webcam becomes the server&apos;s USB camera with the same name (the server must run on this machine), an IP
          camera keeps its address. Names, notes, on / off and shelf zones come along. The old records stay in this
          browser.
        </p>
        {devicesError && (
          <FormError message={`${devicesError} Pick the USB numbers by hand: 0 is usually the built-in webcam.`} />
        )}
        <table className={tableClass}>
          <thead>
            <tr>
              <th className={thClass} />
              <th className={thClass}>Camera</th>
              <th className={thClass}>Was</th>
              <th className={thClass}>On the server</th>
              <th className={thClass}>Zones</th>
            </tr>
          </thead>
          <tbody>
            {cameras.map((camera) => (
              <tr key={camera.id}>
                <td className={tdClass}>
                  {imported[camera.id] ? (
                    <span className="text-[11px] text-dim">done</span>
                  ) : (
                    <Checkbox
                      label=""
                      aria-label={`Import ${camera.name}`}
                      checked={included(camera)}
                      onChange={(e) => setInclude((prev) => ({ ...prev, [camera.id]: e.target.checked }))}
                    />
                  )}
                </td>
                <td className={tdClass}>
                  <div className="text-ink">{camera.name}</div>
                  {camera.location && <div className="text-[11px] text-dim">{camera.location}</div>}
                  {rowErrors[camera.id] && <div className="mt-1 text-[11px] text-alarm">{rowErrors[camera.id]}</div>}
                </td>
                <td className={`${tdClass} text-dim`}>
                  {camera.source === 'rtsp'
                    ? `IP · ${streamHost(camera.rtspUrl ?? '')}`
                    : `Webcam · ${(camera.deviceId && labels[camera.deviceId]) || 'name unknown'}`}
                </td>
                <td className={tdClass}>
                  {camera.source === 'rtsp' ? (
                    <span className="text-dim">same address</span>
                  ) : (
                    <select
                      aria-label={`USB camera for ${camera.name}`}
                      value={usbFor(camera)}
                      disabled={imported[camera.id] || (devices === null && !devicesError)}
                      onChange={(e) => setUsbChoice((prev) => ({ ...prev, [camera.id]: e.target.value }))}
                      className="w-full max-w-[260px] border border-line bg-plate px-2 py-1 text-[11px] text-ink disabled:opacity-50"
                    >
                      <option value="">{devices === null ? 'Looking for USB cameras…' : 'Pick a USB camera'}</option>
                      {(devices === null && !devicesError ? [] : usbOptions).map((d) => (
                        <option key={d.index} value={d.index}>
                          USB {d.index} · {d.name}
                          {d.usedBy ? ` (used by ${d.usedBy})` : ''}
                        </option>
                      ))}
                    </select>
                  )}
                </td>
                <td className={`${tdClass} text-dim`}>{camera.zones.length}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={onClose}>
            Not now
          </Button>
          <Button
            type="submit"
            disabled={busy}
            disabledReason={todo.length ? null : 'Tick at least one camera to import.'}
          >
            {busy ? 'Importing…' : `Import ${todo.length} camera${todo.length === 1 ? '' : 's'}`}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
