import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { CameraHealth } from '../../api/types';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Checkbox, Field, FormError, Input, Select } from '../../components/ui/Field';
import { STREAM_URL_PATTERN, USB_INDEXES, turnOnReason, usbIndex } from '../../domain/cameras';
import type { Camera, CameraSource, NewCamera } from '../../domain/types';
import { useStreamProbe } from './useStreamProbe';
import { useUsbDevices } from './useUsbDevices';

interface CameraFormDialogProps {
  camera: Camera | null; // null = add a new one
  cameras: Camera[]; // to show which USB numbers are taken
  health: CameraHealth | null; // the edited camera's live state
  onSave: (input: NewCamera) => Promise<void>;
  onClose: () => void;
}

function PreviewVideo({ stream }: { stream: MediaStream | null }) {
  const ref = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.srcObject = stream;
  }, [stream]);
  return <video ref={ref} autoPlay muted playsInline className="block aspect-video w-full bg-black object-contain" />;
}

export function CameraFormDialog({ camera, cameras, health, onSave, onClose }: CameraFormDialogProps) {
  const [name, setName] = useState(camera?.name ?? '');
  const [location, setLocation] = useState(camera?.location ?? '');
  const [source, setSource] = useState<CameraSource>(camera?.source ?? 'rtsp');
  // The server sends a saved password as ***; leaving *** keeps it.
  const [streamUrl, setStreamUrl] = useState(camera?.source === 'rtsp' ? camera.url : '');
  const [usb, setUsb] = useState(String(camera?.source === 'usb' ? (usbIndex(camera) ?? 0) : 0));
  // a new camera starts on, unless the server already runs as many as it may
  const onReason = turnOnReason(cameras, camera);
  const [enabled, setEnabled] = useState(camera?.enabled ?? onReason === null);
  const [note, setNote] = useState(camera?.note ?? '');
  const [error, setError] = useState<string | null>(null);
  const [nameError, setNameError] = useState<string | null>(null);
  const [urlError, setUrlError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const probe = useStreamProbe();
  const usbList = useUsbDevices(source === 'usb');
  // The server's own list with names; plain numbers if it can't list them.
  const usbOptions =
    usbList.devices && usbList.devices.length
      ? usbList.devices.map((d) => ({ index: d.index, name: d.name }))
      : USB_INDEXES.map((index) => ({ index, name: `USB camera ${index}` }));

  const url = source === 'rtsp' ? streamUrl.trim() : `usb:${usb}`;
  const urlLooksValid = source === 'usb' || STREAM_URL_PATTERN.test(url);
  const usbOwner = (index: number) =>
    cameras.find((c) => c.id !== camera?.id && c.source === 'usb' && usbIndex(c) === index);
  // Testing the camera the server is already running would fight it for the device.
  const runningAsIs =
    camera !== null && camera.enabled && camera.source === source && camera.url === url && health?.state === 'live';

  const resetProbe = () => {
    if (probe.status !== 'idle') probe.stop();
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    // Say what is missing instead of greying the button out.
    const missingName = name.trim() ? null : 'Give the camera a name.';
    const badUrl = urlLooksValid ? null : 'The address must start with rtsp://, rtsps://, http:// or https://.';
    setNameError(missingName);
    setUrlError(badUrl);
    if (missingName || badUrl) {
      document.getElementById(missingName ? 'camera-name' : 'camera-url')?.focus();
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onSave({ name, location, source, url, enabled, note });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save the camera.');
      setBusy(false);
    }
  };

  return (
    <Dialog title={camera ? `Edit camera · ${camera.name}` : 'Add camera'} onClose={onClose} width={560}>
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Name" error={nameError}>
            <Input
              id="camera-name"
              autoFocus
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                setNameError(null);
              }}
              placeholder="e.g. Lab bench"
              aria-invalid={nameError !== null}
            />
          </Field>
          <Field label="Location">
            <Input value={location} onChange={(e) => setLocation(e.target.value)} placeholder="e.g. Ground floor" />
          </Field>
        </div>

        <Field label="Source">
          <Select
            value={source}
            onChange={(e) => {
              setSource(e.target.value as CameraSource);
              setUrlError(null);
              resetProbe();
            }}
          >
            <option value="rtsp">IP camera (RTSP or HTTP stream)</option>
            <option value="usb">USB webcam on the server machine (demo)</option>
          </Select>
        </Field>

        {source === 'rtsp' ? (
          <Field
            label="Stream address"
            error={urlError}
            hint={
              camera?.source === 'rtsp'
                ? 'Leave *** in place to keep the saved password.'
                : 'From the camera’s manual or web page, e.g. rtsp://user:password@192.168.1.64:554/Streaming/Channels/102 (a sub-stream is enough). The detection server connects to it, so it must be reachable from that machine.'
            }
          >
            <Input
              id="camera-url"
              value={streamUrl}
              onChange={(e) => {
                setStreamUrl(e.target.value);
                setUrlError(null);
                resetProbe();
              }}
              placeholder="e.g. rtsp://user:password@192.168.1.64:554/stream1"
              autoComplete="off"
              spellCheck={false}
            />
          </Field>
        ) : (
          <Field
            label="USB camera"
            hint={
              usbList.error
                ? `${usbList.error} Pick the number by hand: 0 is usually the built-in webcam.`
                : usbList.devices === null
                ? 'Asking the server which cameras are plugged in…'
                : usbList.devices.length === 0
                  ? 'The server sees no cameras on its machine (a phone used as a Windows virtual camera counts too).'
                  : 'Cameras plugged into the server machine, including virtual cameras. The server opens it, not this browser.'
            }
          >
            <Select
              value={usb}
              onChange={(e) => {
                setUsb(e.target.value);
                resetProbe();
              }}
            >
              {usbOptions.map(({ index, name: deviceName }) => {
                const owner = usbOwner(index);
                return (
                  <option key={index} value={index} disabled={owner !== undefined}>
                    USB {index} · {deviceName}
                    {owner ? ` (used by ${owner.name})` : ''}
                  </option>
                );
              })}
            </Select>
          </Field>
        )}

        <div className="space-y-2">
          {probe.status === 'live' ? (
            <>
              <PreviewVideo stream={probe.stream} />
              <div className="flex items-center justify-between gap-2">
                <Button type="button" variant="ghost" onClick={probe.stop}>
                  Stop test
                </Button>
                <span className="text-[11px] text-dim">
                  Connected · {probe.people ?? 0} {probe.people === 1 ? 'person' : 'people'} in view
                </span>
              </div>
            </>
          ) : (
            <Button
              type="button"
              variant="ghost"
              onClick={() => void probe.start({ kind: source, url, cameraId: camera?.id })}
              disabled={probe.status === 'requesting'}
              disabledReason={
                runningAsIs
                  ? 'The server is running this camera right now: its picture is on the Monitor page.'
                  : urlLooksValid
                    ? null
                    : 'Enter the stream address first: it starts with rtsp://, rtsps://, http:// or https://.'
              }
            >
              {probe.status === 'requesting' ? 'Connecting…' : 'Test connection'}
            </Button>
          )}
          {runningAsIs && health && (
            <div className="text-[11px] text-dim">Live now · {health.fps.toFixed(0)} fps.</div>
          )}
          {probe.status === 'error' && <div className="text-[11px] text-alarm">{probe.error}</div>}
        </div>

        <Field label="Note">
          <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. faces the snack aisle" />
        </Field>
        <Checkbox
          label="On: the server watches this camera around the clock"
          checked={enabled}
          onChange={(e) => setEnabled(e.target.checked)}
        />
        {onReason && !camera?.enabled && (
          <div className="-mt-2 text-[11px] text-dim">
            {enabled ? `${onReason} Saving it on will be refused.` : `${onReason} It is saved off for now.`}
          </div>
        )}

        <FormError message={error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" disabled={busy}>
            {busy ? 'Saving…' : camera ? 'Save camera' : 'Add camera'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
