import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { CameraHealth } from '../../api/types';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Checkbox, Field, FormError, Input, Select } from '../../components/ui/Field';
import { STREAM_URL_PATTERN, USB_INDEXES, turnOnReason, usbIndex } from '../../domain/cameras';
import type { Camera, CameraSource, CameraTone, NewCamera } from '../../domain/types';
import { itemNo } from '../../domain/types';
import { ItemTrails } from '../live-monitor/components/ItemTrails';
import { useCameraFeed, useWatchCameras } from '../live-monitor/useCameraFeed';
import { useCameraRegistry } from './cameraRegistryContext';
import { useStreamProbe } from './useStreamProbe';
import { useUsbDevices } from './useUsbDevices';

interface CameraFormDialogProps {
  camera: Camera | null; // null = add a new one
  cameras: Camera[]; // to show which USB numbers are taken
  health: CameraHealth | null; // the edited camera's live state
  onSave: (input: NewCamera) => Promise<void>;
  onClose: () => void;
}

const NO_TONE: CameraTone = { brightness: 0, contrast: 0, saturation: 0, warmth: 0, tint: 0 };

type ToneControl = { key: keyof CameraTone; label: string; low: string; high: string };

// For anyone, not a photographer: one button that fixes the colour cast (Auto colour:
// warmth and tint from the picture), and two sliders with their ends named in words.
// Tint, contrast and saturation have no slider; Reset clears them all.
const TONE_SLIDERS: ToneControl[] = [
  { key: 'brightness', label: 'Brightness', low: 'darker', high: 'brighter' },
  { key: 'warmth', label: 'Colour', low: 'bluer', high: 'warmer' },
];
const TONE_KEYS = Object.keys(NO_TONE) as (keyof CameraTone)[];

function ToneSlider({
  control: { key, label, low, high },
  tone,
  onChange,
}: {
  control: ToneControl;
  tone: CameraTone;
  onChange: (tone: CameraTone) => void;
}) {
  return (
    <label className="block text-[11px]">
      <span className="text-dim">{label}</span>
      <input
        type="range"
        min={-100}
        max={100}
        step={1}
        value={tone[key]}
        onChange={(e) => onChange({ ...tone, [key]: Number(e.target.value) })}
        onDoubleClick={() => onChange({ ...tone, [key]: 0 })}
        className="block w-full accent-amber"
        aria-label={`${label}: left ${low}, right ${high}`}
        title="Double-click: back to the middle"
      />
      <span className="flex justify-between text-[10px] text-dim">
        <span>{low}</span>
        <span>{high}</span>
      </span>
    </label>
  );
}

// The running camera's picture, live, next to the colour controls: the server
// sends it with the tone being tried applied. Held down (mouse, or Space when
// focused): the picture as the camera sends it, to compare.
function LivePicture({ cameraId, onCompare }: { cameraId: string; onCompare: ((original: boolean) => void) | null }) {
  useWatchCameras([cameraId]);
  const { canvasRef, frame } = useCameraFeed(cameraId);
  // items in hand now: hold one up to the camera and read its colour, word and measured swatch
  const held = (frame?.items ?? []).filter((it) => it.state === 'held');
  return (
    <div className="space-y-1">
      <div
        className={`relative aspect-video w-full border border-line bg-black ${onCompare ? 'cursor-pointer' : ''}`}
        tabIndex={onCompare ? 0 : undefined}
        title={onCompare ? 'Hold to see the picture as the camera sends it' : undefined}
        onPointerDown={() => onCompare?.(true)}
        onPointerUp={() => onCompare?.(false)}
        onPointerLeave={() => onCompare?.(false)}
        onKeyDown={(e) => {
          if (e.key === ' ' && onCompare) {
            e.preventDefault();
            if (!e.repeat) onCompare(true);
          }
        }}
        onKeyUp={(e) => {
          if (e.key === ' ') onCompare?.(false);
        }}
      >
        <canvas ref={canvasRef} className="block h-full w-full object-contain" />
        {frame && <ItemTrails items={held} />}
        {!frame && (
          <span className="absolute inset-0 flex items-center justify-center text-[11px] text-dim">
            Waiting for the picture…
          </span>
        )}
      </div>
      <div className="min-h-4 text-[11px]">
        {held.length === 0 ? (
          <span className="text-dim">Pick an item up in view: its colour shows here.</span>
        ) : (
          held.map((it) => (
            <div key={it.id} className="flex items-center gap-2">
              <span className="text-amber">item {itemNo(it)}</span>
              <span>{it.colour ?? 'no colour yet'}</span>
              {it.swatch && (
                <span
                  className="inline-block h-3 w-5 border border-line"
                  style={{ backgroundColor: it.swatch }}
                  title={`Measured on its newest look: ${it.swatch}${it.colourNow ? `, "${it.colourNow}"` : ''}`}
                />
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}

// The picture's tone of a running camera: the server shows each change on the
// Monitor at once (not saved till Save camera; Cancel puts the saved one back).
function TonePanel({
  camera,
  live,
  tone,
  onChange,
}: {
  camera: Camera;
  live: boolean;
  tone: CameraTone;
  onChange: (tone: CameraTone) => void;
}) {
  const registry = useCameraRegistry();
  const [autoError, setAutoError] = useState<string | null>(null);
  const [balancing, setBalancing] = useState(false);
  if (!live) {
    return (
      <div className="text-[11px] text-dim">
        Turn the camera on and wait for its picture to adjust the colours: the server shows each change live.
      </div>
    );
  }
  const changed = TONE_KEYS.some((key) => tone[key] !== 0);
  // held down: the picture as the camera sends it (let go: the tone again); nothing to compare at 0
  const compare = changed
    ? (original: boolean) => void registry.previewTone(camera.id, original ? null : tone).catch(() => undefined)
    : null;
  return (
    <div className="grid gap-3 sm:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <LivePicture cameraId={camera.id} onCompare={compare} />
      <div className="space-y-3">
        <div className="space-y-1">
          <div className="flex gap-2">
            <Button
              type="button"
              disabled={balancing}
              onClick={async () => {
                setBalancing(true);
                setAutoError(null);
                try {
                  const got = await registry.autoTone(camera.id);
                  onChange({ ...tone, ...got });
                } catch (err) {
                  setAutoError(err instanceof Error ? err.message : 'Could not balance the picture.');
                } finally {
                  setBalancing(false);
                }
              }}
            >
              {balancing ? 'Fixing…' : 'Fix colours'}
            </Button>
            <Button
              type="button"
              variant="ghost"
              onClick={() => onChange(NO_TONE)}
              disabledReason={changed ? null : 'The picture is already as the camera sends it.'}
            >
              Undo all
            </Button>
          </div>
          {autoError ? (
            <div className="text-[11px] text-alarm">{autoError}</div>
          ) : (
            <div className="text-[11px] text-dim">Works best with a white wall or paper in view.</div>
          )}
        </div>
        {TONE_SLIDERS.map((c) => (
          <ToneSlider key={c.key} control={c} tone={tone} onChange={onChange} />
        ))}
        <div className="text-[11px] text-dim">
          {changed ? 'Hold the picture to compare with the original. ' : ''}Kept when you save the camera.
        </div>
      </div>
    </div>
  );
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
  const { previewTone } = useCameraRegistry();
  const [tone, setTone] = useState<CameraTone>({
    ...NO_TONE,
    ...(camera?.tone ?? {}),
  });
  const previewed = useRef(false); // a tone shown on the running camera, not saved yet
  const toneLive = camera !== null && camera.enabled && health?.state === 'live';
  // each change shown on the running camera, a moment after the slider stops
  useEffect(() => {
    if (!camera || !toneLive) return;
    const id = window.setTimeout(() => {
      previewed.current = true;
      previewTone(camera.id, tone).catch(() => undefined);
    }, 120);
    return () => window.clearTimeout(id);
  }, [camera, toneLive, tone, previewTone]);
  const close = () => {
    if (camera && previewed.current) previewTone(camera.id, null).catch(() => undefined);
    onClose();
  };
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
      await onSave({
        name,
        location,
        source,
        url,
        enabled,
        note,
        ...(camera ? { tone } : {}),
      });
      previewed.current = false; // saved: the server keeps it
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save the camera.');
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={camera ? `Edit camera · ${camera.name}` : 'Add camera'}
      onClose={close}
      width={camera && toneLive ? 920 : 560}
    >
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
          {runningAsIs && health && <div className="text-[11px] text-dim">Live now · {health.fps.toFixed(0)} fps.</div>}
          {probe.status === 'error' && <div className="text-[11px] text-alarm">{probe.error}</div>}
        </div>

        {camera && (
          <Field label="Picture colours">
            <TonePanel camera={camera} live={toneLive} tone={tone} onChange={setTone} />
          </Field>
        )}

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
          <Button type="button" variant="ghost" onClick={close}>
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
