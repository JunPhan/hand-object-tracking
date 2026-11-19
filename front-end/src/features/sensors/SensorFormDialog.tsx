import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Checkbox, Field, FormError, Input, Select } from '../../components/ui/Field';
import { SENSOR_TYPE_ORDER, SENSOR_TYPES } from '../../domain/sensors';
import type { Camera, NewSensor, Sensor, SensorFeed, SensorType } from '../../domain/types';
import { useSensors } from './sensorContext';

const DEVICE_INTERVAL_S = 30; // how often the ESP32 sketch sends a reading

interface SensorFormDialogProps {
  sensor: Sensor | null; // null = add a new one
  cameras: Camera[];
  onSave: (input: NewSensor) => Promise<void>;
  onClose: () => void;
}

export function SensorFormDialog({ sensor, cameras, onSave, onClose }: SensorFormDialogProps) {
  const [name, setName] = useState(sensor?.name ?? '');
  const [location, setLocation] = useState(sensor?.location ?? '');
  const [type, setType] = useState<SensorType>(sensor?.type ?? 'eas_gate');
  const [feed, setFeed] = useState<SensorFeed>(sensor?.feed ?? 'sim');
  const [cameraId, setCameraId] = useState(sensor?.cameraId ?? '');
  const [intervalText, setIntervalText] = useState(String(sensor?.intervalS ?? 2));
  const [threshold, setThreshold] = useState(sensor?.threshold !== null && sensor?.threshold !== undefined ? String(sensor.threshold) : '');
  // the low limit: empty = none (a new humidity sensor starts at 30 %)
  const [lowText, setLowText] = useState(
    sensor?.thresholdLow !== null && sensor?.thresholdLow !== undefined ? String(sensor.thresholdLow) : '',
  );
  const [enabled, setEnabled] = useState(sensor?.enabled ?? true);
  const [note, setNote] = useState(sensor?.note ?? '');
  const [errors, setErrors] = useState<{ name?: string; interval?: string; threshold?: string; low?: string }>({});
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { deviceAccess } = useSensors();
  // a saved device's token and address (asked for, not listed: every browser gets the list)
  const [access, setAccess] = useState<{ token: string; url: string | null } | null>(null);
  const [accessError, setAccessError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const savedId = sensor?.id ?? null;
  useEffect(() => {
    if (!savedId || feed !== 'external') return;
    let live = true;
    deviceAccess(savedId).then(
      (a) => live && setAccess(a),
      (e: unknown) => live && setAccessError(e instanceof Error ? e.message : 'Could not read the token.'),
    );
    return () => {
      live = false;
    };
  }, [savedId, feed, deviceAccess]);

  const info = SENSOR_TYPES[type];
  const thresholdInfo = info.threshold;
  const lowInfo = info.low;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const intervalS = Number(intervalText);
    const thresholdValue = threshold.trim() === '' ? (thresholdInfo?.fallback ?? null) : Number(threshold);
    const lowValue = !lowInfo || lowText.trim() === '' ? null : Number(lowText);
    const found = {
      low:
        lowValue === null || (Number.isFinite(lowValue) && (thresholdValue === null || lowValue < thresholdValue))
          ? undefined
          : Number.isFinite(lowValue)
            ? 'Use a value below the highest allowed one.'
            : `Use a number of ${info.unit}, or leave it empty for no low limit.`,
      name: name.trim() ? undefined : 'Give the sensor a name.',
      interval: intervalS >= 0.5 && intervalS <= 60 ? undefined : 'Use 0.5 to 60 seconds.',
      threshold:
        !thresholdInfo || (thresholdValue !== null && Number.isFinite(thresholdValue) && (type !== 'shelf_weight' || thresholdValue > 0))
          ? undefined
          : type === 'shelf_weight'
            ? 'Use a weight above 0 g.'
            : `Use a number of ${info.unit}.`,
    };
    setErrors(found);
    if (found.name || found.interval || found.threshold || found.low) return;
    setBusy(true);
    setError(null);
    try {
      await onSave({
        name,
        location,
        type,
        feed,
        cameraId: cameraId || null,
        intervalS,
        threshold: thresholdInfo ? thresholdValue : null,
        thresholdLow: lowValue,
        enabled,
        note,
      });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save the sensor.');
      setBusy(false);
    }
  };

  return (
    <Dialog title={sensor ? `Edit sensor · ${sensor.name}` : 'Add sensor'} onClose={onClose} width={600}>
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Name" error={errors.name}>
            <Input
              autoFocus
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                setErrors((p) => ({ ...p, name: undefined }));
              }}
              placeholder="e.g. Exit gate"
            />
          </Field>
          <Field label="Location">
            <Input value={location} onChange={(e) => setLocation(e.target.value)} placeholder="e.g. Front door" />
          </Field>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Type">
            <Select
              value={type}
              onChange={(e) => {
                const next = e.target.value as SensorType;
                setType(next);
                setThreshold('');
                const lowFallback = SENSOR_TYPES[next].low?.fallback;
                setLowText(lowFallback === null || lowFallback === undefined ? '' : String(lowFallback));
                setErrors((p) => ({ ...p, threshold: undefined, low: undefined }));
              }}
            >
              {SENSOR_TYPE_ORDER.map((t) => (
                <option key={t} value={t}>
                  {SENSOR_TYPES[t].label}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Readings come from">
            <Select
              value={feed}
              onChange={(e) => {
                const next = e.target.value as SensorFeed;
                setFeed(next);
                // a device reports every 30 s (firmware/esp32-lab), the simulator every 2 s: left at the
                // other's default, "offline after 3 missed readings" would flap online / offline
                if (next === 'external' && intervalText.trim() === '2') setIntervalText(String(DEVICE_INTERVAL_S));
                if (next === 'sim' && intervalText.trim() === String(DEVICE_INTERVAL_S)) setIntervalText('2');
              }}
            >
              <option value="sim">Simulated by the server (demo)</option>
              <option value="external">A real device (ESP32 over Wi-Fi)</option>
            </Select>
          </Field>
        </div>

        {feed === 'external' && (
          <div className="space-y-2 border border-line bg-console p-3 text-[11px] text-dim">
            <div>
              The device POSTs each reading as JSON <span className="text-ink">{'{"value": …}'}</span> (
              {info.kind === 'bool' ? 'true / false' : `a number in ${info.unit}`}; optional{' '}
              <span className="text-ink">battery</span> 0-100) with header{' '}
              <span className="text-ink">X-Sensor-Token</span>.
            </div>
            {!sensor ? (
              <div>Save the sensor first: its address and token show here then.</div>
            ) : accessError ? (
              <div className="text-alarm">{accessError}</div>
            ) : !access ? (
              <div>Reading the token…</div>
            ) : (
              <>
                <div>
                  Address:{' '}
                  {access.url ? (
                    <span className="break-all text-ink">{`${access.url}${sensor.id}`}</span>
                  ) : (
                    <span>
                      the server is not taking device readings: it was started with{' '}
                      <span className="text-ink">--sensor-http off</span>. Start it without that option (and let
                      Python through the Windows firewall when it asks).
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span>
                    Token: <span className="break-all text-ink">{access.token}</span>
                  </span>
                  <Button
                    type="button"
                    variant="ghost"
                    onClick={() => {
                      void navigator.clipboard?.writeText(access.token).then(() => setCopied(true));
                    }}
                  >
                    {copied ? 'Copied' : 'Copy token'}
                  </Button>
                </div>
                <div>
                  The ESP32 sketch (firmware/esp32-lab) finds the address by itself on any Wi-Fi it knows: only the
                  sensor id and the token go in its secrets.h, once.
                </div>
                <div>Keep the token like a password: whoever has it can send readings for this sensor.</div>
              </>
            )}
          </div>
        )}

        <div className="grid gap-4 sm:grid-cols-2">
          <Field
            label="Reading every (seconds)"
            error={errors.interval}
            hint={
              feed === 'sim'
                ? 'How often the simulated device reports.'
                : `As often as the device sends (the ESP32 sketch: ${DEVICE_INTERVAL_S} s). Offline after 3 missed readings.`
            }
          >
            <Input
              inputMode="decimal"
              value={intervalText}
              onChange={(e) => {
                setIntervalText(e.target.value);
                setErrors((p) => ({ ...p, interval: undefined }));
              }}
            />
          </Field>
          {thresholdInfo && (
            <Field label={`${thresholdInfo.label} (${thresholdInfo.unit})`} error={errors.threshold} hint={thresholdInfo.hint}>
              <Input
                inputMode="decimal"
                value={threshold}
                placeholder={String(thresholdInfo.fallback)}
                onChange={(e) => {
                  setThreshold(e.target.value);
                  setErrors((p) => ({ ...p, threshold: undefined }));
                }}
              />
            </Field>
          )}
        </div>
        {lowInfo && thresholdInfo && (
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="hidden sm:block" />
            <Field label={`${lowInfo.label} (${thresholdInfo.unit})`} error={errors.low} hint={lowInfo.hint}>
              <Input
                inputMode="decimal"
                value={lowText}
                placeholder="No low limit"
                onChange={(e) => {
                  setLowText(e.target.value);
                  setErrors((p) => ({ ...p, low: undefined }));
                }}
              />
            </Field>
          </div>
        )}

        <Field
          label="Record a clip on"
          hint="When the sensor triggers, this camera cuts a clip (from 3 s before)."
        >
          <Select value={cameraId} onChange={(e) => setCameraId(e.target.value)}>
            <option value="">No camera</option>
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
                {c.location ? ` · ${c.location}` : ''}
                {c.enabled ? '' : ' (off)'}
              </option>
            ))}
          </Select>
        </Field>

        <Field label="Note">
          <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. covers both exit lanes" />
        </Field>
        <Checkbox label="On: the server listens to this sensor" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} />

        <FormError message={error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" disabled={busy}>
            {busy ? 'Saving…' : sensor ? 'Save sensor' : 'Add sensor'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
