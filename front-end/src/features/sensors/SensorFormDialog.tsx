import { useState } from 'react';
import type { FormEvent } from 'react';
import { Button } from '../../components/ui/Button';
import { Dialog } from '../../components/ui/Dialog';
import { Checkbox, Field, FormError, Input, Select } from '../../components/ui/Field';
import { SENSOR_TYPE_ORDER, SENSOR_TYPES, sensorTopic } from '../../domain/sensors';
import type { Camera, NewSensor, Sensor, SensorFeed, SensorType } from '../../domain/types';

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
  const [enabled, setEnabled] = useState(sensor?.enabled ?? true);
  const [note, setNote] = useState(sensor?.note ?? '');
  const [errors, setErrors] = useState<{ name?: string; interval?: string; threshold?: string }>({});
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const info = SENSOR_TYPES[type];
  const thresholdInfo = info.threshold;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const intervalS = Number(intervalText);
    const thresholdValue = threshold.trim() === '' ? (thresholdInfo?.fallback ?? null) : Number(threshold);
    const found = {
      name: name.trim() ? undefined : 'Give the sensor a name.',
      interval: intervalS >= 0.5 && intervalS <= 60 ? undefined : 'Use 0.5 to 60 seconds.',
      threshold:
        !thresholdInfo || (thresholdValue !== null && Number.isFinite(thresholdValue) && (type !== 'shelf_weight' || thresholdValue > 0))
          ? undefined
          : type === 'shelf_weight'
            ? 'Use a weight above 0 g.'
            : 'Use a number of °C.',
    };
    setErrors(found);
    if (found.name || found.interval || found.threshold) return;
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
        enabled,
        note,
      });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save the sensor.');
      setBusy(false);
    }
  };

  const topic = sensor ? sensorTopic(sensor.id) : 'anomaly/sensors/<id, shown after saving>';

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
                setType(e.target.value as SensorType);
                setThreshold('');
                setErrors((p) => ({ ...p, threshold: undefined }));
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
            <Select value={feed} onChange={(e) => setFeed(e.target.value as SensorFeed)}>
              <option value="sim">Simulated by the server (demo)</option>
              <option value="external">A real device (MQTT / WebSocket)</option>
            </Select>
          </Field>
        </div>

        {feed === 'external' && (
          <div className="space-y-1 border border-line bg-console p-3 text-[11px] text-dim">
            <div>
              The device sends each reading to topic <span className="break-all text-ink">{topic}</span> as{' '}
              <span className="text-ink">{'{"value": …, "battery": 0-100, "ts": ms}'}</span>, value{' '}
              {info.kind === 'bool' ? 'true / false' : `a number in ${info.unit}`}.
            </div>
            <div>
              Until an MQTT broker is set up, a device or bridge can send the same payload over the server&apos;s
              WebSocket: <span className="text-ink">{'{"type": "sensor_reading", "sensorId": …, "payload": {…}}'}</span>.
            </div>
          </div>
        )}

        <div className="grid gap-4 sm:grid-cols-2">
          <Field
            label="Reading every (seconds)"
            error={errors.interval}
            hint={feed === 'sim' ? 'How often the simulated device reports.' : 'Offline after 3 missed readings.'}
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
