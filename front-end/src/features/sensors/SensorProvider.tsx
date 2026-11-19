import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { createAppApi } from '../../api/appApi';
import { getServerClient } from '../../api/serverClient';
import type { SensorEvent, SensorLive } from '../../api/types';
import type { NewSensor, Sensor, SensorPatch } from '../../domain/types';
import { NO_SENSOR_LIVE, SensorContext } from './sensorContext';

const appApi = createAppApi();
const HISTORY_LIMIT = 150;
const EVENT_LIMIT = 200;

function replace(sensors: Sensor[], sensor: Sensor): Sensor[] {
  return sensors.some((s) => s.id === sensor.id) ? sensors.map((s) => (s.id === sensor.id ? sensor : s)) : [...sensors, sensor];
}

export function SensorProvider({ children }: { children: ReactNode }) {
  const [sensors, setSensors] = useState<Sensor[]>([]);
  const [live, setLive] = useState<Record<string, SensorLive>>({});
  const [events, setEvents] = useState<SensorEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let active = true;
    Promise.all([appApi.sensors.list(), appApi.sensors.events()]).then(
      ([listing, recent]) => {
        if (!active) return;
        setSensors(listing.sensors);
        setLive(listing.live);
        setEvents(recent);
        setError(null);
        setLoading(false);
      },
      (err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Could not load sensors.');
        setLoading(false);
      },
    );
    return () => {
      active = false;
    };
  }, [revision]);

  useEffect(() => {
    const client = getServerClient();
    const offs = [
      client.on('sensorReading', (reading) => {
        setLive((prev) => {
          const was = prev[reading.sensorId] ?? NO_SENSOR_LIVE;
          const v = typeof reading.value === 'boolean' ? (reading.value ? 1 : 0) : reading.value;
          return {
            ...prev,
            [reading.sensorId]: {
              status: 'online',
              triggered: reading.triggered,
              latest: reading,
              history: [...was.history, [reading.ts, v] as [number, number]].slice(-HISTORY_LIMIT),
            },
          };
        });
      }),
      client.on('sensorStatus', ({ sensorId, status }) => {
        setLive((prev) => {
          const was = prev[sensorId] ?? NO_SENSOR_LIVE;
          return { ...prev, [sensorId]: { ...was, status, triggered: status === 'online' ? was.triggered : false } };
        });
      }),
      client.on('sensorEvent', (event) => setEvents((prev) => [event, ...prev].slice(0, EVENT_LIMIT))),
      client.on('sensors', () => setRevision((r) => r + 1)),
      client.on('connection', (state) => {
        if (state === 'open') setRevision((r) => r + 1);
      }),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  const create = useCallback(async (input: NewSensor) => {
    const sensor = await appApi.sensors.create(input);
    setSensors((prev) => replace(prev, sensor));
    return sensor;
  }, []);

  const update = useCallback(async (id: string, patch: SensorPatch) => {
    const sensor = await appApi.sensors.update(id, patch);
    setSensors((prev) => replace(prev, sensor));
    return sensor;
  }, []);

  const remove = useCallback(async (id: string) => {
    await appApi.sensors.remove(id);
    setSensors((prev) => prev.filter((s) => s.id !== id));
  }, []);

  const trigger = useCallback((id: string) => appApi.sensors.trigger(id), []);
  const deviceAccess = useCallback((id: string) => appApi.sensors.deviceAccess(id), []);

  const value = useMemo(
    () => ({
      sensors,
      live,
      events,
      loading,
      error,
      triggeredCount: sensors.filter((s) => live[s.id]?.triggered).length,
      create,
      update,
      remove,
      trigger,
      deviceAccess,
    }),
    [sensors, live, events, loading, error, create, update, remove, trigger, deviceAccess],
  );
  return <SensorContext.Provider value={value}>{children}</SensorContext.Provider>;
}
