import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { createAppApi } from '../../api/appApi';
import { getServerClient, type ConnectionState } from '../../api/serverClient';
import type { CameraHealth } from '../../api/types';
import type { Camera, CameraPatch, NewCamera, ShelfZone } from '../../domain/types';
import { CameraRegistryContext } from './cameraRegistryContext';

const appApi = createAppApi();

function replace(cameras: Camera[], camera: Camera): Camera[] {
  return cameras.some((c) => c.id === camera.id)
    ? cameras.map((c) => (c.id === camera.id ? camera : c))
    : [...cameras, camera];
}

export function CameraRegistryProvider({ children }: { children: ReactNode }) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [health, setHealth] = useState<Record<string, CameraHealth>>({});
  const [connection, setConnection] = useState<ConnectionState>(() => getServerClient().state);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // Bumped whenever the list may have changed elsewhere (another browser, a reconnect).
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let active = true;
    appApi.cameras.list().then(
      (listing) => {
        if (!active) return;
        setCameras(listing.cameras);
        setHealth(listing.health);
        setError(null);
        setLoading(false);
      },
      (err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Could not load cameras.');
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
      client.on('cameras', () => setRevision((r) => r + 1)),
      client.on('status', ({ cameraId, status }) => setHealth((prev) => ({ ...prev, [cameraId]: status }))),
      client.on('connection', (state) => {
        setConnection(state);
        if (state === 'open') setRevision((r) => r + 1);
      }),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  const create = useCallback(async (input: NewCamera) => {
    const camera = await appApi.cameras.create(input);
    setCameras((prev) => replace(prev, camera));
    return camera;
  }, []);

  const update = useCallback(async (id: string, patch: CameraPatch) => {
    const camera = await appApi.cameras.update(id, patch);
    setCameras((prev) => replace(prev, camera));
    return camera;
  }, []);

  const remove = useCallback(async (id: string) => {
    await appApi.cameras.remove(id);
    setCameras((prev) => prev.filter((c) => c.id !== id));
  }, []);

  const setZones = useCallback(async (id: string, zones: ShelfZone[], checkout?: ShelfZone[]) => {
    const camera = await appApi.cameras.setZones(id, zones, checkout);
    setCameras((prev) => replace(prev, camera));
    return camera;
  }, []);

  const value = useMemo(
    () => ({ cameras, health, connection, loading, error, create, update, remove, setZones }),
    [cameras, health, connection, loading, error, create, update, remove, setZones],
  );
  return <CameraRegistryContext.Provider value={value}>{children}</CameraRegistryContext.Provider>;
}
