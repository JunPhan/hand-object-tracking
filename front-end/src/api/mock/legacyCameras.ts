// Cameras registered before the server ran them lived in this browser:
// localStorage "anomaly.cameras" (a webcam by browser deviceId, or an RTSP
// URL). Only read here: importing copies them to the server and leaves the
// originals where they are. (Their shelf zones, "anomaly.shelfZones", are no
// longer used.)
import { readJson, writeJson } from './localDb';

const CAMERAS_KEY = 'anomaly.cameras';
const IMPORTED_KEY = 'anomaly.legacyCamerasImported';

interface StoredLegacyCamera {
  id: string;
  name: string;
  location?: string;
  note?: string;
  enabled?: boolean;
  source?: 'device' | 'rtsp';
  deviceId?: string | null;
  rtspUrl?: string | null;
}

export interface LegacyCamera {
  id: string;
  name: string;
  location: string;
  note: string;
  enabled: boolean;
  source: 'device' | 'rtsp';
  deviceId: string | null; // browser webcam id
  rtspUrl: string | null; // full URL, password included (it never left this browser)
}

// Old-format cameras still waiting to be imported; [] once imported.
export function readLegacyCameras(): LegacyCamera[] {
  if (readJson<boolean>(IMPORTED_KEY, false)) return [];
  const stored = readJson<StoredLegacyCamera[]>(CAMERAS_KEY, []);
  if (!Array.isArray(stored)) return [];
  return stored
    .filter((c) => c && typeof c.name === 'string')
    .map((c) => {
      const source = c.source ?? 'device';
      const deviceId = c.deviceId ?? null;
      return {
        id: c.id,
        name: c.name,
        location: c.location ?? '',
        note: c.note ?? '',
        enabled: c.enabled ?? true,
        source,
        deviceId,
        rtspUrl: c.rtspUrl ?? null,
      };
    });
}

// Hides the import offer; the old records themselves stay.
export function markLegacyCamerasImported() {
  writeJson(IMPORTED_KEY, true);
}
