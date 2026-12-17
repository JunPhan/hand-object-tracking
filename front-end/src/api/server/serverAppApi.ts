// Cameras, clips and sensors live on the detection server. Roles are still checked
// here, against the browser-side session, before anything goes out: the
// server itself has no sign-in yet (it listens on 127.0.0.1 only).
import type { Camera, CameraTone, Clip, ClipAccess, NotifyStatus, NotifyTestResult, Sensor } from '../../domain/types';
import type { CameraListing, CamerasApi, NotifyApi, SensorListing, SensorsApi } from '../appApi';
import type { ClipStore } from '../clipStore';
import { requireSession } from '../mock/mockAppApi';
import { getServerClient } from '../serverClient';
import type { CameraHealth, SensorEvent, SensorLive, UsbDevice } from '../types';

type ServerCamera = Camera & { status: CameraHealth };

// The camera without its live status (that goes to the health map).
function toCamera(listed: ServerCamera): Camera {
  const camera: Camera & { status?: CameraHealth } = { ...listed };
  delete camera.status;
  return camera;
}

function toListing(list: ServerCamera[]): CameraListing {
  return {
    cameras: list.map(toCamera),
    health: Object.fromEntries(list.map((c) => [c.id, c.status])),
  };
}

const client = () => getServerClient();

export const serverCamerasApi: CamerasApi = {
  async list() {
    await requireSession('cameras.view');
    return toListing(await client().request<ServerCamera[]>('list_cameras'));
  },

  async create(input) {
    await requireSession('cameras.manage');
    return toCamera(await client().request<ServerCamera>('save_camera', { camera: input }));
  },

  async update(id, patch) {
    await requireSession('cameras.manage');
    return toCamera(await client().request<ServerCamera>('save_camera', { camera: { ...patch, id } }));
  },

  async remove(id) {
    await requireSession('cameras.manage');
    await client().request('delete_camera', { id });
  },

  async usbDevices() {
    await requireSession('cameras.manage');
    return client().request<UsbDevice[]>('list_usb');
  },

  async previewTone(id, tone) {
    await requireSession('cameras.manage');
    await client().request('preview_tone', { id, tone });
  },

  async autoTone(id) {
    await requireSession('cameras.manage');
    return client().request<Pick<CameraTone, 'warmth' | 'tint'>>('auto_tone', { id });
  },
};

export const serverClipStore: ClipStore = {
  async list() {
    await requireSession('clips.view');
    return client().request<Clip[]>('list_clips');
  },

  async getBlob(id) {
    const me = await requireSession('clips.view');
    try {
      return await client().requestFile('get_clip', { id, by: me.username });
    } catch (err) {
      if (err instanceof Error && /missing/i.test(err.message)) return null;
      throw err;
    }
  },

  async review(id, review) {
    const me = await requireSession('clips.review');
    return client().request<Clip>('review_clip', { id, review, reviewedBy: me.username });
  },

  async remove(id) {
    const me = await requireSession('clips.delete');
    await client().request('delete_clip', { id, by: me.username });
  },

  async removeMany(ids) {
    const me = await requireSession('clips.delete');
    return client().request<{ deleted: string[]; kept: string[] }>('delete_clips', { ids, by: me.username });
  },

  async accessLog() {
    await requireSession('clips.audit');
    return client().request<ClipAccess[]>('list_clip_access', { limit: 500 });
  },
};

type ServerSensor = Sensor & SensorLive & { topic: string };

function toSensor(listed: ServerSensor): Sensor {
  const { id, name, location, type, feed, cameraId, intervalS, threshold, enabled, note, createdAt } = listed;
  const thresholdLow = listed.thresholdLow ?? null;
  return { id, name, location, type, feed, cameraId, intervalS, threshold, thresholdLow, enabled, note, createdAt };
}

function toSensorListing(list: ServerSensor[]): SensorListing {
  return {
    sensors: list.map(toSensor),
    live: Object.fromEntries(
      list.map((s) => [s.id, { status: s.status, triggered: s.triggered, latest: s.latest, history: s.history }]),
    ),
  };
}

export const serverSensorsApi: SensorsApi = {
  async list() {
    await requireSession('sensors.view');
    return toSensorListing(await client().request<ServerSensor[]>('list_sensors'));
  },

  async create(input) {
    await requireSession('sensors.manage');
    return toSensor(await client().request<ServerSensor>('save_sensor', { sensor: input }));
  },

  async update(id, patch) {
    await requireSession('sensors.manage');
    return toSensor(await client().request<ServerSensor>('save_sensor', { sensor: { ...patch, id } }));
  },

  async remove(id) {
    await requireSession('sensors.manage');
    await client().request('delete_sensor', { id });
  },

  async trigger(id) {
    await requireSession('sensors.test');
    await client().request('trigger_sensor', { id });
  },

  async deviceAccess(id) {
    await requireSession('sensors.manage');
    return client().request<{ token: string; url: string | null }>('get_sensor_token', { id });
  },

  async events() {
    await requireSession('sensors.view');
    return client().request<SensorEvent[]>('list_sensor_events');
  },
};

// Telegram notifications (back-end/nvr/notify.py). The bot token never comes
// here: the server reads it from its own .env.
export const serverNotifyApi: NotifyApi = {
  async get() {
    await requireSession('notify.manage');
    return client().request<NotifyStatus>('get_notify');
  },

  async save(settings) {
    await requireSession('notify.manage');
    return client().request<NotifyStatus>('save_notify', { settings });
  },

  async test(recipientId) {
    await requireSession('notify.manage');
    return client().request<NotifyTestResult[]>('test_notify', { recipientId });
  },
};
