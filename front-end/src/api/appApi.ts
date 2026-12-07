// App data behind one interface, so the UI never cares where it lives:
//   auth, users   browser-storage mock (mock/mockAppApi.ts) until the server
//                 checks accounts;
//   cameras, clips, sensors
//                 the detection server (server/serverAppApi.ts), which runs
//                 the cameras and sensors and stores the clips.
import type { CameraHealth, SensorEvent, SensorLive, UsbDevice } from './types';
import type {
  Camera,
  CameraPatch,
  CameraTone,
  NewCamera,
  NewSensor,
  NewUser,
  NotifySettings,
  NotifyStatus,
  NotifyTestResult,
  Sensor,
  SensorPatch,
  User,
  UserPatch,
} from '../domain/types';
import type { ClipStore } from './clipStore';
import { mockAppApi } from './mock/mockAppApi';
import { serverCamerasApi, serverClipStore, serverNotifyApi, serverSensorsApi } from './server/serverAppApi';

export interface AuthApi {
  // The session token is kept by the API layer (localStorage now, sent as
  // Authorization: Bearer later), so callers only see users.
  login(username: string, password: string): Promise<User>;
  current(): Promise<User | null>; // restores the stored session, if still valid
  logout(): Promise<void>;
  changePassword(oldPassword: string, newPassword: string): Promise<void>;
}

export interface UsersApi {
  list(): Promise<User[]>;
  create(user: NewUser): Promise<User>;
  update(id: string, patch: UserPatch): Promise<User>;
  resetPassword(id: string, newPassword: string): Promise<void>;
  remove(id: string): Promise<void>;
}

export interface CameraListing {
  cameras: Camera[];
  health: Record<string, CameraHealth>;
}

export interface CamerasApi {
  list(): Promise<CameraListing>;
  create(camera: NewCamera): Promise<Camera>;
  update(id: string, patch: CameraPatch): Promise<Camera>; // fields left out stay as they are
  remove(id: string): Promise<void>; // its clips stay
  usbDevices(): Promise<UsbDevice[]>; // cameras plugged into the server machine
  // the picture's tone on the running camera, not saved (null: back to the saved one)
  previewTone(id: string, tone: CameraTone | null): Promise<void>;
  autoTone(id: string): Promise<Pick<CameraTone, 'warmth' | 'tint'>>; // white balance from its picture
}

export interface SensorListing {
  sensors: Sensor[];
  live: Record<string, SensorLive>;
}

export interface SensorsApi {
  list(): Promise<SensorListing>;
  create(sensor: NewSensor): Promise<Sensor>;
  update(id: string, patch: SensorPatch): Promise<Sensor>; // fields left out stay as they are
  remove(id: string): Promise<void>;
  trigger(id: string): Promise<void>; // simulated sensors: trigger for a few seconds
  // what a real device needs: its token, and the address it POSTs to (null while
  // the server runs with --sensor-http off)
  deviceAccess(id: string): Promise<{ token: string; url: string | null }>;
  events(): Promise<SensorEvent[]>; // newest first
}

export interface NotifyApi {
  get(): Promise<NotifyStatus>;
  save(settings: NotifySettings): Promise<NotifyStatus>;
  test(recipientId?: string): Promise<NotifyTestResult[]>; // a test message (one recipient, or all)
}

export interface AppApi {
  auth: AuthApi;
  users: UsersApi;
  cameras: CamerasApi;
  clips: ClipStore;
  sensors: SensorsApi;
  notify: NotifyApi;
}

const appApi: AppApi = {
  auth: mockAppApi.auth,
  users: mockAppApi.users,
  cameras: serverCamerasApi,
  clips: serverClipStore,
  sensors: serverSensorsApi,
  notify: serverNotifyApi,
};

export function createAppApi(): AppApi {
  return appApi;
}
