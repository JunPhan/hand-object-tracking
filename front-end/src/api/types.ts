// Contract with the server, back-end/server.py: people and the items they
// pick up, followed from camera to camera frame.
import type { TrackedItem } from '../domain/types';

export type { TrackedItem };

// One person in one frame.
export interface DetectionBox {
  x1: number; // normalized 0-1, fraction of frame width
  y1: number;
  x2: number;
  y2: number;
  conf: number; // person detection confidence
  // The person's id, the same on every camera the server runs; null for a moment while the
  // server is still telling who a newly seen person is (back-end/tracking/identity.py).
  trackId: number | null;
  keypoints: [number, number, number][]; // 17 COCO keypoints: normalized x, y + confidence
}

// A camera the server opens for a test connection. cameraId: testing a saved
// camera whose URL the browser only knows with ***; the server fills in the
// saved password.
export interface StreamSource {
  kind: 'rtsp' | 'usb';
  url: string;
  cameraId?: string;
}

// One frame the server read from an IP camera, with the people in it: picture
// and overlay always belong together.
export interface StreamFrame {
  frameIndex: number;
  timestampMs: number; // server clock, when the frame was read
  boxes: DetectionBox[];
  items: TrackedItem[];
  image: Blob; // JPEG
}

// ---------------------------------------------------------------- cameras the server runs
// A camera the server watches around the clock: how it is doing right now.
export type CameraState = 'connecting' | 'live' | 'error' | 'disabled';

export interface CameraHealth {
  state: CameraState;
  error: string | null; // why it isn't live (password already hidden)
  fps: number; // frames analysed per second
  width: number | null;
  height: number | null;
  recording: boolean; // a clip is being cut
  lastFrameAt: number | null; // server clock, ms
}

export const NO_HEALTH: CameraHealth = {
  state: 'connecting',
  error: null,
  fps: 0,
  width: null,
  height: null,
  recording: false,
  lastFrameAt: null,
};

// ---------------------------------------------------------------- sensors
// One reading, from any feed, after the server decided "triggered".
// What happened to an item in one camera (server item_event), for the Monitor's log.
export interface ItemEvent {
  t: number; // server clock, seconds
  type: 'pick' | 'placed' | 'carried_out' | 'carried_in';
  item: number | null;
  no?: number | null; // the item's number today (what people read)
  person: number | null; // the person's id on every camera
  x: number | null; // 0-1 in the picture, or null
  y: number | null;
  fromCamera: string | null; // carried_in: the camera it came from
}

export interface SensorReading {
  sensorId: string;
  ts: number; // ms
  value: number | boolean;
  unit: string | null;
  battery: number | null; // 0-100
  triggered: boolean;
  alarm?: 'high' | 'low' | null; // temperature / humidity: which limit it is past
}

// waiting: no reading yet; offline: 3 intervals without one; disabled: turned off.
export type SensorStatus = 'waiting' | 'online' | 'offline' | 'disabled';

export interface SensorLive {
  status: SensorStatus;
  triggered: boolean;
  latest: SensorReading | null;
  history: [number, number][]; // [ts, value] (true/false as 1/0), oldest first
}

export interface SensorEvent {
  id: string;
  sensorId: string;
  sensorName: string;
  cameraId: string | null;
  type: string;
  kind: 'triggered' | 'cleared' | 'offline' | 'online';
  message: string;
  value: number | boolean | null;
  ts: number;
}

// A camera plugged into the server machine, as "usb:<index>" opens it.
export interface UsbDevice {
  index: number;
  name: string;
  usedBy: string | null; // name of the registered camera using it
}

// One analysed frame of a watched camera: picture and people together.
export interface CameraFrame {
  cameraId: string;
  frameIndex: number;
  timestampMs: number; // server clock
  boxes: DetectionBox[];
  items: TrackedItem[]; // items followed (picked up, and where they ended)
  image: Blob; // JPEG
}

// "Test connection": one stream the server opens on a connection of its own
// (api/wsClient.ts implements it over WebSocket).
export interface DetectionClient {
  startSession(source: StreamSource): Promise<string>;
  endSession(sessionId: string): Promise<void>;
  onStreamFrame(cb: (frame: StreamFrame) => void): () => void;
  onError(cb: (message: string) => void): () => void;
  onStatus(cb: (message: string) => void): () => void;
  close(): void;
}
