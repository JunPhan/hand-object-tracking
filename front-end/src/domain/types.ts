// Entities shared by api/ (storage, transport) and features/ (UI). Pure types
// only: no I/O, so every layer may import from here.

export type Role = 'admin' | 'operator' | 'viewer';

export interface User {
  id: string;
  username: string; // lowercase, unique
  fullName: string;
  role: Role;
  locked: boolean; // a locked account cannot sign in
  createdAt: number;
}

export interface NewUser {
  username: string;
  fullName: string;
  role: Role;
  password: string;
}

export type UserPatch = Partial<Pick<User, 'fullName' | 'role' | 'locked'>>;

// Where a camera's picture comes from; the detection server opens both itself:
//   rtsp — an IP camera (rtsp:// or an http(s) MJPEG URL);
//   usb  — a webcam plugged into the server machine ("usb:0"), for demos.
export type CameraSource = 'rtsp' | 'usb';

// A camera the server watches while it is enabled. Lives on the server
// (back-end/data/cameras.json).
export interface Camera {
  id: string;
  name: string;
  location: string;
  source: CameraSource;
  // rtsp: the address with its password as *** (the server keeps the real
  // one; sending *** back keeps it). usb: "usb:<number>".
  url: string;
  enabled: boolean; // enabled = the server runs it around the clock
  note: string;
  createdAt: number;
  tone?: CameraTone | null; // the picture's tone, set by hand (the server applies it to every frame)
}

// A camera's picture tone (back-end/nvr/tone.py), each -100..100; 0 = as the camera sends it.
export interface CameraTone {
  brightness: number;
  contrast: number;
  saturation: number;
  warmth: number; // - blue, + amber
  tint: number; // - green, + magenta
}

export type NewCamera = Pick<Camera, 'name' | 'location' | 'source' | 'url' | 'enabled' | 'note'> & {
  tone?: CameraTone | null;
};
export type CameraPatch = Partial<NewCamera>;

export type ClipReview = 'pending' | 'confirmed' | 'false_alarm';

// One line of the server's clip access log (back-end/nvr/privacy.py): who opened,
// reviewed or deleted which clip. The server has no sign-in yet, so `user` is the
// account name this browser sent; "telegram:<name>" for a review from Telegram,
// "system" for clips removed after the keeping time.
export interface ClipAccess {
  at: number; // ms
  user: string;
  action: 'view' | 'review' | 'delete';
  clipId: string | null;
  clip: string | null; // camera and start time: still readable once the clip is gone
  detail: string | null; // the review given; why the system removed it
}

// An item picked up, followed by the server (back-end/tracking/follow.py):
// held: in someone's hand now; placed: put down, where it still lies; gone:
// carried out of the picture. returned / paid / lost: only in clips saved by
// older versions.
// The number people read for an item: today's (1, 2, 3...), else its id.
export function itemNo(it: { id: number; no?: number | null }): number {
  return it.no ?? it.id;
}

export type ItemState = 'held' | 'placed' | 'returned' | 'paid' | 'gone' | 'lost';

export interface TrackedItem {
  id: number; // the same on every camera
  no?: number | null; // what people read: item 1, 2, 3... picked up today (itemLabel)
  trackId: number | null; // the person who holds / took it (null: not told yet who they are)
  state: ItemState;
  certain: boolean; // a model saw the pick (else: inferred, e.g. from a put-down)
  pickT: number; // server clock, seconds
  endT: number | null; // null while held
  path: [number, number][]; // normalized 0-1, from where it was taken; last point = the item now while held
  end: [number, number] | null; // where its way ended
  settling?: boolean; // let go a moment ago: the box still follows it, where it lies is final ~3 s after
  placeUnsure?: boolean; // put down, but nothing new lies at `end`: shown hollow, and not once its way is dropped
  // With the server's item / hand models (Hands23, YOLOE + SAM 2 + VitTrack): the item's own box
  // (now while held, or where it lies), and the detector's name for it, a guess.
  box?: [number, number, number, number] | null;
  label?: string | null;
  name?: string | null; // what it is, named from its picture once put down (CLIP, the lab's list); null: not sure
  colour?: string | null; // its main colour, a Vietnamese word ("xanh lá"); a guess
  colourNow?: string | null; // the word of its newest look (colour is the vote over its looks)
  swatch?: string | null; // "#rrggbb": the colour that look measured, to check the word by eye
  // Across cameras: carried into this picture from that camera; its way ended in that camera
  // (put down there while this one still saw it in hand).
  from?: string | null;
  endedIn?: string | null;
}

// An item whose way a clip shows; offsets from the clip's start.
export interface ClipItem {
  id: number;
  no?: number | null; // its number on the day it was picked up (older clips: none, the id shows)
  trackId: number | null;
  state: ItemState;
  certain: boolean;
  pickOffsetMs: number;
  endOffsetMs: number | null; // null: still held when the clip ended
  path: [number, number][];
  end: [number, number] | null;
  cameraId?: string; // a journey clip: the camera where its way ended (path, end are in its picture) ...
  pickCameraId?: string; // ... and the one that saw it taken
  from?: string | null;
  endedIn?: string | null;
  name?: string | null; // what it is (CLIP on its picture once put down, from 2026-11-27; older clips: the detector's guess)
  colour?: string | null; // its main colour, a Vietnamese word ("xanh lá"), a guess
}

// A journey clip shows this camera from offsetMs on (until the next part).
export interface ClipPart {
  cameraId: string;
  cameraName: string;
  offsetMs: number;
}

// One clip the server saved: an item's way (trigger "item", from a moment
// before the pick to a moment after the put-down; items moved meanwhile join
// it) or a linked sensor that fired (trigger "sensor", fixed length).
export interface Clip {
  id: string;
  cameraId: string | null;
  cameraName: string;
  label: string;
  startedAt: number; // epoch ms of the first recorded frame
  endedAt: number;
  durationMs: number;
  mimeType: string;
  sizeBytes: number;
  review: ClipReview;
  reviewedBy: string | null; // username of whoever set the review
  reviewedAt: number | null;
  trigger?: 'item' | 'sensor'; // what started the clip
  items?: ClipItem[]; // items whose way the clip shows (trigger 'item'; path drawn on the video)
  sensorName?: string | null; // a linked sensor that fired during / started it
  description?: string; // e.g. "Món 1 (người #4): lấy lúc 0:01, đặt lại lúc 0:07"
  // An item carried from one camera's picture into another's: one clip of its whole journey,
  // cut from camera to camera. cameraId / cameraName are then the first camera shown.
  cameraIds?: string[];
  parts?: ClipPart[];
}

export type NewClip = Omit<Clip, 'id' | 'review' | 'reviewedBy' | 'reviewedAt'>;

// IoT sensors the server runs next to the cameras (back-end/sensors.py).
export type SensorType = 'door' | 'motion' | 'eas_gate' | 'shelf_weight' | 'temperature' | 'humidity';
// sim: the server plays the device (demo); external: a device or MQTT bridge
// sends readings (topic anomaly/sensors/<id>, payload {value, unit?, battery?, ts?}).
export type SensorFeed = 'sim' | 'external';

export interface Sensor {
  id: string;
  name: string;
  location: string;
  type: SensorType;
  feed: SensorFeed;
  cameraId: string | null; // this camera cuts a clip when the sensor triggers
  intervalS: number; // how often a reading comes; 3 missed = offline
  threshold: number | null; // shelf_weight: g dropped; temperature: max °C; humidity: max %RH; else null
  thresholdLow: number | null; // temperature / humidity: alarm below this too (null: no low limit)
  enabled: boolean;
  note: string;
  createdAt: number;
}

export type NewSensor = Pick<
  Sensor,
  'name' | 'location' | 'type' | 'feed' | 'cameraId' | 'intervalS' | 'threshold' | 'thresholdLow' | 'enabled' | 'note'
>;
export type SensorPatch = Partial<NewSensor>;

// Telegram notifications (back-end/nvr/notify.py): what is sent, to whom.
export type NotifyKind = 'gone' | 'after_hours' | 'sensor' | 'system' | 'digest';

export interface NotifyRecipient {
  id: string;
  name: string;
  chatId: string; // a Telegram chat: a person who sent /start to the bot, or a group (starts with -)
  kinds: NotifyKind[];
  images: boolean; // pictures and clips; off = text only (nothing of people leaves the lab)
  quietFrom: string; // "HH:MM" or "": messages then arrive without a sound
  quietTo: string;
}

export interface NotifySettings {
  enabled: boolean;
  afterHours: { from: string; to: string; weekends: boolean };
  digestAt: string; // "HH:MM", "" = no digest
  offlineMinutes: number;
  diskMinGb: number;
  cooldownMinutes: number; // the same kind for the same camera / sensor at most this often
  recipients: NotifyRecipient[];
}

export interface NotifyStatus {
  settings: NotifySettings;
  tokenSet: boolean; // TELEGRAM_BOT_TOKEN found on the server
  bot: { username: string; name: string } | null;
  error: string | null; // the last problem talking to Telegram
  chats: { chatId: string; name: string; at: number }[]; // wrote to the bot lately (to add them)
  kinds: NotifyKind[];
}

export interface NotifyTestResult {
  name: string;
  ok: boolean;
  error: string | null;
}
