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
  zones: ShelfZone[]; // surface zones, drawn on the Monitor page (used with the server's --surfaces zones)
  checkoutZones: ShelfZone[]; // checkout floor: items are marked paid there
  createdAt: number;
}

export type NewCamera = Pick<Camera, 'name' | 'location' | 'source' | 'url' | 'enabled' | 'note'>;
export type CameraPatch = Partial<NewCamera>;

export type ClipReview = 'pending' | 'confirmed' | 'false_alarm';

// An item picked up, followed by the server (back-end/shopcart/cart_follow.py):
// held: in someone's hand now; placed: put down, where it still lies;
// returned: put back where it was taken from; paid: at a checkout zone; gone:
// carried out of the picture; lost: the hands showed empty with no put-down seen.
export type ItemState = 'held' | 'placed' | 'returned' | 'paid' | 'gone' | 'lost';

export interface TrackedItem {
  id: number;
  trackId: number; // the person who took it
  state: ItemState;
  certain: boolean; // a model saw the pick (else: inferred, e.g. from a put-down)
  provisional?: boolean; // followed since the hand left a zone; the surface has not judged it yet
  pickT: number; // server clock, seconds
  endT: number | null; // null while held
  path: [number, number][]; // normalized 0-1, from where it was taken; last point = the item now while held
  end: [number, number] | null; // where its way ended
  // With the server's item / hand models (Hands23, YOLOE + SAM 2 + VitTrack): the item's own box
  // (now while held, or where it lies), and the detector's name for it, a guess.
  box?: [number, number, number, number] | null;
  label?: string | null;
}

// An item whose way a clip shows; offsets from the clip's start.
export interface ClipItem {
  id: number;
  trackId: number;
  state: ItemState;
  certain: boolean;
  pickOffsetMs: number;
  endOffsetMs: number | null; // null: still held when the clip ended
  path: [number, number][];
  end: [number, number] | null;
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
}

export type NewClip = Omit<Clip, 'id' | 'review' | 'reviewedBy' | 'reviewedAt'>;

// IoT sensors the server runs next to the cameras (back-end/sf_sensors.py).
export type SensorType = 'door' | 'motion' | 'eas_gate' | 'shelf_weight' | 'temperature';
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
  threshold: number | null; // shelf_weight: g dropped; temperature: max °C; else null
  enabled: boolean;
  note: string;
  createdAt: number;
}

export type NewSensor = Pick<
  Sensor,
  'name' | 'location' | 'type' | 'feed' | 'cameraId' | 'intervalS' | 'threshold' | 'enabled' | 'note'
>;
export type SensorPatch = Partial<NewSensor>;

// A surface (or checkout) zone: polygon in normalized video-frame coordinates
// (0-1, origin top-left), so it stays put when the camera resolution changes.
export type ZonePoint = [number, number];
export type ShelfZone = ZonePoint[];
