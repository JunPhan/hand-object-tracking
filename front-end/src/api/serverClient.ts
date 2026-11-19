// The one long-lived connection to the server
// (back-end/server.py): cameras, clips, and the pictures of
// the cameras on screen. It reconnects by itself; what is watched is sent
// again after a reconnect. Test connections use their own socket (wsClient).
import type { Clip, TrackedItem } from '../domain/types';
import { apiConfig } from './config';
import type {
  CameraFrame,
  CameraHealth,
  DetectionBox,
  ItemEvent,
  SensorEvent,
  SensorReading,
  SensorStatus,
} from './types';

export type ConnectionState = 'connecting' | 'open' | 'closed';

interface ReplyMessage {
  type: 'reply';
  requestId: string;
  ok: boolean;
  data?: unknown;
  error?: string;
}
interface FrameHeader {
  type: 'camera_frame';
  cameraId: string;
  frameIndex: number;
  timestampMs: number;
  boxes: DetectionBox[];
  items?: TrackedItem[];
}

export type ClipEvent =
  | { kind: 'saved'; clip: Clip }
  | { kind: 'changed'; clip: Clip }
  | { kind: 'deleted'; id: string };

interface Events {
  frame: CameraFrame;
  status: { cameraId: string; status: CameraHealth };
  cameras: void;
  clip: ClipEvent;
  sensorReading: SensorReading;
  sensorStatus: { sensorId: string; status: SensorStatus };
  sensorEvent: SensorEvent;
  sensors: void;
  itemEvent: { cameraId: string; event: ItemEvent };
  connection: ConnectionState;
}

interface Pending {
  type: string;
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  wantsFile: boolean;
  timer: number;
}

const REQUEST_TIMEOUT_MS = 15000;
const CONNECT_TIMEOUT_MS = 8000;
const RETRY_MAX_MS = 10000;

function outdated(): string {
  return 'The server is an older version that does not know this request. Restart server.py so it runs the current code.';
}

function unreachable(): Error {
  return new Error(`The server is not reachable (${apiConfig.wsUrl}). Is server.py running?`);
}

export function createServerClient() {
  let socket: WebSocket | null = null;
  let state: ConnectionState = 'closed';
  let started = false;
  let retryMs = 1000;
  let requestSeq = 0;
  let watching: string[] = [];
  const pending = new Map<string, Pending>();
  // A header whose binary (JPEG or clip file) is the next message.
  let awaitingBinary: { frame: FrameHeader } | { reply: ReplyMessage } | null = null;
  // One set of callbacks per event name; on() keeps each typed for its caller.
  const listeners = new Map<keyof Events, Set<(value: never) => void>>();

  function emit<K extends keyof Events>(event: K, value: Events[K]) {
    listeners.get(event)?.forEach((cb) => (cb as (v: Events[K]) => void)(value));
  }

  function setState(next: ConnectionState) {
    state = next;
    emit('connection', next);
  }

  function settle(requestId: string, ok: boolean, value: unknown, error?: string) {
    const p = pending.get(requestId);
    if (!p) return;
    pending.delete(requestId);
    window.clearTimeout(p.timer);
    if (ok) p.resolve(value);
    else p.reject(new Error(error ?? 'The server refused the request.'));
  }

  function handleMessage(event: MessageEvent) {
    if (event.data instanceof ArrayBuffer) {
      const waiting = awaitingBinary;
      awaitingBinary = null;
      if (!waiting) return;
      if ('frame' in waiting) {
        const { cameraId, frameIndex, timestampMs, boxes, items = [] } = waiting.frame;
        emit('frame', {
          cameraId,
          frameIndex,
          timestampMs,
          boxes,
          items,
          image: new Blob([event.data], { type: 'image/jpeg' }),
        });
      } else {
        const meta = waiting.reply.data as { mimeType: string };
        settle(waiting.reply.requestId, true, new Blob([event.data], { type: meta.mimeType }));
      }
      return;
    }
    if (typeof event.data !== 'string') return;
    let msg: { type?: string; [key: string]: unknown };
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    switch (msg.type) {
      case 'reply': {
        const reply = msg as unknown as ReplyMessage;
        if (reply.ok && pending.get(reply.requestId)?.wantsFile) awaitingBinary = { reply };
        else settle(reply.requestId, reply.ok, reply.data, reply.error);
        break;
      }
      case 'camera_frame':
        awaitingBinary = { frame: msg as unknown as FrameHeader };
        break;
      case 'camera_status':
        emit('status', { cameraId: msg.cameraId as string, status: msg.status as CameraHealth });
        break;
      case 'cameras_changed':
        emit('cameras', undefined);
        break;
      case 'clip_saved':
        emit('clip', { kind: 'saved', clip: msg.clip as Clip });
        break;
      case 'clip_changed':
        emit('clip', { kind: 'changed', clip: msg.clip as Clip });
        break;
      case 'clip_deleted':
        emit('clip', { kind: 'deleted', id: msg.id as string });
        break;
      case 'sensor_reading':
        emit('sensorReading', msg.reading as SensorReading);
        break;
      case 'sensor_status':
        emit('sensorStatus', { sensorId: msg.sensorId as string, status: msg.status as SensorStatus });
        break;
      case 'sensor_event':
        emit('sensorEvent', msg.event as SensorEvent);
        break;
      case 'sensors_changed':
        emit('sensors', undefined);
        break;
      case 'item_event':
        emit('itemEvent', { cameraId: msg.cameraId as string, event: msg.event as ItemEvent });
        break;
      case 'error': {
        // A server from before this request existed answers "unknown message
        // type: <request>" instead of a reply: say so rather than time out.
        const unknown = /unknown (?:message type|request): (\w+)/.exec(String(msg.message ?? ''));
        if (!unknown) break;
        for (const [id, p] of pending) {
          if (p.type === unknown[1]) settle(id, false, null, outdated());
        }
        break;
      }
    }
  }

  function connect() {
    setState('connecting');
    const ws = new WebSocket(apiConfig.wsUrl);
    ws.binaryType = 'arraybuffer';
    socket = ws;
    ws.addEventListener('open', () => {
      retryMs = 1000;
      setState('open');
      if (watching.length) send({ type: 'watch', requestId: `w${++requestSeq}`, cameraIds: watching });
    });
    ws.addEventListener('message', handleMessage);
    ws.addEventListener('close', () => {
      if (socket !== ws) return;
      socket = null;
      awaitingBinary = null;
      for (const id of [...pending.keys()]) settle(id, false, null, 'Lost the connection to the detection server.');
      setState('closed');
      window.setTimeout(connect, retryMs);
      retryMs = Math.min(retryMs * 2, RETRY_MAX_MS);
    });
  }

  function start() {
    if (started) return;
    started = true;
    connect();
  }

  function send(payload: object) {
    socket?.send(JSON.stringify(payload));
  }

  // Resolves once the socket is open, or fails after a while.
  function whenOpen(): Promise<void> {
    start();
    if (state === 'open') return Promise.resolve();
    return new Promise((resolve, reject) => {
      const off = on('connection', (s) => {
        if (s !== 'open') return;
        off();
        window.clearTimeout(timer);
        resolve();
      });
      const timer = window.setTimeout(() => {
        off();
        reject(unreachable());
      }, CONNECT_TIMEOUT_MS);
    });
  }

  async function call<T>(type: string, payload: object, wantsFile: boolean): Promise<T> {
    await whenOpen();
    const requestId = `r${++requestSeq}`;
    return new Promise<T>((resolve, reject) => {
      const timer = window.setTimeout(
        () => settle(requestId, false, null, 'The server did not answer in time.'),
        REQUEST_TIMEOUT_MS,
      );
      pending.set(requestId, { type, resolve: resolve as (v: unknown) => void, reject, wantsFile, timer });
      send({ type, requestId, ...payload });
    });
  }

  function on<K extends keyof Events>(event: K, cb: (value: Events[K]) => void): () => void {
    let set = listeners.get(event);
    if (!set) listeners.set(event, (set = new Set()));
    const entry = cb as (value: never) => void;
    set.add(entry);
    return () => {
      set.delete(entry);
    };
  }

  return {
    start,
    get state() {
      return state;
    },
    request: <T>(type: string, payload: object = {}) => call<T>(type, payload, false),
    requestFile: (type: string, payload: object = {}) => call<Blob>(type, payload, true),
    // Which cameras' pictures this browser wants; [] = none (statuses still arrive).
    watch(cameraIds: string[]) {
      watching = [...cameraIds].sort();
      if (state === 'open') send({ type: 'watch', requestId: `w${++requestSeq}`, cameraIds: watching });
    },
    on,
  };
}

export type ServerClient = ReturnType<typeof createServerClient>;

let shared: ServerClient | null = null;

// Created on first use, so importing this module opens nothing.
export function getServerClient(): ServerClient {
  shared ??= createServerClient();
  shared.start();
  return shared;
}
