import type { ShelfZone, TrackedItem } from '../domain/types';
import { apiConfig } from './config';
import type { DetectionBox, DetectionClient, StreamFrame, StreamSource } from './types';

interface SessionStartedMessage {
  type: 'session_started';
  sessionId: string;
}
interface StreamFrameMessage {
  type: 'stream_frame';
  frameIndex: number;
  timestampMs: number;
  boxes: DetectionBox[];
  items?: TrackedItem[];
}
interface ErrorMessage {
  type: 'error';
  message: string;
}
type ServerMessage = SessionStartedMessage | StreamFrameMessage | ErrorMessage;

function isServerMessage(value: unknown): value is ServerMessage {
  return (
    typeof value === 'object' &&
    value !== null &&
    'type' in value &&
    typeof (value as { type: unknown }).type === 'string'
  );
}

// One socket per client instance, opened lazily on first use — so the client
// can be constructed without connecting before the user clicks "Test connection".
export function createWsClient(): DetectionClient {
  let socket: WebSocket | null = null;
  let streamListeners: Array<(f: StreamFrame) => void> = [];
  // a stream_frame header waits here for the JPEG right behind it
  let pendingStreamFrame: StreamFrameMessage | null = null;
  let errorListeners: Array<(m: string) => void> = [];
  let statusListeners: Array<(m: string) => void> = [];
  let pendingStart: { resolve: (id: string) => void; reject: (err: Error) => void } | null = null;

  function emitError(m: string) {
    errorListeners.forEach((cb) => cb(m));
  }
  function emitStatus(m: string) {
    statusListeners.forEach((cb) => cb(m));
  }

  function handleMessage(event: MessageEvent) {
    if (event.data instanceof ArrayBuffer) {
      const header = pendingStreamFrame;
      pendingStreamFrame = null;
      if (!header) return;
      const frame = {
        frameIndex: header.frameIndex,
        timestampMs: header.timestampMs,
        boxes: header.boxes,
        items: header.items ?? [],
        image: new Blob([event.data], { type: 'image/jpeg' }),
      };
      streamListeners.forEach((cb) => cb(frame));
      return;
    }
    if (typeof event.data !== 'string') return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(event.data);
    } catch {
      return;
    }
    if (!isServerMessage(parsed)) return;
    const msg = parsed;
    if (msg.type === 'session_started') {
      emitStatus(`Session started (${msg.sessionId})`);
      pendingStart?.resolve(msg.sessionId);
      pendingStart = null;
    } else if (msg.type === 'stream_frame') {
      pendingStreamFrame = msg;
    } else if (msg.type === 'error') {
      emitError(msg.message);
      pendingStart?.reject(new Error(msg.message));
      pendingStart = null;
    }
  }

  function ensureSocket(): Promise<WebSocket> {
    if (socket && socket.readyState === WebSocket.OPEN) return Promise.resolve(socket);
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(apiConfig.wsUrl);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        emitStatus('Connected to detection server');
        resolve(ws);
      };
      ws.onerror = () => reject(new Error('WebSocket connection failed'));
      ws.onmessage = handleMessage;
      ws.onclose = () => {
        if (socket === ws) socket = null;
        emitStatus('Disconnected from detection server');
      };
      socket = ws;
    });
  }

  async function startSession(source: StreamSource): Promise<string> {
    const ws = await ensureSocket();
    return new Promise((resolve, reject) => {
      pendingStart = { resolve, reject };
      ws.send(JSON.stringify({ type: 'start_session', source }));
    });
  }

  function setShelfZones(sessionId: string, zones: ShelfZone[]) {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'set_zones', sessionId, zones }));
    }
  }

  async function endSession(sessionId: string) {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'end_session', sessionId }));
    }
  }

  function onStreamFrame(cb: (frame: StreamFrame) => void) {
    streamListeners.push(cb);
    return () => {
      streamListeners = streamListeners.filter((l) => l !== cb);
    };
  }

  function onError(cb: (message: string) => void) {
    errorListeners.push(cb);
    return () => {
      errorListeners = errorListeners.filter((l) => l !== cb);
    };
  }

  function onStatus(cb: (message: string) => void) {
    statusListeners.push(cb);
    return () => {
      statusListeners = statusListeners.filter((l) => l !== cb);
    };
  }

  function close() {
    socket?.close();
    socket = null;
  }

  return {
    startSession,
    setShelfZones,
    endSession,
    onStreamFrame,
    onError,
    onStatus,
    close,
  };
}
