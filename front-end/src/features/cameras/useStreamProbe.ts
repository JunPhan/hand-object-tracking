import { useCallback, useEffect, useRef, useState } from 'react';
import type { DetectionClient, StreamSource } from '../../api/types';
import { createWsClient } from '../../api/wsClient';
import { useCanvasFeed } from '../../capture/useCanvasFeed';

interface Probe {
  client: DetectionClient;
  sessionId: string | null;
  unsubscribe: Array<() => void>;
}

function closeProbe(probe: Probe) {
  probe.unsubscribe.forEach((off) => off());
  if (probe.sessionId) void probe.client.endSession(probe.sessionId);
  probe.client.close();
}

// "Test connection": the detection server opens the camera (RTSP, or USB on
// the server) exactly as it will for monitoring, on a connection of its own,
// so the running cameras are not disturbed.
export function useStreamProbe() {
  const feed = useCanvasFeed();
  const { start: startFeed, push, fail, stop: stopFeed } = feed;
  const [people, setPeople] = useState<number | null>(null);
  const probeRef = useRef<Probe | null>(null);

  const stop = useCallback(() => {
    if (probeRef.current) closeProbe(probeRef.current);
    probeRef.current = null;
    stopFeed();
    setPeople(null);
  }, [stopFeed]);

  const start = useCallback(
    async (source: StreamSource) => {
      stop();
      const probe: Probe = { client: createWsClient(), sessionId: null, unsubscribe: [] };
      probeRef.current = probe;
      startFeed();
      probe.unsubscribe.push(
        probe.client.onStreamFrame((frame) => {
          void push(frame.image);
          setPeople(frame.boxes.length);
        }),
        probe.client.onError(fail),
      );
      try {
        const sessionId = await probe.client.startSession(source);
        if (probeRef.current === probe) probe.sessionId = sessionId;
        else void probe.client.endSession(sessionId); // stopped meanwhile
      } catch (err) {
        if (probeRef.current === probe) fail(err instanceof Error ? err.message : 'Could not reach the detection server.');
      }
    },
    [fail, push, startFeed, stop],
  );

  // closing the dialog ends the test session
  useEffect(
    () => () => {
      if (probeRef.current) closeProbe(probeRef.current);
      probeRef.current = null;
    },
    [],
  );

  return { stream: feed.stream, status: feed.status, error: feed.error, people, start, stop };
}
