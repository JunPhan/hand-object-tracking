import { useCallback, useRef, useState } from 'react';
import type { CameraStatus } from './types';

// Turns pictures pushed from elsewhere (frames the server read from an IP
// camera) into a MediaStream, so the preview, overlays and clip recorder work
// exactly as they do with a webcam.
export function useCanvasFeed() {
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [status, setStatus] = useState<CameraStatus>('idle');
  const [error, setError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const liveRef = useRef(false);
  const drawingRef = useRef(false);

  const start = useCallback(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 360;
    const captured = canvas.captureStream();
    canvasRef.current = canvas;
    streamRef.current = captured;
    liveRef.current = false;
    setStream(null);
    setError(null);
    setStatus('requesting');
  }, []);

  // A frame that arrives while the previous one still decodes is dropped:
  // the picture stays current instead of falling behind.
  const push = useCallback(async (image: Blob) => {
    const canvas = canvasRef.current;
    if (!canvas || drawingRef.current) return;
    drawingRef.current = true;
    try {
      const bitmap = await createImageBitmap(image);
      if (canvasRef.current === canvas) {
        if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
          canvas.width = bitmap.width;
          canvas.height = bitmap.height;
        }
        canvas.getContext('2d')?.drawImage(bitmap, 0, 0);
        // The stream appears together with its first picture, as a webcam's
        // does: previews mount on 'live' and attach whatever stream is there.
        if (!liveRef.current) {
          liveRef.current = true;
          setStream(streamRef.current);
          setError(null); // the server kept retrying and got through
          setStatus('live');
        }
      }
      bitmap.close();
    } catch {
      // a corrupt frame: skip it
    } finally {
      drawingRef.current = false;
    }
  }, []);

  // Only before the first picture: once live, a dropped stream reconnects on
  // the server and the last picture stays up meanwhile.
  const fail = useCallback((message: string) => {
    if (liveRef.current || !canvasRef.current) return;
    setError(message);
    setStatus('error');
  }, []);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    canvasRef.current = null;
    liveRef.current = false;
    setStream(null);
    setError(null);
    setStatus('idle');
  }, []);

  return { stream, status, error, start, push, fail, stop };
}
