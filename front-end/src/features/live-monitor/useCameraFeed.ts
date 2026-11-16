import { useEffect, useRef, useState } from 'react';
import { getServerClient } from '../../api/serverClient';
import type { DetectionBox, TrackedItem } from '../../api/types';

// The cameras whose pictures this page shows; none once it closes.
export function useWatchCameras(cameraIds: string[]) {
  const key = [...cameraIds].sort().join(',');
  useEffect(() => {
    const client = getServerClient();
    client.watch(key ? key.split(',') : []);
    return () => client.watch([]);
  }, [key]);
}

export interface FeedFrame {
  boxes: DetectionBox[];
  items: TrackedItem[]; // items on the move and where they were put down
  width: number;
  height: number;
  timestampMs: number; // server clock
}

// One camera's pictures, drawn straight onto a canvas: only the tiles on
// screen ask for them (the page says which through serverClient.watch). A
// picture that arrives while the previous one still decodes is dropped, so
// the tile stays current instead of falling behind.
export function useCameraFeed(cameraId: string) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [frame, setFrame] = useState<FeedFrame | null>(null);

  useEffect(() => {
    let active = true;
    let drawing = false;
    const off = getServerClient().on('frame', (f) => {
      if (f.cameraId !== cameraId || drawing) return;
      drawing = true;
      createImageBitmap(f.image)
        .then((bitmap) => {
          const canvas = canvasRef.current;
          if (active && canvas) {
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
            }
            canvas.getContext('2d')?.drawImage(bitmap, 0, 0);
            setFrame({ boxes: f.boxes, items: f.items, width: bitmap.width, height: bitmap.height, timestampMs: f.timestampMs });
          }
          bitmap.close();
        })
        .catch(() => {}) // a corrupt picture: skip it
        .finally(() => {
          drawing = false;
        });
    });
    return () => {
      active = false;
      off();
    };
  }, [cameraId]);

  return { canvasRef, frame };
}
