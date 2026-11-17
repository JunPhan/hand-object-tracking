// Pure camera rules shared by the camera page, the monitor and the API layer.
import type { Camera } from './types';

export const STREAM_URL_PATTERN = /^(rtsps?|https?):\/\/\S+$/i;

// Cameras the server runs at once: they share one GPU. Mirrors the server's
// --max-cameras (default 2); the server refuses a third either way.
export const MAX_RUNNING_CAMERAS = 2;

// Why another camera cannot be turned on now, or null when it can.
export function turnOnReason(cameras: Camera[], camera: Camera | null): string | null {
  const running = cameras.filter((c) => c.enabled && c.id !== camera?.id).length;
  if (running < MAX_RUNNING_CAMERAS) return null;
  return `At most ${MAX_RUNNING_CAMERAS} cameras run at once (they share one GPU). Turn another one off first.`;
}
export const USB_URL_PATTERN = /^usb:(\d)$/;
export const USB_INDEXES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

const CREDENTIALS = /(\/\/[^/@:]+:)([^/@]*)@/;

// rtsp://admin:secret@10.0.0.5/live -> rtsp://admin:***@10.0.0.5/live
export function redactUrl(url: string): string {
  return url.replace(CREDENTIALS, '$1***@');
}

// rtsp://admin:***@10.0.0.5:554/live -> 10.0.0.5:554, for lists that only
// need to tell cameras apart.
export function streamHost(url: string): string {
  try {
    return new URL(url).host || redactUrl(url);
  } catch {
    return redactUrl(url);
  }
}

export function usbIndex(camera: Pick<Camera, 'url'>): number | null {
  const m = USB_URL_PATTERN.exec(camera.url);
  return m ? Number(m[1]) : null;
}

// "IP · 10.0.0.5:554" or "USB 0 (server)"
export function describeSource(camera: Pick<Camera, 'source' | 'url'>): string {
  if (camera.source === 'usb') return `USB ${usbIndex(camera) ?? '?'} on the server`;
  return `IP · ${streamHost(camera.url)}`;
}

// Browser labels carry a USB id the server's device names don't:
// "USB2.0 HD UVC WebCam (2b7e:b685)" and "USB2.0 HD UVC WebCam" are one camera.
function deviceKey(name: string): string {
  return name
    .replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)\s*$/i, '')
    .trim()
    .toLowerCase();
}

// The server's USB number for a webcam known by its browser label; null if no name matches.
export function matchUsbIndex(label: string, devices: { index: number; name: string }[]): number | null {
  const key = deviceKey(label);
  if (!key) return null;
  return devices.find((d) => deviceKey(d.name) === key)?.index ?? null;
}

// What stops a camera from being monitored, in words for the user; null if nothing.
export function unwatchableReason(camera: Camera): string | null {
  if (!camera.enabled) return `"${camera.name}" is turned off. Turn it on on the Cameras page.`;
  return null;
}

export function isWatchable(camera: Camera): boolean {
  return unwatchableReason(camera) === null;
}
