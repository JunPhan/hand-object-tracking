import type { ReactNode, RefObject } from 'react';
import type { CameraHealth } from '../../../api/types';
import type { Camera } from '../../../domain/types';
import type { OverlayPrefs } from '../overlayPrefs';
import { DEFAULT_OVERLAY } from '../overlayPrefs';
import type { FeedFrame } from '../useCameraFeed';
import { ItemTrails } from './ItemTrails';
import { PeopleOverlay } from './PeopleOverlay';

interface CameraTileProps {
  camera: Camera;
  health: CameraHealth;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  frame: FeedFrame | null;
  overlay?: OverlayPrefs; // which layers to draw over the picture
  onOpen?: () => void; // grid: open this camera large
}

function formatClock(ms: number): string {
  return new Date(ms).toLocaleTimeString('en-GB', { hour12: false });
}

function Notice({ tone, children }: { tone: 'dim' | 'alarm'; children: ReactNode }) {
  return (
    <div className="absolute inset-0 flex items-center justify-center p-6 text-center">
      <span className={`max-w-[320px] text-[12px] ${tone === 'alarm' ? 'text-alarm' : 'text-dim'}`}>{children}</span>
    </div>
  );
}

// One camera as an NVR tile: picture, people, the items they picked up and an OSD with its name, the frame's own time, state, fps and clip recording.
export function CameraTile({
  camera,
  health,
  canvasRef,
  frame,
  overlay = DEFAULT_OVERLAY,
  onOpen,
}: CameraTileProps) {
  const live = health.state === 'live';
  // A camera gone quiet (no picture, or its stream dropped and the server is
  // retrying) keeps its last picture, dimmed under the notice, instead of a
  // black tile; overlays only on a live picture.
  const stale = camera.enabled && health.state !== 'live' && health.state !== 'disabled' && frame !== null;
  const showPicture = live && frame !== null;
  const lagging = live && health.error; // live, but the server says why the picture lags
  // The stage takes the picture's own aspect ratio (container query units),
  // so overlays in 0-1 frame coordinates land exactly on the picture.
  const ratio = frame ? frame.width / frame.height : health.width && health.height ? health.width / health.height : 16 / 9;
  const stateDot = live ? 'bg-amber' : health.state === 'error' ? 'bg-alarm' : 'bg-dim';
  const stateText = !camera.enabled
    ? 'Off'
    : live
      ? `Live · ${health.fps.toFixed(0)} fps`
      : health.state === 'error'
        ? 'Error'
        : 'Connecting';
  const held = frame && live ? frame.items.filter((it) => it.state === 'held').length : 0;

  const Wrapper = onOpen ? 'button' : 'div';
  return (
    <Wrapper
      type={onOpen ? 'button' : undefined}
      onClick={onOpen}
      aria-label={onOpen ? `Open ${camera.name}` : undefined}
      className={`relative block h-full w-full overflow-hidden border border-line bg-black text-left ${onOpen ? 'cursor-pointer focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink' : ''} ${
        camera.enabled ? '' : 'opacity-60'
      }`}
      style={{ containerType: 'size' }}
    >
      <div className="absolute inset-0 flex items-center justify-center">
        <div
          className="relative"
          style={{
            width: `min(100cqw, calc(100cqh * ${ratio}))`,
            height: `min(100cqh, calc(100cqw / ${ratio}))`,
          }}
        >
          <canvas
            ref={canvasRef}
            className={`h-full w-full ${showPicture ? '' : stale ? 'opacity-30' : 'invisible'}`}
          />
          {showPicture && overlay.people !== 'off' && (
            <PeopleOverlay boxes={frame.boxes} skeleton={overlay.people === 'skeleton'} />
          )}
          {showPicture && overlay.paths !== 'off' && (
            <ItemTrails
              items={overlay.paths === 'moving' ? frame.items.filter((it) => it.state === 'held') : frame.items}
              idOnly={overlay.labels === 'id'}
            />
          )}
        </div>
      </div>

      {!camera.enabled ? (
        <Notice tone="dim">Turned off. An admin can turn it on on the Cameras page.</Notice>
      ) : health.state === 'error' ? (
        <Notice tone="alarm">{health.error ?? 'Camera error.'} The server keeps retrying.</Notice>
      ) : !live ? (
        <Notice tone="dim">{health.error ?? 'Connecting to the camera…'}</Notice>
      ) : !frame ? (
        <Notice tone="dim">Waiting for the picture…</Notice>
      ) : lagging ? (
        <div className="pointer-events-none absolute inset-x-2 top-7 flex justify-center">
          <span className="border border-line bg-console/80 px-2 py-1 text-[11px] text-ink">{health.error}</span>
        </div>
      ) : null}

      <div className="pointer-events-none absolute inset-0 bg-[repeating-linear-gradient(0deg,rgba(255,255,255,0.06)_0px,rgba(255,255,255,0.06)_1px,transparent_1px,transparent_2px)] opacity-[0.03]" />
      <div className="pointer-events-none absolute inset-0 p-2 text-[11px] tracking-[0.06em] text-ink [text-shadow:0_1px_2px_rgba(0,0,0,0.9)]">
        <div className="flex justify-between gap-2">
          <span className="truncate uppercase">
            {camera.name}
            {camera.location ? ` · ${camera.location}` : ''}
          </span>
          <span className="tabular-nums">{frame && live ? formatClock(frame.timestampMs) : '--:--:--'}</span>
        </div>
        <div className="absolute bottom-2 left-2 flex items-center gap-1">
          <span
            className={`inline-block h-1.5 w-1.5 rounded-full ${stateDot} ${live ? 'animate-pulse motion-reduce:animate-none' : ''}`}
          />
          <span className="uppercase">{stateText}</span>
          {health.recording && <span className="text-alarm">· CLIP</span>}
        </div>
        <div className="absolute bottom-2 right-2 tabular-nums">
          {held > 0 && <span className="text-amber">{held} held</span>}
          {frame && live && <span className="ml-2 text-dim">{`${frame.width}×${frame.height}`}</span>}
        </div>
      </div>
    </Wrapper>
  );
}
