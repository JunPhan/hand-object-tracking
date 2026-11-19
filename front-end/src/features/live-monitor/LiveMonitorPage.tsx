import { useEffect, useState } from 'react';
import type { DragEvent, KeyboardEvent, ReactNode } from 'react';
import { Link, useSearchParams } from 'react-router';
import { NO_HEALTH } from '../../api/types';
import { Button } from '../../components/ui/Button';
import type { Camera, Clip } from '../../domain/types';
import { useCan } from '../auth/authContext';
import { useCameraRegistry } from '../cameras/cameraRegistryContext';
import { useClipLibrary } from '../clips/clipLibraryContext';
import { clipShowsCamera } from '../clips/clipFilters';
import { NO_SENSOR_LIVE, useSensors } from '../sensors/sensorContext';
import { formatSensorValue } from '../../domain/sensors';
import { CameraTile } from './components/CameraTile';
import { ClipList } from './components/ClipList';
import { ClipPlayerDialog } from './components/ClipPlayerDialog';
import { EventLog } from './components/EventLog';
import { OverlayToolbar } from './components/OverlayToolbar';
import { StatusBar } from './components/StatusBar';
import type { ClimateReading } from './components/StatusBar';
import type { OverlayPrefs } from './overlayPrefs';
import { useOverlayPrefs } from './overlayPrefs';
import { useCameraFeed, useWatchCameras } from './useCameraFeed';
import { NO_LIVE, useWall } from './wallContext';
import { CAMERA_DRAG_TYPE, gridClass, moveCamera, orderCameras, slotsOf, useWallPrefs } from './wallPrefs';

// A tile with its own picture feed.
function LiveTile({
  camera,
  overlay,
  onOpen,
}: {
  camera: Camera;
  overlay: OverlayPrefs;
  onOpen?: () => void;
}) {
  const { health } = useCameraRegistry();
  const { canvasRef, frame } = useCameraFeed(camera.id);
  return (
    <CameraTile
      camera={camera}
      health={health[camera.id] ?? NO_HEALTH}
      canvasRef={canvasRef}
      frame={frame}
      overlay={overlay}
      onOpen={onOpen}
    />
  );
}

function carriesCamera(e: DragEvent) {
  return e.dataTransfer.types.includes(CAMERA_DRAG_TYPE);
}

// A place on the wall that takes a dragged camera: a tile, or an empty slot.
function DropSlot({
  cameraId,
  onDrop,
  onKeyDown,
  dragging,
  setDragging,
  children,
}: {
  cameraId: string | null; // null: an empty slot
  onDrop: (moved: string) => void;
  onKeyDown?: (e: KeyboardEvent) => void;
  dragging: string | null;
  setDragging: (id: string | null) => void;
  children: ReactNode;
}) {
  const [over, setOver] = useState(false);
  return (
    <div
      data-camera-tile={cameraId ?? undefined}
      draggable={cameraId !== null}
      onDragStart={(e) => {
        if (!cameraId) return;
        e.dataTransfer.setData(CAMERA_DRAG_TYPE, cameraId);
        e.dataTransfer.effectAllowed = 'move';
        setDragging(cameraId);
      }}
      onDragEnd={() => setDragging(null)}
      onDragOver={(e) => {
        if (!carriesCamera(e)) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = 'move';
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        setDragging(null);
        const moved = e.dataTransfer.getData(CAMERA_DRAG_TYPE);
        if (moved && moved !== cameraId) onDrop(moved);
      }}
      onKeyDown={onKeyDown}
      className={`min-h-0 ${dragging !== null && dragging === cameraId ? 'opacity-40' : ''} ${
        over && dragging !== cameraId ? 'outline outline-1 -outline-offset-1 outline-ink' : ''
      }`}
    >
      {children}
    </div>
  );
}

// Every camera at once, laid out as the viewer chose (how many tiles, cameras
// turned off or not, the order they dragged them into); ?camera=<id> shows one
// large with its log and clips. Cameras run on the server whether or not this
// page is open: it only watches, and only the cameras that have a tile.
export function LiveMonitorPage() {
  const registry = useCameraRegistry();
  const wall = useWall();
  const library = useClipLibrary();
  const canManageCameras = useCan('cameras.manage');
  const [params, setParams] = useSearchParams();
  const [playing, setPlaying] = useState<{ clip: Clip; url: string | null } | null>(null);
  const [overlay, setOverlay] = useOverlayPrefs();
  const [wallPrefs, setWallPrefs] = useWallPrefs();
  const [dragging, setDragging] = useState<string | null>(null);
  const sensorBoard = useSensors();
  // the room's temperature / humidity, on the status bar
  const climate: ClimateReading[] = sensorBoard.sensors
    .filter((s) => s.enabled && (s.type === 'temperature' || s.type === 'humidity'))
    .map((s) => {
      const live = sensorBoard.live[s.id] ?? NO_SENSOR_LIVE;
      const kind = s.type === 'temperature' ? 'Temp' : 'Humidity';
      return {
        id: s.id,
        label: s.location ? `${kind} · ${s.location}` : kind,
        value: formatSensorValue(s.type, live.latest?.value),
        alarm: live.latest?.alarm ?? null,
        state:
          live.status === 'offline'
            ? 'offline'
            : !live.latest
              ? 'waiting'
              : live.triggered
                ? 'alarm'
                : 'ok',
      };
    });

  const ordered = orderCameras(registry.cameras, wallPrefs.order);
  const candidates = wallPrefs.hideOff ? ordered.filter((c) => c.enabled) : ordered;
  const slots = slotsOf(wallPrefs.layout);
  const onWall = slots === null ? candidates : candidates.slice(0, slots);
  const noTile = slots === null ? [] : candidates.slice(slots);
  const focused = registry.cameras.find((c) => c.id === params.get('camera')) ?? null;
  const shown = focused ? [focused] : onWall;
  useWatchCameras(shown.filter((c) => c.enabled).map((c) => c.id));

  // The object URL lives exactly as long as the dialog that shows it.
  useEffect(() => {
    const url = playing?.url;
    if (!url) return;
    return () => URL.revokeObjectURL(url);
  }, [playing]);

  const open = (camera: Camera | null) => {
    setParams(camera ? { camera: camera.id } : {});
  };

  // `moved` to position `to` on the wall; the full order is what gets saved
  const move = (moved: string, to: number) => {
    setWallPrefs({
      order: moveCamera(
        ordered.map((c) => c.id),
        candidates.map((c) => c.id),
        moved,
        to,
      ),
    });
  };
  // Alt+Left/Right on a tile: the keyboard's drag. Moving the last tile on past
  // the layout brings the next camera without a tile in.
  const moveByKey = (camera: Camera) => (e: KeyboardEvent) => {
    if (!e.altKey || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
    e.preventDefault();
    const at = candidates.findIndex((c) => c.id === camera.id);
    const to = at + (e.key === 'ArrowLeft' ? -1 : 1);
    if (to < 0 || to >= candidates.length) return;
    move(camera.id, to);
    // React moves the tile's element, which drops its focus: give it back
    requestAnimationFrame(() => {
      document.querySelector<HTMLElement>(`[data-camera-tile="${camera.id}"] button`)?.focus();
    });
  };

  const handleOpenClip = async (clip: Clip) => {
    const blob = await library.getBlob(clip.id).catch(() => null);
    setPlaying({ clip, url: blob ? URL.createObjectURL(blob) : null });
  };

  const on = registry.cameras.filter((c) => c.enabled);
  const healthOf = (c: Camera) => registry.health[c.id] ?? NO_HEALTH;
  const focusedLive = focused ? (wall.live[focused.id] ?? NO_LIVE) : NO_LIVE;

  let body;
  if (registry.loading) {
    body = <div className="p-8 text-[12px] text-dim">Loading cameras…</div>;
  } else if (registry.error) {
    body = (
      <div className="space-y-2 p-8 text-[12px]">
        <div className="text-alarm">{registry.error}</div>
        <div className="text-dim">Cameras reappear here by themselves once the server is back.</div>
      </div>
    );
  } else if (registry.cameras.length === 0) {
    body = (
      <div className="space-y-3 p-8 text-[12px] text-dim">
        <div>No cameras yet. The server watches every camera you add, around the clock.</div>
        {canManageCameras && (
          <Link to="/cameras" className="text-ink underline">
            Add a camera
          </Link>
        )}
      </div>
    );
  } else if (!focused && onWall.length === 0) {
    body = (
      <div className="space-y-3 p-8 text-[12px] text-dim">
        <div>Every camera is turned off, and turned-off cameras are hidden.</div>
        <Button variant="ghost" onClick={() => setWallPrefs({ hideOff: false })}>
          Show turned-off cameras
        </Button>
      </div>
    );
  } else if (!focused) {
    const empty = slots === null ? 0 : slots - onWall.length;
    body = (
      <div
        className={`grid h-full auto-rows-[minmax(220px,1fr)] grid-cols-1 gap-2 overflow-y-auto p-2 ${gridClass(slots ?? onWall.length)}`}
      >
        {onWall.map((camera, i) => (
          <DropSlot
            key={camera.id}
            cameraId={camera.id}
            onDrop={(moved) => move(moved, i)}
            onKeyDown={moveByKey(camera)}
            dragging={dragging}
            setDragging={setDragging}
          >
            <LiveTile camera={camera} overlay={overlay} onOpen={() => open(camera)} />
          </DropSlot>
        ))}
        {Array.from({ length: empty }, (_, k) => (
          <DropSlot
            key={`empty-${k}`}
            cameraId={null}
            onDrop={(moved) => move(moved, onWall.length)}
            dragging={dragging}
            setDragging={setDragging}
          >
            <div className="flex h-full items-center justify-center border border-dashed border-line p-4 text-center text-[11px] text-dim">
              Empty. Drag a tile here.
            </div>
          </DropSlot>
        ))}
      </div>
    );
  } else {
    const cameraClips = library.clips.filter((c) => clipShowsCamera(c, focused.id));
    body = (
      <div className="flex h-full flex-col md:flex-row">
        <div className="flex min-h-0 flex-1 flex-col p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <Button variant="ghost" onClick={() => open(null)}>
              ← All cameras
            </Button>
          </div>
          <div className="min-h-[240px] flex-1">
            <LiveTile camera={focused} overlay={overlay} />
          </div>
        </div>
        <div className="flex w-full flex-col overflow-y-auto border-t border-line md:w-[320px] md:border-l md:border-t-0">
          <EventLog events={focusedLive.events} />
          <ClipList
            clips={cameraClips}
            isRecording={healthOf(focused).recording}
            viewAllHref={`/clips?camera=${focused.id}`}
            onOpen={handleOpenClip}
          />
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col bg-console text-ink">
      <StatusBar
        connection={registry.connection}
        camerasLive={on.filter((c) => healthOf(c).state === 'live').length}
        camerasOn={on.length}
        totalFps={on.reduce((sum, c) => sum + healthOf(c).fps, 0)}
        climate={climate}
      />
      {registry.cameras.length > 0 && (
        <OverlayToolbar
          prefs={overlay}
          onChange={setOverlay}
          wall={focused ? undefined : wallPrefs}
          onWallChange={focused ? undefined : setWallPrefs}
          notShown={noTile.map((c) => ({ id: c.id, name: c.name }))}
        />
      )}
      <div className="min-h-0 flex-1 overflow-hidden">{body}</div>
      {playing && <ClipPlayerDialog clip={playing.clip} url={playing.url} onClose={() => setPlaying(null)} />}
    </div>
  );
}
