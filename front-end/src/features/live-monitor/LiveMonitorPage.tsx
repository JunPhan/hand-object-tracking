import { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router';
import { NO_HEALTH } from '../../api/types';
import { Button } from '../../components/ui/Button';
import type { Camera, Clip } from '../../domain/types';
import { useCan } from '../auth/authContext';
import { useCameraRegistry } from '../cameras/cameraRegistryContext';
import { useClipLibrary } from '../clips/clipLibraryContext';
import { clipShowsCamera } from '../clips/clipFilters';
import { CameraTile } from './components/CameraTile';
import { ClipList } from './components/ClipList';
import { ClipPlayerDialog } from './components/ClipPlayerDialog';
import { EventLog } from './components/EventLog';
import { OverlayToolbar } from './components/OverlayToolbar';
import { StatusBar } from './components/StatusBar';
import type { OverlayPrefs } from './overlayPrefs';
import { useOverlayPrefs } from './overlayPrefs';
import { useCameraFeed, useWatchCameras } from './useCameraFeed';
import { NO_LIVE, useWall } from './wallContext';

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

function gridClass(count: number): string {
  if (count <= 1) return 'md:grid-cols-1 md:grid-rows-1';
  if (count === 2) return 'md:grid-cols-2 md:grid-rows-1';
  if (count <= 4) return 'md:grid-cols-2 md:grid-rows-2';
  return 'md:grid-cols-3 md:auto-rows-[minmax(240px,1fr)]';
}

// All cameras at once (2×2); ?camera=<id> shows one large with its log and
// clips. Cameras run on the server whether or not this page is open: it only
// watches.
export function LiveMonitorPage() {
  const registry = useCameraRegistry();
  const wall = useWall();
  const library = useClipLibrary();
  const canManageCameras = useCan('cameras.manage');
  const [params, setParams] = useSearchParams();
  const [playing, setPlaying] = useState<{ clip: Clip; url: string | null } | null>(null);
  const [overlay, setOverlay] = useOverlayPrefs();

  const focused = registry.cameras.find((c) => c.id === params.get('camera')) ?? null;
  const shown = focused ? [focused] : registry.cameras;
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
  } else if (!focused) {
    body = (
      <div className={`grid h-full auto-rows-[minmax(220px,1fr)] grid-cols-1 gap-2 overflow-y-auto p-2 ${gridClass(shown.length)}`}>
        {shown.map((camera) => (
          <LiveTile key={camera.id} camera={camera} overlay={overlay} onOpen={() => open(camera)} />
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
      />
      {registry.cameras.length > 0 && <OverlayToolbar prefs={overlay} onChange={setOverlay} />}
      <div className="min-h-0 flex-1 overflow-hidden">{body}</div>
      {playing && <ClipPlayerDialog clip={playing.clip} url={playing.url} onClose={() => setPlaying(null)} />}
    </div>
  );
}
