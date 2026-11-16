import { useEffect, useRef } from 'react';
import { Button } from '../../../components/ui/Button';
import type { Clip } from '../../../domain/types';
import { clipFileName, formatClipTime, formatSeconds } from '../../clips/clipFormat';

interface ClipPlayerDialogProps {
  clip: Clip;
  url: string | null; // null: the video is gone from storage
  onClose: () => void;
}

export function ClipPlayerDialog({ clip, url, onClose }: ClipPlayerDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  // showModal(), not the open attribute: that is what makes it modal
  // (backdrop, focus trap, Esc closes).
  useEffect(() => {
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);

  const handleDownload = () => {
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    link.download = clipFileName(clip);
    link.click();
  };

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      className="m-auto w-[640px] max-w-[calc(100vw_-_2rem)] border border-line bg-console p-0 text-ink backdrop:bg-black/70"
    >
      <div className="flex items-center justify-between gap-2 border-b border-line bg-plate px-4 py-2 text-[10px] uppercase tracking-[0.16em] text-dim">
        <span>
          <span className="text-ink">{clip.label}</span> · {formatClipTime(clip.startedAt)}
        </span>
        <span className="tabular-nums">
          {formatSeconds(clip.durationMs)} ·{' '}
          {clip.trigger === 'sensor'
            ? (clip.sensorName ?? 'sensor')
            : `${clip.items?.length ?? 0} item${clip.items?.length === 1 ? '' : 's'}`}
        </span>
      </div>
      {url ? (
        <video src={url} controls autoPlay muted playsInline className="block aspect-video w-full bg-black" />
      ) : (
        <div className="flex aspect-video w-full items-center justify-center bg-black text-[12px] text-alarm">
          The video file is missing from storage.
        </div>
      )}
      <div className="flex items-center justify-between gap-2 border-t border-line p-4">
        <span className="truncate text-[12px] text-dim">{clip.cameraName}</span>
        <div className="flex shrink-0 gap-2">
          <Button
            variant="ghost"
            onClick={handleDownload}
            disabledReason={url ? null : 'The video file is missing from storage.'}
          >
            Download clip
          </Button>
          <Button variant="ghost" onClick={() => dialogRef.current?.close()}>
            Close
          </Button>
        </div>
      </div>
    </dialog>
  );
}
