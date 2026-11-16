import { Link } from 'react-router';
import type { Clip } from '../../../domain/types';
import { formatClipTime, formatSeconds } from '../../clips/clipFormat';

interface ClipListProps {
  clips: Clip[]; // newest first
  isRecording: boolean;
  viewAllHref: string;
  onOpen: (clip: Clip) => void;
}

const VISIBLE_CLIPS = 4;

// The latest few clips; the Clips page has them all.
export function ClipList({ clips, isRecording, viewAllHref, onOpen }: ClipListProps) {
  return (
    <div className="border-t border-line p-4">
      <div className="flex items-center justify-between text-[10px] uppercase tracking-[0.16em] text-dim">
        <span>Saved clips</span>
        {isRecording ? (
          <span className="flex items-center gap-1 text-alarm">
            <span className="inline-block h-1.5 w-1.5 rounded-full bg-alarm" />
            Recording
          </span>
        ) : (
          clips.length > 0 && (
            <Link to={viewAllHref} className="normal-case tracking-normal underline hover:text-ink">
              View all ({clips.length})
            </Link>
          )
        )}
      </div>
      <div className="mt-3 space-y-1 text-[12px]">
        {clips.length === 0 && <div className="text-dim">—</div>}
        {clips.slice(0, VISIBLE_CLIPS).map((clip) => (
          <button
            key={clip.id}
            type="button"
            onClick={() => onOpen(clip)}
            className="flex w-full justify-between gap-2 text-left tabular-nums text-ink hover:bg-plate focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink"
          >
            <span>{formatClipTime(clip.startedAt)}</span>
            <span className="text-dim">
              {formatSeconds(clip.durationMs)} ·{' '}
              {clip.trigger === 'sensor' ? 'sensor' : `${clip.items?.length ?? 0} item${clip.items?.length === 1 ? '' : 's'}`}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
