// Evidence clips. The detection server cuts and stores them (MP4 on its disk);
// the browser lists, plays, reviews and deletes them.
import type { Clip, ClipAccess, ClipReview } from '../domain/types';

export interface ClipStore {
  list(): Promise<Clip[]>; // newest first
  getBlob(id: string): Promise<Blob | null>; // null: the video file is gone
  review(id: string, review: ClipReview): Promise<Clip>; // records who reviewed it and when
  remove(id: string): Promise<void>; // metadata and video
  // Many at once (the day's cleanup); clips reviewed Correct are kept.
  removeMany(ids: string[]): Promise<{ deleted: string[]; kept: string[] }>;
  // Who opened, reviewed, deleted which clip, newest first (Admin). Opening,
  // reviewing and deleting send the account name, for this log.
  accessLog(): Promise<ClipAccess[]>;
}
