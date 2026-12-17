import { createContext, useContext } from 'react';
import type { Clip, ClipAccess, ClipReview } from '../../domain/types';

// All saved clips (metadata only), shared by the Clips page, the monitor's
// clip list, the camera table's counts and the sidebar's "not reviewed" count,
// so a review or delete shows up everywhere at once.
export interface ClipLibrary {
  clips: Clip[]; // newest first
  loading: boolean;
  error: string | null;
  pendingCount: number;
  getBlob: (id: string) => Promise<Blob | null>;
  review: (id: string, review: ClipReview) => Promise<Clip>;
  remove: (id: string) => Promise<void>;
  removeMany: (ids: string[]) => Promise<{ deleted: string[]; kept: string[] }>;
  accessLog: () => Promise<ClipAccess[]>; // who opened, reviewed, deleted which clip (Admin)
  duplicates: Map<string, string>; // clip id -> the clip to keep instead (domain/clips findDuplicates)
}

export const ClipLibraryContext = createContext<ClipLibrary | null>(null);

export function useClipLibrary(): ClipLibrary {
  const library = useContext(ClipLibraryContext);
  if (!library) throw new Error('useClipLibrary needs a ClipLibraryProvider above it');
  return library;
}
