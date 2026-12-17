import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { createAppApi } from '../../api/appApi';
import { getServerClient } from '../../api/serverClient';
import { findDuplicates } from '../../domain/clips';
import type { Clip, ClipReview } from '../../domain/types';
import { ClipLibraryContext } from './clipLibraryContext';

const appApi = createAppApi();

// The server's clip list, kept current by its clip_saved / changed / deleted
// pushes, and reloaded whole after a reconnect.
export function ClipLibraryProvider({ children }: { children: ReactNode }) {
  const [clips, setClips] = useState<Clip[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let active = true;
    appApi.clips.list().then(
      (list) => {
        if (!active) return;
        setClips(list);
        setError(null);
        setLoading(false);
      },
      (err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Could not load clips.');
        setLoading(false);
      },
    );
    return () => {
      active = false;
    };
  }, [revision]);

  useEffect(() => {
    const client = getServerClient();
    const offs = [
      client.on('clip', (event) => {
        if (event.kind === 'deleted') setClips((prev) => prev.filter((c) => c.id !== event.id));
        else if (event.kind === 'changed') setClips((prev) => prev.map((c) => (c.id === event.clip.id ? event.clip : c)));
        else setClips((prev) => [event.clip, ...prev.filter((c) => c.id !== event.clip.id)]);
      }),
      client.on('connection', (state) => {
        if (state === 'open') setRevision((r) => r + 1);
      }),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  const review = useCallback(async (id: string, next: ClipReview) => {
    const clip = await appApi.clips.review(id, next);
    setClips((prev) => prev.map((c) => (c.id === id ? clip : c)));
    return clip;
  }, []);

  const remove = useCallback(async (id: string) => {
    await appApi.clips.remove(id);
    setClips((prev) => prev.filter((c) => c.id !== id));
  }, []);

  const removeMany = useCallback(async (ids: string[]) => {
    const result = await appApi.clips.removeMany(ids);
    const gone = new Set(result.deleted);
    setClips((prev) => prev.filter((c) => !gone.has(c.id)));
    return result;
  }, []);

  const duplicates = useMemo(() => findDuplicates(clips), [clips]);

  const getBlob = useCallback((id: string) => appApi.clips.getBlob(id), []);
  const accessLog = useCallback(() => appApi.clips.accessLog(), []);

  const value = useMemo(
    () => ({
      clips,
      loading,
      error,
      pendingCount: clips.filter((c) => c.review === 'pending').length,
      getBlob,
      review,
      remove,
      removeMany,
      accessLog,
      duplicates,
    }),
    [clips, loading, error, getBlob, review, remove, removeMany, accessLog, duplicates],
  );
  return <ClipLibraryContext.Provider value={value}>{children}</ClipLibraryContext.Provider>;
}
