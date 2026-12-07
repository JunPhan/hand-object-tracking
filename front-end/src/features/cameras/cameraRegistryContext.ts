import { createContext, useContext } from 'react';
import type { ConnectionState } from '../../api/serverClient';
import type { CameraHealth } from '../../api/types';
import type { Camera, CameraPatch, CameraTone, NewCamera } from '../../domain/types';

// The cameras the server runs, and how each is doing, shared by the Cameras
// page, the Monitor page and the sidebar.
export interface CameraRegistry {
  cameras: Camera[];
  health: Record<string, CameraHealth>; // live state per camera id, pushed by the server
  connection: ConnectionState; // the detection server connection
  loading: boolean;
  error: string | null;
  create: (camera: NewCamera) => Promise<Camera>;
  update: (id: string, patch: CameraPatch) => Promise<Camera>;
  remove: (id: string) => Promise<void>;
  previewTone: (id: string, tone: CameraTone | null) => Promise<void>; // shown live, not saved
  autoTone: (id: string) => Promise<Pick<CameraTone, 'warmth' | 'tint'>>;
}

export const CameraRegistryContext = createContext<CameraRegistry | null>(null);

export function useCameraRegistry(): CameraRegistry {
  const registry = useContext(CameraRegistryContext);
  if (!registry) throw new Error('useCameraRegistry needs a CameraRegistryProvider above it');
  return registry;
}
