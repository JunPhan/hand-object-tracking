import { useEffect, useState } from 'react';
import { createAppApi } from '../../api/appApi';
import type { UsbDevice } from '../../api/types';

const appApi = createAppApi();

// The cameras plugged into the server machine, fetched while `active`.
// devices is null while loading.
export function useUsbDevices(active: boolean) {
  const [state, setState] = useState<{ devices: UsbDevice[] | null; error: string | null }>({
    devices: null,
    error: null,
  });

  useEffect(() => {
    if (!active) return;
    let live = true;
    appApi.cameras.usbDevices().then(
      (devices) => {
        if (live) setState({ devices, error: null });
      },
      (err: unknown) => {
        if (live) setState({ devices: [], error: err instanceof Error ? err.message : 'Could not list USB cameras.' });
      },
    );
    return () => {
      live = false;
    };
  }, [active]);

  return state;
}
