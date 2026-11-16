// Env-driven config so the endpoint can change without a code change.

export const apiConfig = {
  // The server: back-end/server.py. It runs the cameras and cuts the clips;
  // fps and clip length are its flags (--camera-fps, --clip-seconds).
  wsUrl: import.meta.env.VITE_WS_URL ?? 'ws://localhost:8765',

  // App data (accounts, cameras, clips, sensors): browser storage until the
  // app server exists, then the same AppApi over HTTP.
  dataBackend: (import.meta.env.VITE_DATA_BACKEND as 'mock' | 'http' | undefined) ?? 'mock',
  appApiUrl: import.meta.env.VITE_APP_API_URL ?? 'http://localhost:8000',

  sensorFeed: (import.meta.env.VITE_SENSOR_FEED as 'sim' | 'mqtt' | undefined) ?? 'sim',
  mqttUrl: import.meta.env.VITE_MQTT_URL ?? 'ws://localhost:9001',
};
