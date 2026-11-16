/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_WS_URL?: string;
  readonly VITE_DATA_BACKEND?: string;
  readonly VITE_APP_API_URL?: string;
  readonly VITE_SENSOR_FEED?: string;
  readonly VITE_MQTT_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
