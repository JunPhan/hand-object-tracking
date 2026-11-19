// Copy to secrets.h (git ignores it) and fill in once. The ids and tokens are
// on each sensor's edit form on the Sensors page; they stay the same wherever
// the ESP32 and the server go.
#pragma once

// Every Wi-Fi the ESP32 may find itself on (2.4 GHz only): it joins the
// strongest one it sees. One line per place: home, lab, a phone hotspot...
static const char *WIFI_NETWORKS[][2] = {
    {"home-wifi", "home-password"},
    {"lab-wifi", "lab-password"},
};

// Leave "" : the ESP32 finds the server on whatever Wi-Fi it joined (a UDP
// broadcast the server answers). Set "http://<address>:8766" only for a
// network that blocks broadcasts (some school / office Wi-Fi do).
#define SERVER ""

// A sensor left as "" is simply not sent.
#define TEMP_SENSOR_ID "temperature-sensor-id"
#define TEMP_TOKEN "temperature-sensor-token"
#define HUMID_SENSOR_ID "humidity-sensor-id"
#define HUMID_TOKEN "humidity-sensor-token"
