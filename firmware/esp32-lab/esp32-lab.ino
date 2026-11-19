// esp32-lab.ino — the lab's ESP32 sends the temperature and humidity (DHT11) to
// the server every 30 s, as two sensors on its Sensors page. Flashed once, it
// works at home and in the lab alike: it joins whichever known Wi-Fi it sees
// and finds the server there by itself.
//
// 1. Sensors page, "Add sensor", twice: Type Temperature, then Humidity;
//    Readings come from "A real device (ESP32 over Wi-Fi)", Reading every 30 s.
//    Open each again: its id (end of the Address) and its token are on the
//    form. (A sensor left as "" in secrets.h is not sent.)
// 2. Copy secrets.example.h to secrets.h (git ignores it) and fill it in.
// 3. Start the server as usual (it takes device readings on port 8766 unless
//    started with --sensor-http off; let Python through the Windows firewall
//    when it asks).
// 4. Arduino IDE: board "ESP32 Dev Module", library MKL_DHT, upload, Serial
//    Monitor at 115200: each reading and the server's answer (204 = taken,
//    401 = wrong token, 404 = wrong sensor id, < 0 = no server).

#include <HTTPClient.h>
#include <MKL_DHT.h>
#include <WiFi.h>
#include <WiFiMulti.h>
#include <WiFiUdp.h>

#include "secrets.h"

#define DHT_PIN 13                             // the DHT11's data pin

const unsigned long EVERY_MS = 30000;          // the sensor's "Reading every" on the server: 30 s
const unsigned long RETRY_MS = 2500;           // a failed DHT read: try again (a DHT needs >= 2 s)
const uint16_t DISCOVERY_PORT = 8766;          // the server's --sensor-http port (UDP for finding it)

MKL_DHT dht(DHT_PIN, DHT11);
WiFiMulti wifi;
WiFiUDP udp;

String server = SERVER;                        // "http://address:port", found on each Wi-Fi
String serverOn;                               // the Wi-Fi it was found on
unsigned long lastRead = 0;
bool firstRead = true;

bool connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return true;
  Serial.print("Wi-Fi: looking for a known network...");
  if (wifi.run(15000) == WL_CONNECTED) {
    Serial.printf(" joined %s as %s\n", WiFi.SSID().c_str(), WiFi.localIP().toString().c_str());
    return true;
  }
  Serial.println(" none in reach (tries again next reading)");
  return false;
}

// Broadcast "LAB-SENSORS?" on this Wi-Fi; the server answers
// "LAB-SENSORS <address> <port>". -> found?
bool findServer() {
  udp.begin(DISCOVERY_PORT + 1);
  for (int attempt = 0; attempt < 3; attempt++) {
    udp.beginPacket(IPAddress(255, 255, 255, 255), DISCOVERY_PORT);
    udp.print("LAB-SENSORS?");
    udp.endPacket();
    unsigned long t0 = millis();
    while (millis() - t0 < 1500) {
      if (udp.parsePacket()) {
        char buf[64];
        int len = udp.read(buf, sizeof(buf) - 1);
        buf[len > 0 ? len : 0] = 0;
        char address[40];
        int port = 0;
        if (sscanf(buf, "LAB-SENSORS %39s %d", address, &port) == 2 && port > 0) {
          server = String("http://") + address + ":" + port;
          serverOn = WiFi.SSID();
          udp.stop();
          Serial.printf("Server: %s (on %s)\n", server.c_str(), serverOn.c_str());
          return true;
        }
      }
      delay(20);
    }
  }
  udp.stop();
  Serial.println("Server: no answer on this Wi-Fi (server running? firewall?)");
  return false;
}

// Wi-Fi up and the server known? (finds it again on another Wi-Fi)
bool ready() {
  if (!connectWifi()) return false;
  if (String(SERVER).length() > 0) return true;                  // a fixed address in secrets.h
  if (server.length() > 0 && serverOn == WiFi.SSID()) return true;
  return findServer();
}

// One reading to one sensor -> the HTTP status (204 = taken), 0 when that
// sensor is not set up in secrets.h, or < 0 when the server could not be
// reached (it is looked for again next time).
int postReading(const char *sensorId, const char *token, float value) {
  if (sensorId[0] == 0) return 0;
  HTTPClient http;
  http.begin(server + "/sensors/" + sensorId);
  http.setTimeout(5000);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Sensor-Token", token);
  int code = http.POST("{\"value\":" + String(value, 1) + "}");
  if (code >= 400) Serial.printf("  server says: %s\n", http.getString().c_str());
  http.end();
  if (code < 0 && String(SERVER).length() == 0) server = "";    // moved, or its address changed
  return code;
}

void setup() {
  Serial.begin(115200);
  delay(200);
  dht.begin();
  WiFi.mode(WIFI_STA);
  for (auto &net : WIFI_NETWORKS) wifi.addAP(net[0], net[1]);
  connectWifi();
}

void loop() {
  if (!firstRead && millis() - lastRead < EVERY_MS) {
    delay(100);
    return;
  }
  firstRead = false;
  lastRead = millis();

  float t = dht.readTemperature();   // °C
  float h = dht.readHumidity();      // %RH
  if (isnan(t) || isnan(h)) {
    Serial.println("DHT: no reading (wiring, pin?); trying again");
    lastRead = millis() - EVERY_MS + RETRY_MS;
    return;
  }
  if (!ready()) return;
  int ct = postReading(TEMP_SENSOR_ID, TEMP_TOKEN, t);
  int ch = postReading(HUMID_SENSOR_ID, HUMID_TOKEN, h);
  Serial.printf("%.1f °C -> %d, %.0f %%RH -> %d\n", t, ct, h, ch);
}
