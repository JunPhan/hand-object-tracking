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
//
// A new Wi-Fi without flashing again: when the ESP32 knows no Wi-Fi in reach
// (at start, after 10 minutes without one, or BOOT held 2 s), it opens its own
// Wi-Fi "LabSensor-Setup" for 3 minutes. Join it with a phone: the setup page
// opens by itself (else browse to 192.168.4.1), pick the network, type its
// password. The ESP32 joins it and remembers it (the last 5, kept across power
// cuts), next to the ones in secrets.h.

#include <DNSServer.h>
#include <HTTPClient.h>
#include <MKL_DHT.h>
#include <Preferences.h>
#include <WebServer.h>
#include <WiFi.h>
#include <WiFiMulti.h>
#include <WiFiUdp.h>

#include "secrets.h"

#define DHT_PIN 13                             // the DHT11's data pin
#define BOOT_PIN 0                             // the board's BOOT button: hold 2 s for the setup Wi-Fi

const unsigned long EVERY_MS = 30000;          // the sensor's "Reading every" on the server: 30 s
const unsigned long RETRY_MS = 2500;           // a failed DHT read: try again (a DHT needs >= 2 s)
const uint16_t DISCOVERY_PORT = 8766;          // the server's --sensor-http port (UDP for finding it)
const char *SETUP_AP = "LabSensor-Setup";      // the ESP32's own Wi-Fi while being set up
const unsigned long SETUP_MS = 180000;         // ... open this long, then back to work
const unsigned long OFFLINE_SETUP_MS = 600000; // no Wi-Fi this long: open the setup Wi-Fi again
const int SAVED_MAX = 5;                       // networks set up on the page that are remembered

MKL_DHT dht(DHT_PIN, DHT11);
WiFiMulti wifi;
WiFiUDP udp;
Preferences prefs;

String server = SERVER;                        // "http://address:port", found on each Wi-Fi
String serverOn;                               // the Wi-Fi it was found on
unsigned long lastRead = 0;
bool firstRead = true;
unsigned long offlineSince = 0;                // 0: on a Wi-Fi

// ---------------------------------------------------------------- remembered networks
// Networks set up on the page, newest first, in flash ("wifi": n, s0/p0 ... s4/p4).
void loadSaved() {
  prefs.begin("wifi", true);
  int n = prefs.getInt("n", 0);
  for (int i = 0; i < n; i++) {
    String s = prefs.getString(("s" + String(i)).c_str(), "");
    String p = prefs.getString(("p" + String(i)).c_str(), "");
    if (s.length()) {
      wifi.addAP(s.c_str(), p.c_str());
      Serial.printf("Wi-Fi remembered: %s\n", s.c_str());
    }
  }
  prefs.end();
}

void remember(const String &ssid, const String &pass) {
  String ss[SAVED_MAX], ps[SAVED_MAX];
  int n = 0;
  ss[n] = ssid, ps[n] = pass, n++;
  prefs.begin("wifi", false);
  int old = prefs.getInt("n", 0);
  for (int i = 0; i < old && n < SAVED_MAX; i++) {
    String s = prefs.getString(("s" + String(i)).c_str(), "");
    if (s.length() && s != ssid) {
      ss[n] = s, ps[n] = prefs.getString(("p" + String(i)).c_str(), ""), n++;
    }
  }
  for (int i = 0; i < n; i++) {
    prefs.putString(("s" + String(i)).c_str(), ss[i]);
    prefs.putString(("p" + String(i)).c_str(), ps[i]);
  }
  prefs.putInt("n", n);
  prefs.end();
  wifi.addAP(ssid.c_str(), pass.c_str());
}

// ---------------------------------------------------------------- setup Wi-Fi and page
WebServer web(80);
DNSServer dns;
String pendingSsid, pendingPass;               // a network typed on the page, to try
String setupNote;                              // what the page says about the last try
bool setupDone = false;

String esc(const String &s) {
  String o;
  for (char c : s) {
    if (c == '<') o += "&lt;";
    else if (c == '>') o += "&gt;";
    else if (c == '&') o += "&amp;";
    else if (c == '"') o += "&quot;";
    else o += c;
  }
  return o;
}

String page(const String &body, int refreshS = 0) {
  String h = "<!DOCTYPE html><html><head><meta charset='utf-8'>"
             "<meta name='viewport' content='width=device-width,initial-scale=1'>";
  if (refreshS > 0) h += "<meta http-equiv='refresh' content='" + String(refreshS) + ";url=/'>";
  h += "<title>LabSensor</title><style>body{font-family:sans-serif;max-width:420px;margin:24px auto;"
       "padding:0 16px}input,select,button{width:100%;padding:10px;margin:6px 0 14px;font-size:16px;"
       "box-sizing:border-box}button{background:#163998;color:#fff;border:0;border-radius:6px}"
       ".note{padding:10px;border-radius:6px;background:#eef2fb}</style></head><body>"
       "<h2>Cảm biến phòng lab: Wi-Fi</h2>";
  return h + body + "</body></html>";
}

void showForm() {
  if (pendingSsid.length()) {                  // a try is under way
    web.send(200, "text/html; charset=utf-8",
             page("<p class='note'>Đang thử vào <b>" + esc(pendingSsid) + "</b>... trang tự tải lại.</p>", 5));
    return;
  }
  String body;
  if (setupNote.length()) body += "<p class='note'>" + setupNote + "</p>";
  if (setupDone) {
    web.send(200, "text/html; charset=utf-8", page(body));
    return;
  }
  int n = WiFi.scanComplete();
  if (n == WIFI_SCAN_FAILED) WiFi.scanNetworks(true);  // start one in the background
  body += "<form method='POST' action='/save'><label>Mạng Wi-Fi (chỉ 2.4 GHz)</label>"
          "<select name='ssid'>";
  for (int i = 0; i < n; i++) {
    String s = WiFi.SSID(i);
    if (s.length()) body += "<option>" + esc(s) + "</option>";
  }
  body += "</select><label>Hoặc gõ tên mạng (mạng ẩn)</label><input name='other' autocomplete='off'>"
          "<label>Mật khẩu</label><input name='pass' type='password'>"
          "<button>Kết nối</button></form>"
          "<p><a href='/scan'>Quét lại danh sách mạng</a></p>";
  if (n < 0) body += "<p>Đang quét mạng... tải lại trang sau vài giây.</p>";
  web.send(200, "text/html; charset=utf-8", page(body));
}

void openSetup() {
  Serial.printf("Setup Wi-Fi \"%s\" open for %lu s: join it, the page opens (else 192.168.4.1)\n",
                SETUP_AP, SETUP_MS / 1000);
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(SETUP_AP);
  delay(300);
  WiFi.scanNetworks(true);
  dns.setErrorReplyCode(DNSReplyCode::NoError);
  dns.start(53, "*", WiFi.softAPIP());         // every name -> this page (the phone's "sign in" pop-up)
  web.on("/", HTTP_GET, showForm);
  web.on("/scan", HTTP_GET, []() {
    WiFi.scanDelete();
    WiFi.scanNetworks(true);
    web.sendHeader("Location", "/", true);
    web.send(302, "text/plain", "");
  });
  web.on("/save", HTTP_POST, []() {
    String other = web.arg("other");
    other.trim();
    pendingSsid = other.length() ? other : web.arg("ssid");
    pendingPass = web.arg("pass");
    setupNote = "";
    web.send(200, "text/html; charset=utf-8",
             page("<p class='note'>Đang thử vào <b>" + esc(pendingSsid) + "</b>... trang tự tải lại.</p>", 5));
  });
  web.onNotFound([]() {
    web.sendHeader("Location", "http://" + WiFi.softAPIP().toString() + "/", true);
    web.send(302, "text/plain", "");
  });
  web.begin();

  setupDone = false;
  setupNote = "";
  unsigned long t0 = millis(), doneAt = 0;
  while (millis() - t0 < SETUP_MS && !(doneAt && millis() - doneAt > 15000)) {
    dns.processNextRequest();
    web.handleClient();
    if (pendingSsid.length()) {                // try the typed network, the page waits
      String ssid = pendingSsid, pass = pendingPass;
      WiFi.begin(ssid.c_str(), pass.c_str());
      unsigned long t1 = millis();
      while (WiFi.status() != WL_CONNECTED && millis() - t1 < 15000) {
        dns.processNextRequest();
        web.handleClient();
        delay(50);
      }
      if (WiFi.status() == WL_CONNECTED) {
        remember(ssid, pass);
        setupNote = "Đã vào <b>" + esc(ssid) + "</b> (" + WiFi.localIP().toString() +
                    "). Đã nhớ mạng này. Wi-Fi cài đặt sẽ tắt sau 15 giây.";
        setupDone = true;
        doneAt = millis();
        Serial.printf("Setup: joined %s as %s, remembered\n", ssid.c_str(), WiFi.localIP().toString().c_str());
      } else {
        WiFi.disconnect();
        setupNote = "Không vào được <b>" + esc(ssid) + "</b>: sai mật khẩu, mạng 5 GHz, hoặc ở xa. Thử lại.";
        Serial.printf("Setup: could not join %s\n", ssid.c_str());
      }
      pendingSsid = "", pendingPass = "";
    }
    delay(5);
  }
  web.stop();
  dns.stop();
  WiFi.softAPdisconnect(true);
  WiFi.mode(WIFI_STA);
  Serial.println(setupDone ? "Setup Wi-Fi closed" : "Setup Wi-Fi closed, nothing set up");
}

// ---------------------------------------------------------------- normal work
bool connectWifi() {
  if (WiFi.status() == WL_CONNECTED) {
    offlineSince = 0;
    return true;
  }
  Serial.print("Wi-Fi: looking for a known network...");
  if (wifi.run(15000) == WL_CONNECTED) {
    Serial.printf(" joined %s as %s\n", WiFi.SSID().c_str(), WiFi.localIP().toString().c_str());
    offlineSince = 0;
    return true;
  }
  Serial.println(" none in reach (tries again next reading)");
  if (offlineSince == 0) offlineSince = millis();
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

// BOOT held 2 s? (the setup Wi-Fi on demand, to change network)
bool bootHeld() {
  if (digitalRead(BOOT_PIN) != LOW) return false;
  unsigned long t0 = millis();
  while (digitalRead(BOOT_PIN) == LOW) {
    if (millis() - t0 > 2000) return true;
    delay(20);
  }
  return false;
}

void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(BOOT_PIN, INPUT_PULLUP);
  dht.begin();
  WiFi.persistent(false);                      // the remembered networks are ours (loadSaved), not the core's
  WiFi.mode(WIFI_STA);
  for (auto &net : WIFI_NETWORKS) wifi.addAP(net[0], net[1]);
  loadSaved();
  if (!connectWifi()) openSetup();             // no known Wi-Fi here: ask for one
}

void loop() {
  if (bootHeld() ||
      (offlineSince && millis() - offlineSince > OFFLINE_SETUP_MS)) {
    openSetup();
    offlineSince = WiFi.status() == WL_CONNECTED ? 0 : millis();
  }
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
    connectWifi();                   // Wi-Fi is looked after even while the DHT fails
    lastRead = millis() - EVERY_MS + RETRY_MS;
    return;
  }
  if (!ready()) return;
  int ct = postReading(TEMP_SENSOR_ID, TEMP_TOKEN, t);
  int ch = postReading(HUMID_SENSOR_ID, HUMID_TOKEN, h);
  Serial.printf("%.1f °C -> %d, %.0f %%RH -> %d\n", t, ct, h, ch);
}
