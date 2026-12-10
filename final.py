"""
Vehicle Accident Detection + Phone Notification (YOLO + tracking)
-----------------------------------------------------------------
Detects vehicles only and flags an accident from ANY direction using:
  1. touching boxes (after the pair was seen apart)
  2. overlapping boxes while the two vehicles were closing in on each other
  3. sudden stop of a moving vehicle right next to another vehicle
  4. a vehicle that disappears while overlapped by another vehicle
  5. (optional) an accident-trained model that recognises a crash scene,
     including single-vehicle crashes
  6. abrupt change of a vehicle's motion (hit by another car, spin-out, barrier)
  7. tumbling / rolling: the vehicle's box changes shape violently while moving
  8. a moving vehicle that suddenly vanishes mid-picture (flipped / destroyed)

Keys: r = reset after accident | c = forget all vehicles
      m = mute | n = test notification | q = quit
      d = show colour mask (toy mode) | k = reset toy colours
Toy mode: click on a toy with the mouse to teach the program its colour.

Alarm sound: played by the ESP32 buzzer over WiFi (see esp32_buzzer.ino).
The ESP32 is found AUTOMATICALLY on the network (no IP address to type).
If it cannot be found, the laptop beeps instead.

Telegram: the bot token is set below in TELEGRAM_TOKEN. The chat ID is found
automatically (open your bot, press Start, send 'hi', then run the script), or
set the TELEGRAM_CHAT_ID environment variable.
  Windows (cmd):  set TELEGRAM_CHAT_ID=your_chat_id
"""

import itertools
import math
import os
import socket
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

try:
    import requests
except ImportError:
    requests = None

try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit("Please run:  pip install ultralytics")

# ------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------
VIDEO_SOURCE = None         # e.g. r"C:\Users\abhi7\Desktop\crash.mp4"; None = webcam
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480 # webcam size
MAX_W = 1280                # big video frames are shrunk to this width

# --- TOY CAR MODE -------------------------------------------------
# True  = demo with toy cars on a table (webcam close to the toys)
# False = real road traffic
TOY_MODE = True
TOY_MODEL = None            # your own model trained on toy cars, e.g. "toycars.pt" (best accuracy)

MODEL_PATH = "yolov8n.pt"   # yolov8s.pt = more accurate, slower
CONF = 0.25                 # detection confidence
IOU_NMS = 0.8               # high: overlapping vehicles keep BOTH boxes
IMGSZ = 960                 # use 640 if it is too slow
VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MIN_BOX_AREA = 300

if TOY_MODE:
    # The standard YOLO model was trained on real cars, so a toy car is often
    # labelled as something else (truck, train, remote, mouse, phone, book...).
    # In toy mode all of these are accepted and shown as "toy car".
    MODEL_PATH = TOY_MODEL or "yolov8s.pt"
    CONF = 0.10             # toys score low, so accept weaker detections
    IMGSZ = 640
    if TOY_MODEL:           # custom model: every class in it is a toy car
        VEHICLE_CLASSES = None
    else:
        VEHICLE_CLASSES = {2: "toy car", 3: "toy car", 5: "toy car", 6: "toy car",
                           7: "toy car", 8: "toy car", 64: "toy car", 65: "toy car",
                           67: "toy car", 73: "toy car"}
    MIN_BOX_AREA = 800      # ignore tiny false detections

# Toy cars are found by COLOUR (works far better than YOLO for plastic toys).
# Used when TOY_MODE is on and no TOY_MODEL is given.  HSV ranges (OpenCV: H 0-179).
TOY_COLOR_DETECT = TOY_MODE and not TOY_MODEL
TOY_MIN_AREA = 1500         # smallest toy blob in pixels (raise it if noise is detected)
TOY_NORMALIZE = True        # even out brightness before looking for colours (helps dim / glary light)
TOY_HOLD_FRAMES = 6         # keep a toy's last box this many frames if it flickers out of detection
TOY_LOCK_EXPOSURE = False   # True = stop the webcam from changing brightness by itself (try if colours flicker)
# Wide saturation / brightness limits so a toy is still found when the light changes.
TOY_DEFAULT_COLORS = [
    {"name": "orange", "lo": (3, 110, 70),  "hi": (25, 255, 255)},
    {"name": "green",  "lo": (38, 40, 40),  "hi": (90, 255, 255)},
]
_toy_memory = {}            # id -> (bbox, frames since last seen)

# --- cue 1: touching ---
TOUCH_GAP = 5
CONFIRM_FRAMES = 3
APART_FRAMES = 10
NEAR_GAP = 15

# --- cue 2: overlap while closing in ---
OVERLAP_CUE = True
OVERLAP_RATIO = 0.10        # overlap must cover this share of the smaller box
OVERLAP_FRAMES = 3
MIN_PAIR_AGE = 5            # both vehicles must have been tracked this many frames
CLOSING_PX = 4              # centres must have moved this much closer (px)

# --- cue 3: sudden stop on impact ---
IMPACT_CUE = True
MIN_SPEED = 3.0
DROP_RATIO = 0.3

# --- cue 4: vehicle hidden by impact ---
OCCLUSION_CUE = True
LOST_FRAMES = 4
OCCLUDE_RATIO = 0.4

# --- cue 6: abrupt change of motion (impact at a junction, spin-out, barrier) ---
ABRUPT_CUE = not TOY_MODE   # hand-pushed toys move jerkily: avoid false alarms
ABRUPT_FACTOR = 0.6         # velocity must change by this share of the earlier speed
ABRUPT_FACTOR_ALONE = 0.9   # stricter when no other vehicle is nearby
ABRUPT_FRAMES = 2           # must hold this many frames in a row

# --- cue 7: tumbling / rolling (box shape changes violently) ---
TUMBLE_CUE = not TOY_MODE
TUMBLE_AREA_RATIO = 2.0     # box area grows/shrinks by this factor within TUMBLE_WINDOW frames
TUMBLE_ASPECT_RATIO = 1.8   # box width/height ratio changes by this factor
TUMBLE_WINDOW = 5
TUMBLE_FRAMES = 2

# --- cue 8: a moving vehicle suddenly vanishes (flipped / destroyed) ---
VANISH_CUE = not TOY_MODE
VANISH_FRAMES = 10          # missing for this many frames
VANISH_MIN_AREA = 1500      # ignore small, far-away vehicles
EDGE_MARGIN = 0.05          # vehicles leaving through the picture edge are normal

# --- cue 5: optional accident-trained model ---
ACCIDENT_MODEL = None       # e.g. "accident.pt" (a YOLO model with an 'accident' class)
ACCIDENT_CONF = 0.5
ACCIDENT_FRAMES = 3         # must be seen this many frames in a row

if TOY_MODE:                # toys are big in the picture and move slowly
    TOUCH_GAP = 12
    CONFIRM_FRAMES = 2
    APART_FRAMES = 5
    NEAR_GAP = 30
    OVERLAP_RATIO = 0.03
    OVERLAP_FRAMES = 2
    MIN_PAIR_AGE = 3
    CLOSING_PX = 2
    MIN_SPEED = 2.0

PAIR_FORGET = 90
SAVE_PHOTO = True
SAVE_ANNOTATED = True

NOTIFY = True
NOTIFY_ANNOTATED = True
# Token is set directly here (not read from the environment) so an old
# TELEGRAM_TOKEN variable on your PC cannot override it.
TELEGRAM_TOKEN = "9010894990:AAH6_D6lkalLjaXtrnyiPMd0iRYZGBpWnuE"
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "6192056980")
SEND_TEXT_ALERT = True

# --- accident location (sent with the alert as a map pin + Google Maps link) ---
# Position order: 1) laptop's own location (Windows Location service)  2) CAMERA_LAT/LON typed below
# 3) internet location (approximate).
# Windows must allow it: Settings > Privacy & security > Location > turn ON "Location services"
# and "Let desktop apps access your location".
# If you use a fixed camera instead, type its position here.  Easiest way to get it: open Google Maps,
# right-click the spot where the camera is, click the numbers at the top of the menu to copy them.
USE_LAPTOP_LOCATION = True           # True = use this laptop's real-time position from Windows
LOCATION_REFRESH = 30                # seconds between position updates (the latest one is sent)
CAMERA_LOCATION_NAME = ""            # e.g. "NH-44 junction, Murthal"
CAMERA_LAT = os.environ.get("CAMERA_LAT", "")    # e.g. "29.0236"
CAMERA_LON = os.environ.get("CAMERA_LON", "")    # e.g. "77.0850"
LOCATION_AUTO_IP = True              # if no position is typed above, use the PC's internet location
                                     # (only approximate: usually the city, not the exact road)
NOTIFY_RETRIES = 4
NOTIFY_TIMEOUT = 15
PHOTO_MAX_W = 800           # photo sent to Telegram is shrunk to this width (faster on slow WiFi)
PHOTO_QUALITY = 80
UPLOAD_TIMEOUT = (10, 90)   # (connect, read) seconds for the photo upload

# --- ESP32 buzzer (alarm sound is played on the ESP32 over WiFi) ---
USE_ESP32 = True                   # False = always beep on the laptop
ESP32_IP = os.environ.get("ESP32_IP", "")   # leave empty = find the ESP32 automatically
ESP32_HOSTNAME = "carbuzzer.local" # backup: mDNS name set in the ESP32 sketch
ESP32_DISCOVERY_PORT = 4210        # UDP port the ESP32 listens on (same as in the sketch)
ESP32_TIMEOUT = 1.5                # seconds to wait for the ESP32 to answer
ESP32_HEARTBEAT = 2.0              # resend "alarm on" this often (ESP32 auto-stops if it stops hearing)
ESP32_RETRY = 5.0                  # when the ESP32 is not found, look again this often
LAPTOP_BEEP_FALLBACK = True        # beep on the laptop while the ESP32 is unreachable

PALETTE = [(255, 0, 0), (0, 165, 255), (0, 200, 0), (255, 0, 255),
           (0, 255, 255), (255, 255, 0), (128, 0, 255), (0, 128, 128)]


# ------------------------------------------------------------------
# Geometry / motion helpers
# ------------------------------------------------------------------
def box_gap(a, b):
    """Pixel distance between two boxes (x, y, w, h). 0 if they overlap."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(ax - (bx + bw), bx - (ax + aw), 0)
    dy = max(ay - (by + bh), by - (ay + ah), 0)
    return math.hypot(dx, dy)


def inter_area(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy


def iou(a, b):
    i = inter_area(a, b)
    u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u > 0 else 0.0


def speed_at(h, idx, k=3):
    """Speed (px/frame) at history index idx, measured over k samples."""
    if idx < k:
        return None
    f0, x0, y0 = h[idx - k]
    f1, x1, y1 = h[idx]
    d = f1 - f0
    return math.hypot(x1 - x0, y1 - y0) / d if d > 0 else None


def sudden_stop(h):
    """True if the vehicle was clearly moving a few frames ago and is now almost still."""
    n = len(h)
    if n < 12:
        return False
    now = speed_at(h, n - 1)
    before = [s for s in (speed_at(h, i) for i in range(n - 4, max(2, n - 12), -1))
              if s is not None]
    return bool(now is not None and before and max(before) >= MIN_SPEED
                and now <= DROP_RATIO * max(before))


def closing_in(ha, hb, k=6):
    """True if the two vehicles' centres moved closer together over the last k samples."""
    if len(ha) <= k or len(hb) <= k:
        return False
    d_now = math.dist(ha[-1][1:], hb[-1][1:])
    d_old = math.dist(ha[-1 - k][1:], hb[-1 - k][1:])
    return d_old - d_now >= CLOSING_PX


def velocity(h, idx, k=3):
    """Velocity (vx, vy) in px/frame at history index idx."""
    if idx < k:
        return None
    f0, x0, y0 = h[idx - k]
    f1, x1, y1 = h[idx]
    d = f1 - f0
    return ((x1 - x0) / d, (y1 - y0) / d) if d > 0 else None


def abrupt_change(h, factor):
    """True if the velocity vector changed sharply within the last few frames."""
    n = len(h)
    if n < 10:
        return False
    v_now, v_old = velocity(h, n - 1), velocity(h, n - 4)
    if v_now is None or v_old is None:
        return False
    old_speed = math.hypot(*v_old)
    if old_speed < MIN_SPEED:
        return False
    return math.hypot(v_now[0] - v_old[0], v_now[1] - v_old[1]) >= factor * old_speed


def was_moving(h, span=10):
    """True if the vehicle was clearly moving during the last `span` samples."""
    n = len(h)
    speeds = [speed_at(h, i) for i in range(max(3, n - span), n)]
    return any(s is not None and s >= MIN_SPEED for s in speeds)


def shape_jump(sh):
    """True if the box area or aspect ratio changed violently within TUMBLE_WINDOW frames."""
    if len(sh) <= TUMBLE_WINDOW:
        return False
    _, w0, h0 = sh[-1 - TUMBLE_WINDOW]
    _, w1, h1 = sh[-1]
    if min(w0, h0, w1, h1) <= 0:
        return False
    area = (w1 * h1) / (w0 * h0)
    aspect = (w1 / h1) / (w0 / h0)
    return (max(area, 1 / area) >= TUMBLE_AREA_RATIO
            or max(aspect, 1 / aspect) >= TUMBLE_ASPECT_RATIO)


def get_vehicles(result):
    """Turn one YOLO tracking result into a list of vehicle dicts."""
    out = []
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().tolist()
    cls = boxes.cls.int().cpu().tolist()
    conf = boxes.conf.cpu().tolist()
    for (x1, y1, x2, y2), i, c, p in zip(xyxy, ids, cls, conf):
        w, h = int(x2 - x1), int(y2 - y1)
        if w * h < MIN_BOX_AREA:
            continue
        if VEHICLE_CLASSES is None:             # custom toy-car model
            label = "toy car"
        elif c in VEHICLE_CLASSES:
            label = VEHICLE_CLASSES[c]
        else:
            continue
        out.append({"id": i, "bbox": (int(x1), int(y1), w, h),
                    "label": label, "conf": p})
    return out


def detect_toys_by_color(frame, colors):
    """Find toy cars by colour. Each colour = one toy (its ID never changes).
    Returns (list of vehicle dicts, mask image for the debug window)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    if TOY_NORMALIZE:                       # even out dark / bright areas (V channel only)
        hsv[..., 2] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(hsv[..., 2])
    open_k = np.ones((5, 5), np.uint8)
    close_k = np.ones((15, 15), np.uint8)
    out = []
    vis = np.zeros(frame.shape[:2], np.uint8)
    for c in colors:
        m = cv2.inRange(hsv, np.array(c["lo"]), np.array(c["hi"]))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, open_k)      # remove specks
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_k)    # fill stickers / windows
        vis = cv2.bitwise_or(vis, m)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = max(cnts, key=cv2.contourArea) if cnts else None
        if big is not None and cv2.contourArea(big) >= TOY_MIN_AREA:
            box = cv2.boundingRect(big)
            _toy_memory[c["id"]] = (box, 0)
            out.append({"id": c["id"], "bbox": box,
                        "label": f"{c['name']} toy car", "conf": 1.0})
        elif c["id"] in _toy_memory:        # missed this frame: hold the last box briefly
            box, age = _toy_memory[c["id"]]
            if age < TOY_HOLD_FRAMES:
                _toy_memory[c["id"]] = (box, age + 1)
                out.append({"id": c["id"], "bbox": box,
                            "label": f"{c['name']} toy car", "conf": 0.5})
    return out, vis


def new_color_from_click(frame, x, y, n):
    """Build a colour range from the pixels around a mouse click."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    patch = hsv[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
    h, s, v = [int(z) for z in np.median(patch, axis=0)]
    return {"name": f"colour{n}", "lo": (max(h - 10, 0), max(s - 70, 40), max(v - 70, 40)),
            "hi": (min(h + 10, 179), 255, 255)}


# ------------------------------------------------------------------
# ESP32 auto-discovery
# ------------------------------------------------------------------
def discover_esp32(timeout=2.0):
    """Find the ESP32 buzzer on the local network. Returns its IP or None."""
    # 1) UDP broadcast: the ESP32 answers with CAR_BUZZER
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(timeout)
    try:
        s.sendto(b"CAR_BUZZER_DISCOVER", ("255.255.255.255", ESP32_DISCOVERY_PORT))
        while True:
            data, addr = s.recvfrom(64)
            if data == b"CAR_BUZZER":
                return addr[0]
    except OSError:
        pass
    finally:
        s.close()
    # 2) mDNS name
    try:
        return socket.gethostbyname(ESP32_HOSTNAME)
    except OSError:
        return None


# ------------------------------------------------------------------
# Alarm
# ------------------------------------------------------------------
class Alarm:
    """Plays the alarm on the ESP32 buzzer (found automatically over WiFi).

    The main loop only sets `active` / `muted`; a background thread talks to
    the ESP32, so the camera never freezes. If the ESP32 cannot be reached,
    the laptop beeps instead (LAPTOP_BEEP_FALLBACK).
    """

    def __init__(self):
        self.active = False
        self.muted = False
        self.ip = ESP32_IP or None      # None = auto-discover
        self._esp_on = False            # ESP32 confirmed "alarm on"
        self._warned = False
        self._last_try = 0.0
        self._use_esp = USE_ESP32 and requests is not None
        if USE_ESP32 and requests is None:
            print("ESP32 alarm disabled: run  pip install requests  (laptop beep used)")
        threading.Thread(target=self._run, daemon=True).start()

    def _send(self, path):
        if not self.ip:
            self.ip = discover_esp32()
            if self.ip:
                print("ESP32 found automatically at", self.ip)
        if not self.ip:
            if not self._warned:
                print("ESP32 not found on the network (same WiFi? powered on?).")
                self._warned = True
            return False
        try:
            r = requests.get(f"http://{self.ip}/{path}", timeout=ESP32_TIMEOUT)
            self._warned = False
            return r.status_code == 200
        except Exception:
            if not self._warned:
                print(f"Cannot reach ESP32 at {self.ip}, searching again...")
                self._warned = True
            if not ESP32_IP:            # auto mode: forget the IP and rediscover next time
                self.ip = None
            return False

    @staticmethod
    def _laptop_beep():
        try:
            import winsound
            winsound.Beep(1500, 300)
        except Exception:
            print("\a", end="", flush=True)
            time.sleep(0.3)
        time.sleep(0.1)

    def _run(self):
        while True:
            want = self.active and not self.muted
            now = time.time()
            if want:
                if self._use_esp:
                    gap = ESP32_HEARTBEAT if self._esp_on else ESP32_RETRY
                    if now - self._last_try >= gap:
                        self._last_try = now
                        self._esp_on = self._send("on")
                    if self._esp_on:
                        time.sleep(0.1)
                        continue
                    if not LAPTOP_BEEP_FALLBACK:
                        time.sleep(0.1)
                        continue
                self._laptop_beep()      # ESP32 off / unreachable: beep here
            else:
                if self._esp_on:
                    self._send("off")
                    self._esp_on = False
                    self._last_try = 0.0
                time.sleep(0.1)

    def stop(self):
        """Silence everything (used when the program quits)."""
        self.active = False
        if self._esp_on and self.ip:
            self._send("off")
            self._esp_on = False


# ------------------------------------------------------------------
# Phone notification (Telegram bot)
# ------------------------------------------------------------------
def auto_chat_id():
    try:
        r = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                         timeout=NOTIFY_TIMEOUT).json()
        for upd in reversed(r.get("result", [])):
            msg = upd.get("message") or upd.get("channel_post")
            if msg:
                return str(msg["chat"]["id"])
        print("Chat ID not found: open your bot, press Start, send 'hi', then rerun.")
    except Exception as e:
        print("Could not look up chat ID:", e)
    return None


_PS_LOCATION = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Device
$w = New-Object System.Device.Location.GeoCoordinateWatcher([System.Device.Location.GeoPositionAccuracy]::High)
$null = $w.TryStart($false, [TimeSpan]::FromSeconds(12))
$i = 0
while (($w.Status -ne 'Ready') -and ($i -lt 120)) { Start-Sleep -Milliseconds 100; $i++ }
$l = $w.Position.Location
if ($l.IsUnknown) { exit 2 }
$c = [Globalization.CultureInfo]::InvariantCulture
$l.Latitude.ToString($c) + ',' + $l.Longitude.ToString($c) + ',' + $l.HorizontalAccuracy.ToString($c)
"""


_PS_WINRT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
[void][Windows.Devices.Geolocation.Geolocator, Windows.Devices.Geolocation, ContentType = WindowsRuntime]
[void][Windows.Devices.Geolocation.Geoposition, Windows.Devices.Geolocation, ContentType = WindowsRuntime]
$g = New-Object Windows.Devices.Geolocation.Geolocator
$g.DesiredAccuracy = 'High'
$t = $asTask.MakeGenericMethod([Windows.Devices.Geolocation.Geoposition]).Invoke($null, @($g.GetGeopositionAsync()))
if (-not $t.Wait(20000)) { throw 'Windows gave no position within 20 s' }
$r = $t.Result
$p = $r.Coordinate.Point.Position
$c = [Globalization.CultureInfo]::InvariantCulture
$p.Latitude.ToString($c) + ',' + $p.Longitude.ToString($c) + ',' + ([int]$r.Coordinate.Accuracy).ToString($c)
"""

LAST_LOCATION_ERROR = ""


def _run_powershell(script):
    """Run a PowerShell script, return (lat, lon, accuracy) or None."""
    global LAST_LOCATION_ERROR
    import subprocess
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                            "-Command", script],
                           capture_output=True, text=True, timeout=40,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0 or not r.stdout.strip():
            LAST_LOCATION_ERROR = (r.stderr or "Windows returned no position").strip()[:300]
            return None
        lat, lon, acc = r.stdout.strip().splitlines()[-1].split(",")[:3]
        lat, lon, acc = float(lat), float(lon), float(acc)
        if math.isnan(lat) or math.isnan(lon) or (lat == 0 and lon == 0):
            LAST_LOCATION_ERROR = "Windows returned an empty position"
            return None
        return lat, lon, (None if math.isnan(acc) else int(acc))
    except Exception as e:
        LAST_LOCATION_ERROR = str(e)[:300]
        return None


def windows_location():
    """Real-time position of this laptop from the Windows Location service (no install needed)."""
    if os.name != "nt":
        return None
    # new Windows location API first, the older one as a backup
    got = _run_powershell(_PS_WINRT) or _run_powershell(_PS_LOCATION)
    if not got:
        return None
    lat, lon, acc = got
    return {"lat": lat, "lon": lon, "name": CAMERA_LOCATION_NAME or "Laptop location",
            "approx": False, "accuracy": acc}


def get_location():
    """Where the accident is. Returns {lat, lon, name, approx, accuracy?} or None."""
    if USE_LAPTOP_LOCATION:
        loc = windows_location()
        if loc:
            return loc
        print("Windows location not available:", LAST_LOCATION_ERROR or "no reason given")
        print("  -> Settings > Privacy & security > Location: turn ON 'Location services' and "
              "'Let desktop apps access your location'.  Using the next option.")
    try:
        if CAMERA_LAT and CAMERA_LON:
            return {"lat": float(CAMERA_LAT), "lon": float(CAMERA_LON),
                    "name": CAMERA_LOCATION_NAME, "approx": False}
    except ValueError:
        print("CAMERA_LAT / CAMERA_LON must be numbers, e.g. 29.0236")
    if LOCATION_AUTO_IP and requests is not None:
        # several free services are tried in turn (any one of them can be busy or blocked)
        services = [
            ("https://ipwho.is/", lambda r: (r.get("latitude"), r.get("longitude"),
                                             r.get("city"), r.get("region"))),
            ("https://ipinfo.io/json", lambda r: (*(r.get("loc") or ",").split(",")[:2],
                                                  r.get("city"), r.get("region"))),
            ("http://ip-api.com/json/", lambda r: (r.get("lat"), r.get("lon"),
                                                   r.get("city"), r.get("regionName"))),
            ("https://ipapi.co/json/", lambda r: (r.get("latitude"), r.get("longitude"),
                                                  r.get("city"), r.get("region"))),
        ]
        for url, pick in services:
            try:
                lat, lon, city, region = pick(requests.get(url, timeout=6).json())
                if lat in (None, "") or lon in (None, ""):
                    continue
                place = ", ".join(x for x in (city, region) if x)
                return {"lat": float(lat), "lon": float(lon),
                        "name": CAMERA_LOCATION_NAME or place, "approx": True}
            except Exception:
                continue
        print("Could not find the location from the internet. Type CAMERA_LAT / CAMERA_LON instead.")
    return None


def location_text(loc):
    if not loc:
        return ""
    link = f"https://www.google.com/maps?q={loc['lat']:.6f},{loc['lon']:.6f}"
    name = f"{loc['name']}\n" if loc["name"] else ""
    if loc.get("accuracy"):
        note = f" (accuracy about {loc['accuracy']} m)"
    elif loc["approx"]:
        note = " (approximate - city level)"
    else:
        note = ""
    return f"\nLocation: {name}{link}{note}"


def telegram_configured():
    return (NOTIFY and requests is not None
            and "PASTE_YOUR" not in TELEGRAM_TOKEN
            and "PASTE_YOUR" not in TELEGRAM_CHAT_ID)


def _send_worker(image, caption, alert_text=None, location=None):
    """Runs in a background thread so the video never freezes while uploading."""
    if alert_text:
        try:
            requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                          data={"chat_id": TELEGRAM_CHAT_ID, "text": alert_text},
                          timeout=NOTIFY_TIMEOUT)
        except Exception as e:
            print("Text alert failed:", e)
    if location:                      # map pin that opens in Google Maps / navigation
        try:
            requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendLocation",
                          data={"chat_id": TELEGRAM_CHAT_ID,
                                "latitude": location["lat"], "longitude": location["lon"]},
                          timeout=NOTIFY_TIMEOUT)
        except Exception as e:
            print("Location alert failed:", e)
    if image.shape[1] > PHOTO_MAX_W:
        image = cv2.resize(image, (PHOTO_MAX_W, int(image.shape[0] * PHOTO_MAX_W / image.shape[1])))
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, PHOTO_QUALITY])
    if not ok:
        print("Notification: could not encode the photo.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    for attempt in range(1, NOTIFY_RETRIES + 1):
        try:
            r = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                              files={"photo": ("accident.jpg", buf.tobytes(), "image/jpeg")},
                              timeout=UPLOAD_TIMEOUT)
            if r.status_code == 200:
                print("Notification sent to phone.")
                return
            print(f"Notification failed (HTTP {r.status_code}): {r.text[:150]}")
            if r.status_code in (400, 401, 403, 404):
                return          # wrong token / chat id: retrying will not help
        except Exception as e:
            print(f"Notification attempt {attempt} failed: {e}")
        time.sleep(2)


def send_notification(image, caption, alert_text=None, location=None):
    if not NOTIFY:
        return
    if requests is None:
        print("Notification skipped: run  pip install requests")
        return
    if not telegram_configured():
        print("Notification skipped: set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID.")
        return
    threading.Thread(target=_send_worker, args=(image.copy(), caption, alert_text, location),
                     daemon=True).start()


# ------------------------------------------------------------------
# Drawing / saving helpers
# ------------------------------------------------------------------
def put(frame, text, pos, color=(255, 255, 255), scale=0.6, thick=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def save_photo(image, prefix):
    fname = time.strftime(f"{prefix}_%Y%m%d_%H%M%S.jpg")
    if cv2.imwrite(fname, image):
        print("Saved photo:", fname)
    else:
        print("ERROR: could not save", fname)
    return fname


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    global TELEGRAM_CHAT_ID

    if "--location" in sys.argv:          # python telegram.py --location   (location test only)
        print("Asking Windows for this laptop's location (up to 40 s)...")
        loc = get_location()
        print("Result:", loc if loc else "no location found")
        return

    if VIDEO_SOURCE:
        cap = cv2.VideoCapture(VIDEO_SOURCE)
        if not cap.isOpened():
            print("ERROR: Could not open the video file:", VIDEO_SOURCE)
            return
    else:
        cap = (cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
               if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(CAMERA_INDEX))
        if not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("ERROR: Could not open the webcam.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        if TOY_COLOR_DETECT and TOY_LOCK_EXPOSURE:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # manual exposure (DirectShow / V4L2)

    print("Loading detection model (first run downloads it)...")
    model = None if TOY_COLOR_DETECT else YOLO(MODEL_PATH)
    crash_model = YOLO(ACCIDENT_MODEL) if ACCIDENT_MODEL else None

    win = "Vehicle Accident Detection"
    cv2.namedWindow(win)

    toy_colors = [dict(c, id=i + 1) for i, c in enumerate(TOY_DEFAULT_COLORS)]
    show_mask = False
    click = {"frame": None, "pt": None}

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["pt"] = (mx, my)

    if TOY_COLOR_DETECT:
        cv2.setMouseCallback(win, on_mouse)
        print("Toy mode: orange and green toys are found by colour. "
              "Click on a toy to teach another colour, d = show mask.")

    alarm = Alarm()
    pairs = {}          # (id_a, id_b) -> counters
    hist = {}           # id -> deque of (frame_no, cx, cy)
    first_seen = {}     # id -> frame number it first appeared
    last_box = {}       # id -> (bbox, frame number last seen)
    shape_hist = {}     # id -> deque of (frame_no, w, h)
    abrupt = {}         # id -> consecutive frames of abrupt motion change
    tumble = {}         # id -> consecutive frames of violent shape change
    frame_no = 0
    crash_count = 0
    accident = False
    accident_pair = None
    accident_reason = ""
    after_draw = False
    clean_snapshot = None
    caption = ""

    if (NOTIFY and requests is not None and "PASTE_YOUR" not in TELEGRAM_TOKEN
            and "PASTE_YOUR" in TELEGRAM_CHAT_ID):
        cid = auto_chat_id()
        if cid:
            TELEGRAM_CHAT_ID = cid
            print("Chat ID found automatically:", cid)
    if NOTIFY and not telegram_configured():
        print("Phone notification is OFF until Telegram is set up (see top of file).")
    loc_box = {"loc": None}          # always holds the latest known position

    def refresh_location(first=False):
        loc = get_location()
        if loc:
            loc_box["loc"] = loc
            if first:
                print("Location:", loc["name"] or "(no name)",
                      f"{loc['lat']:.5f}, {loc['lon']:.5f}",
                      f"(accuracy ~{loc['accuracy']} m)" if loc.get("accuracy")
                      else ("(approximate)" if loc["approx"] else ""))
        elif first:
            print("No location found: alerts will be sent without a map pin.")

    if NOTIFY:
        print("Finding this laptop's location (a few seconds)...")
        refresh_location(first=True)

        def _location_loop():
            while True:
                time.sleep(LOCATION_REFRESH)
                refresh_location()
        threading.Thread(target=_location_loop, daemon=True).start()
    print("Running. q=quit r=reset c=forget vehicles m=mute n=test notify")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Video ended." if VIDEO_SOURCE else "ERROR: Failed to read from webcam.")
            break
        if frame.shape[1] > MAX_W:
            frame = cv2.resize(frame, (MAX_W, int(frame.shape[0] * MAX_W / frame.shape[1])))
        raw_frame = frame.copy()          # clean copy for the accident photo
        frame_no += 1

        # ---------------- detect + track vehicles only ----------------
        if TOY_COLOR_DETECT:
            if click["pt"] is not None:             # mouse click = learn a new toy colour
                cx0, cy0 = click["pt"]
                click["pt"] = None
                col = new_color_from_click(raw_frame, cx0, cy0, len(toy_colors) + 1)
                col["id"] = len(toy_colors) + 1
                toy_colors.append(col)
                print("Learned", col["name"], "from click at", (cx0, cy0))
            vehicles, toy_mask = detect_toys_by_color(raw_frame, toy_colors)
        else:
            result = model.track(raw_frame, persist=True, tracker="bytetrack.yaml",
                                 conf=CONF, iou=IOU_NMS, imgsz=IMGSZ,
                                 classes=list(VEHICLE_CLASSES) if VEHICLE_CLASSES else None,
                                 agnostic_nms=True, verbose=False)[0]
            vehicles = get_vehicles(result)

        # ---------------- motion history ----------------
        for v in vehicles:
            vid = v["id"]
            x, y, w, h = v["bbox"]
            hist.setdefault(vid, deque(maxlen=30)).append((frame_no, x + w / 2, y + h / 2))
            first_seen.setdefault(vid, frame_no)
            last_box[vid] = (v["bbox"], frame_no)
            shape_hist.setdefault(vid, deque(maxlen=30)).append((frame_no, w, h))

        events = []       # (pair, reason) found in this frame

        # ---------------- cues 1-3: pairs of vehicles ----------------
        for a, b in itertools.combinations(vehicles, 2):
            key = tuple(sorted((a["id"], b["id"])))
            st = pairs.setdefault(key, {"apart": 0, "touch": 0, "overlap": 0, "armed": False,
                                        "born": frame_no, "last": frame_no})
            st["last"] = frame_no
            ba, bb = a["bbox"], b["bbox"]
            gap = box_gap(ba, bb)

            # cue 1: touching after being seen apart
            if gap <= TOUCH_GAP:
                st["touch"] += 1
                st["apart"] = 0
            else:
                st["apart"] += 1
                st["touch"] = 0
                if st["apart"] >= APART_FRAMES:
                    st["armed"] = True
            if st["armed"] and st["touch"] >= CONFIRM_FRAMES:
                events.append((key, "vehicles collided"))

            # cue 2: overlapping while closing in (no need to be seen apart first)
            smaller = max(1, min(ba[2] * ba[3], bb[2] * bb[3]))
            if inter_area(ba, bb) / smaller >= OVERLAP_RATIO:
                st["overlap"] += 1
            else:
                st["overlap"] = 0
            if (OVERLAP_CUE and st["overlap"] >= OVERLAP_FRAMES
                    and frame_no - st["born"] >= MIN_PAIR_AGE
                    and closing_in(hist[a["id"]], hist[b["id"]])):
                events.append((key, "overlap while closing in"))

            # cue 3: sudden stop next to another vehicle
            if (IMPACT_CUE and gap <= NEAR_GAP
                    and (sudden_stop(hist[a["id"]]) or sudden_stop(hist[b["id"]]))):
                events.append((key, "sudden stop on impact"))

        # ---------------- cue 4: vehicle hidden by another one ----------------
        if OCCLUSION_CUE:
            for vid, (lb, lf) in last_box.items():
                if frame_no - lf != LOST_FRAMES or len(hist.get(vid, ())) < 5:
                    continue
                # the tracker only gave the same car a new ID: not an accident
                if any(first_seen[c["id"]] > lf and iou(lb, c["bbox"]) >= 0.5 for c in vehicles):
                    continue
                area = lb[2] * lb[3]
                for c in vehicles:
                    if inter_area(lb, c["bbox"]) >= OCCLUDE_RATIO * area:
                        events.append((tuple(sorted((vid, c["id"]))), "vehicle hidden by impact"))
                        break

        # ---------------- cue 6: abrupt change of motion ----------------
        if ABRUPT_CUE:
            for v in vehicles:
                vid = v["id"]
                others = [o for o in vehicles if o["id"] != vid]
                near = min(others, key=lambda o: box_gap(v["bbox"], o["bbox"]), default=None)
                alone = near is None or box_gap(v["bbox"], near["bbox"]) > NEAR_GAP
                factor = ABRUPT_FACTOR_ALONE if alone else ABRUPT_FACTOR
                abrupt[vid] = abrupt.get(vid, 0) + 1 if abrupt_change(hist[vid], factor) else 0
                if abrupt[vid] >= ABRUPT_FRAMES:
                    if alone:
                        events.append(((vid, vid), "sudden loss of control"))
                    else:
                        events.append((tuple(sorted((vid, near["id"]))), "sudden impact"))

        # ---------------- cue 7: tumbling / rolling ----------------
        if TUMBLE_CUE:
            for v in vehicles:
                vid = v["id"]
                if shape_jump(shape_hist[vid]) and was_moving(hist[vid]):
                    tumble[vid] = tumble.get(vid, 0) + 1
                else:
                    tumble[vid] = 0
                if tumble[vid] >= TUMBLE_FRAMES:
                    events.append(((vid, vid), "vehicle tumbling / flipped"))

        # ---------------- cue 8: moving vehicle suddenly vanishes ----------------
        if VANISH_CUE:
            fh, fw = frame.shape[:2]
            mx, my = EDGE_MARGIN * fw, EDGE_MARGIN * fh
            for vid, (lb, lf) in last_box.items():
                if frame_no - lf != VANISH_FRAMES or len(hist.get(vid, ())) < 8:
                    continue
                x, y, w, h = lb
                if w * h < VANISH_MIN_AREA or not was_moving(hist[vid]):
                    continue
                if x < mx or y < my or x + w > fw - mx or y + h > fh - my:
                    continue          # it left through the edge of the picture: normal
                cx, cy = x + w / 2, y + h / 2
                # same vehicle re-detected under a new ID: not an accident
                if any(first_seen[c["id"]] > lf
                       and math.hypot(c["bbox"][0] + c["bbox"][2] / 2 - cx,
                                      c["bbox"][1] + c["bbox"][3] / 2 - cy) < max(w, h)
                       for c in vehicles):
                    continue
                events.append(((vid, vid), "vehicle vanished (flipped or destroyed)"))

        # ---------------- cue 5: optional accident-scene model ----------------
        if crash_model is not None:
            cr = crash_model(raw_frame, conf=ACCIDENT_CONF, imgsz=IMGSZ, verbose=False)[0]
            found = False
            if cr.boxes is not None:
                for c in cr.boxes.cls.tolist():
                    name = str(crash_model.names[int(c)]).lower()
                    if "accident" in name or "crash" in name:
                        found = True
            crash_count = crash_count + 1 if found else 0
            if crash_count >= ACCIDENT_FRAMES:
                events.append(((0, 0), "accident model"))

        # ---------------- raise the alarm ----------------
        if events and not accident:
            key, accident_reason = events[0]
            accident = True
            accident_pair = key
            alarm.active = True
            stamp = time.strftime("%H:%M:%S")
            if key == (0, 0):
                who = "accident scene"
            elif key[0] == key[1]:
                who = f"vehicle {key[0]}"
            else:
                who = f"vehicle {key[0]} and {key[1]}"
            print(stamp, f"ACCIDENT DETECTED: {who} ({accident_reason})")
            if SAVE_PHOTO:
                save_photo(raw_frame, "accident")
            clean_snapshot = raw_frame
            caption = (f"ACCIDENT DETECTED: {who} ({accident_reason}) "
                       f"at {stamp} ({time.strftime('%d-%m-%Y')})" + location_text(loc_box["loc"]))
            after_draw = True

        # ---------------- cleanup of old data ----------------
        for k in list(pairs):
            if frame_no - pairs[k]["last"] > PAIR_FORGET:
                del pairs[k]
        for vid in [k for k, (b, f) in last_box.items() if frame_no - f > 120]:
            del last_box[vid]
            hist.pop(vid, None)
            first_seen.pop(vid, None)
            shape_hist.pop(vid, None)
            abrupt.pop(vid, None)
            tumble.pop(vid, None)

        # ---------------- draw ----------------
        for v in vehicles:
            x, y, w, h = v["bbox"]
            col = PALETTE[(v["id"] - 1) % len(PALETTE)]
            hit = accident and accident_pair and v["id"] in accident_pair
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          (0, 0, 255) if hit else col, 3 if hit else 2)
            put(frame, f"{v['label']} #{v['id']} {v['conf']:.2f}",
                (x, max(y - 6, 12)), col, 0.5, 1)

        # ---------------- status banner ----------------
        n = len(vehicles)
        if accident:
            status, sc = f"ACCIDENT DETECTED! ({accident_reason})  r = reset", (255, 255, 255)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 200), -1)
        elif n == 0:
            status, sc = "Waiting for vehicles to enter the view...", (0, 255, 255)
        else:
            status, sc = f"MONITORING {n} vehicle(s) - no collision", (0, 200, 0)
        put(frame, status, (10, 28), sc, 0.6 if accident else 0.7)
        put(frame, f"vehicles in view: {n}", (10, frame.shape[0] - 12), (255, 255, 0), 0.5, 1)
        if alarm.muted:
            put(frame, "[MUTED]", (frame.shape[1] - 90, frame.shape[0] - 12), (200, 200, 200), 0.5, 1)

        # photo + phone notification: done once, after drawing
        if after_draw:
            if SAVE_ANNOTATED:
                save_photo(frame, "accident_boxed")
            send_notification(frame if NOTIFY_ANNOTATED else clean_snapshot, caption,
                              alert_text=caption if SEND_TEXT_ALERT else None,
                              location=loc_box["loc"])
            after_draw = False

        cv2.imshow(win, frame)
        if TOY_COLOR_DETECT and show_mask:
            cv2.imshow("Toy colour mask", toy_mask)
        elif TOY_COLOR_DETECT:
            try:
                cv2.destroyWindow("Toy colour mask")
            except cv2.error:
                pass

        # ---------------- keys ----------------
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            accident, accident_pair, accident_reason = False, None, ""
            alarm.active = False
            crash_count = 0
            abrupt.clear()
            tumble.clear()
            for p in pairs.values():
                p["armed"], p["touch"], p["apart"], p["overlap"] = False, 0, 0, 0
        elif key == ord("c"):
            pairs.clear()
            hist.clear()
            first_seen.clear()
            last_box.clear()
            shape_hist.clear()
            abrupt.clear()
            tumble.clear()
            if model is not None:
                model.predictor = None    # resets the tracker and its IDs
            accident, accident_pair, accident_reason = False, None, ""
            alarm.active = False
            crash_count = 0
            print("All vehicles forgotten.")
        elif key == ord("d"):
            show_mask = not show_mask
        elif key == ord("k"):
            toy_colors = [dict(c, id=i + 1) for i, c in enumerate(TOY_DEFAULT_COLORS)]
            print("Toy colours reset to orange and green.")
        elif key == ord("m"):
            alarm.muted = not alarm.muted
        elif key == ord("n"):
            print("Sending test notification...")
            send_notification(raw_frame, "Test notification from the accident detector"
                              + location_text(loc_box["loc"]), location=loc_box["loc"])

    alarm.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()