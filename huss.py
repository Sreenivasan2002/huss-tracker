"""HUSS tracker: swipe your hands fast in front of the webcam -> "HUSS!"

Keys:  Q / Esc  quit      F  fullscreen      M  mute
       + / -    make it harder / easier to trigger
"""
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

HERE = Path(__file__).resolve().parent

# ---------------- settings you might want to tweak ----------------
CAMERA_INDEX = 0
CAM_W, CAM_H = 1280, 720
TRIGGER_SPEED = 2.5      # shoulders per second needed for a HUSS
REARM_RATIO = 0.55        # speed must drop below TRIGGER*this before the same hand can fire again
COOLDOWN = 0.30           # min seconds between two HUSS from the same hand
GLOBAL_GAP = 0.25         # min seconds between any two HUSS (both hands together)
SHOULDER_METRES = 0.40    # rough real shoulder width, only used for the m/s readout
SPEED_SMOOTH = 0.55       # 0..1, higher = smoother (slower to react)
METER_MAX = 8.0           # shoulders/s at a full speed bar
MAX_SPEED = 20.0          # ignore anything faster than this (tracking glitch)

POP_COLORS = [            # BGR
    (120, 230, 80),    # green
    (60, 200, 255),    # yellow
    (90, 90, 255),     # red/pink
    (255, 170, 60),    # blue
    (255, 120, 200),   # purple
    (200, 255, 120),   # mint
]
LEFT_COLOR = (120, 230, 80)     # green box
RIGHT_COLOR = (230, 120, 200)   # purple box


# ---------------- sound ----------------
class Sounds:
    def __init__(self):
        self.ok = False
        self.muted = False
        self.clips = []
        self.last_ch = None
        try:
            pygame.mixer.pre_init(44100, -16, 2, 256)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(16)
            files = sorted((HERE / "sounds").glob("huss*.wav"))
            self.clips = [pygame.mixer.Sound(str(f)) for f in files]
            self.ok = bool(self.clips)
            if not self.ok:
                print("!! no sounds/huss*.wav found - running silent")
        except Exception as e:  # no audio device etc.
            print("!! sound disabled:", e)

    def play(self, strength=1.0):
        if not self.ok or self.muted:
            return
        s = random.choice(self.clips)
        # soften the previous huss so they don't pile up into "ss ss ss"
        if self.last_ch is not None and self.last_ch.get_busy():
            self.last_ch.fadeout(80)
        ch = pygame.mixer.find_channel(True)
        ch.set_volume(min(1.0, 0.7 + 0.3 * strength))
        ch.play(s)
        self.last_ch = ch


# ---------------- floating "HUSS" text ----------------
@dataclass
class Pop:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple
    angle: float
    size: float
    born: float = field(default_factory=time.time)
    life: float = 0.9


_pop_cache = {}


def _render_word(color, scale):
    """Render 'HUSS' with a dark outline on a transparent patch (BGRA)."""
    key = (color, round(scale, 2))
    if key in _pop_cache:
        return _pop_cache[key]
    font = cv2.FONT_HERSHEY_DUPLEX
    thick = max(2, int(3 * scale))
    (tw, th), base = cv2.getTextSize("HUSS", font, scale, thick)
    pad = int(14 * scale) + 6
    w, h = tw + pad * 2, th + base + pad * 2
    patch = np.zeros((h, w, 4), np.uint8)
    org = (pad, pad + th)
    # outline + light 3d shadow
    cv2.putText(patch, "HUSS", (org[0] + 3, org[1] + 4), font, scale, (20, 20, 20, 160), thick + 8, cv2.LINE_AA)
    cv2.putText(patch, "HUSS", org, font, scale, (25, 25, 25, 255), thick + 7, cv2.LINE_AA)
    cv2.putText(patch, "HUSS", org, font, scale, (255, 255, 255, 255), thick + 3, cv2.LINE_AA)
    cv2.putText(patch, "HUSS", org, font, scale, (*color, 255), thick, cv2.LINE_AA)
    _pop_cache[key] = patch
    return patch


def draw_pop(frame, p, now):
    t = (now - p.born) / p.life
    if t >= 1:
        return False
    # pop-in overshoot, then hold, then fade
    if t < 0.15:
        k = 0.4 + 0.9 * (t / 0.15)
    elif t < 0.3:
        k = 1.3 - 0.3 * ((t - 0.15) / 0.15)
    else:
        k = 1.0
    alpha = 1.0 if t < 0.6 else 1.0 - (t - 0.6) / 0.4
    dt = now - p.born
    cx, cy = p.x + p.vx * dt, p.y + p.vy * dt

    patch = _render_word(p.color, round(p.size * k * 10) / 10)
    ph, pw = patch.shape[:2]
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), p.angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(ph * sin + pw * cos), int(ph * cos + pw * sin)
    M[0, 2] += nw / 2 - pw / 2
    M[1, 2] += nh / 2 - ph / 2
    rot = cv2.warpAffine(patch, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

    x0, y0 = int(cx - nw / 2), int(cy - nh / 2)
    H, W = frame.shape[:2]
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + nw), min(H, y0 + nh)
    if ax1 <= ax0 or ay1 <= ay0:
        return True
    sub = rot[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = (sub[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    roi = frame[ay0:ay1, ax0:ax1].astype(np.float32)
    frame[ay0:ay1, ax0:ax1] = (roi * (1 - a) + sub[:, :, :3].astype(np.float32) * a).astype(np.uint8)
    return True


# ---------------- per-hand speed tracking ----------------
@dataclass
class HandTrack:
    pos: tuple = None
    t: float = 0.0
    speed: float = 0.0       # shoulders/s (smoothed)
    vx: float = 0.0          # shoulders/s, signed horizontal
    armed: bool = True
    last_fire: float = 0.0
    last_half: float = 0.0
    seen: float = 0.0

    def update(self, pos, now, shoulder_px):
        if self.pos is None or now - self.seen > 0.25:
            self.pos, self.t, self.seen = pos, now, now
            self.speed = self.vx = 0.0
            return
        dt = max(1e-3, now - self.t)
        dx, dy = pos[0] - self.pos[0], pos[1] - self.pos[1]
        if math.hypot(dx, dy) > 1.3 * shoulder_px:
            # hand "teleported" (left/right label swap or re-detection): restart, don't count it
            self.pos, self.t, self.seen = pos, now, now
            self.speed = self.vx = 0.0
            return
        inst = min(MAX_SPEED, math.hypot(dx, dy) / shoulder_px / dt)
        ivx = max(-MAX_SPEED, min(MAX_SPEED, dx / shoulder_px / dt))
        a = SPEED_SMOOTH
        self.speed = a * self.speed + (1 - a) * inst
        self.vx = a * self.vx + (1 - a) * ivx
        self.pos, self.t, self.seen = pos, now, now


# ---------------- HUD helpers ----------------
def tag(frame, text, x, y, fg=(235, 235, 235), bg=(30, 30, 30), scale=0.5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), b = cv2.getTextSize(text, font, scale, 1)
    cv2.rectangle(frame, (x, y), (x + tw + 14, y + th + b + 10), bg, -1)
    cv2.rectangle(frame, (x, y), (x + tw + 14, y + th + b + 10), (90, 90, 90), 1)
    cv2.putText(frame, text, (x + 7, y + th + 5), font, scale, fg, 1, cv2.LINE_AA)
    return tw + 14


def corner_box(frame, x0, y0, x1, y1, color, label):
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
    L = max(10, (x1 - x0) // 6)
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + sx * L, cy), color, 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + sy * L), color, 3, cv2.LINE_AA)
    tag(frame, label, x0, max(0, y0 - 28), scale=0.5)


def speed_bar(frame, x, y, w, h, value, trigger):
    cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 40, 40), -1)
    frac = min(1.0, value / METER_MAX)
    col = (60, 200, 255) if value >= trigger else (120, 230, 80)
    cv2.rectangle(frame, (x, y), (x + int(w * frac), y + h), col, -1)
    tx = x + int(w * min(1.0, trigger / METER_MAX))
    cv2.line(frame, (tx, y - 4), (tx, y + h + 4), (240, 240, 240), 2)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (110, 110, 110), 1)


# ---------------- main ----------------
def main():
    global TRIGGER_SPEED
    hand_model = HERE / "models" / "hand_landmarker.task"
    pose_model = HERE / "models" / "pose_landmarker_lite.task"
    for m in (hand_model, pose_model):
        if not m.exists():
            sys.exit(f"missing model file: {m}")

    # Both models run asynchronously (LIVE_STREAM) so the window stays smooth
    # even though hand tracking takes ~45 ms per frame on CPU.
    latest = {"hands": None, "hands_ts": -1, "pose_d": None}

    def on_hands(result, image, ts_ms):
        latest["hands"], latest["hands_ts"] = result, ts_ms

    def on_pose(result, image, ts_ms):
        if result.pose_landmarks:
            lm = result.pose_landmarks[0]
            ls, rs = lm[11], lm[12]
            if min(ls.visibility or 1, rs.visibility or 1) > 0.5:
                latest["pose_d"] = (ls.x - rs.x, ls.y - rs.y)

    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_model)),
        running_mode=vision.RunningMode.LIVE_STREAM, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4, result_callback=on_hands))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model)),
        running_mode=vision.RunningMode.LIVE_STREAM, num_poses=1, result_callback=on_pose))

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        sys.exit("could not open the webcam")

    sounds = Sounds()
    tracks = {"Left": HandTrack(), "Right": HandTrack()}
    pops: list[Pop] = []
    boxes = []                 # what to draw for the latest hand result
    dabs = half = 0
    last_huss = 0.0
    best = 0.0
    shoulder_px = None
    t0 = time.time()
    last_ts = -1
    done_ts = -1
    frame_i = 0
    fps, fps_t, fps_n = 0.0, time.time(), 0

    win = "Huss Tracking"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CAM_W, CAM_H)
    fullscreen = False
    print("Ready. Swipe your hands fast! (Q to quit)")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera frame failed")
            break
        frame = cv2.flip(frame, 1)                  # mirror view
        H, W = frame.shape[:2]
        now = time.time()
        ts = int((now - t0) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hands.detect_async(img, ts)                 # busy frames are dropped by mediapipe
        if frame_i % 30 == 0:                       # shoulders barely change: ~1x per second
            pose.detect_async(img, ts)
        frame_i += 1

        if latest["pose_d"] is not None:
            dx, dy = latest["pose_d"]
            d = math.hypot(dx * W, dy * H)
            if d > 20:
                shoulder_px = d if shoulder_px is None else 0.7 * shoulder_px + 0.3 * d
            latest["pose_d"] = None

        hres, hts = latest["hands"], latest["hands_ts"]
        if hres is not None and hts != done_ts:
            done_ts = hts
            t_cap = t0 + hts / 1000.0                # when that frame was captured
            boxes = []
            for i, lms in enumerate(hres.hand_landmarks or []):
                raw = hres.handedness[i][0].category_name if hres.handedness else "Right"
                # we feed a mirrored image, so mediapipe's label is flipped
                label = "Left" if raw == "Right" else "Right"
                xs = np.array([p.x for p in lms]) * W
                ys = np.array([p.y for p in lms]) * H
                box = (int(xs.min()) - 12, int(ys.min()) - 12, int(xs.max()) + 12, int(ys.max()) + 12)
                boxes.append((label, box))
                center = (float(xs.mean()), float(ys.mean()))

                # scale: shoulders if we have them, else estimate from hand size
                palm = math.hypot(xs[0] - xs[9], ys[0] - ys[9])
                est = max(30.0, palm * 3.2)
                # trust the shoulders only if they agree roughly with the hand size
                scale = shoulder_px if shoulder_px and 0.5 * est < shoulder_px < 2.5 * est else est

                tr = tracks.setdefault(label, HandTrack())
                tr.update(center, t_cap, scale)

                if tr.speed < TRIGGER_SPEED * REARM_RATIO:
                    tr.armed = True

                if (tr.armed and tr.speed >= TRIGGER_SPEED and now - tr.last_fire > COOLDOWN
                        and now - last_huss > GLOBAL_GAP):
                    tr.armed = False
                    tr.last_fire = now
                    last_huss = now
                    dabs += 1
                    best = max(best, tr.speed)
                    strength = min(1.0, (tr.speed - TRIGGER_SPEED) / TRIGGER_SPEED)
                    sounds.play(strength)
                    direction = "right" if tr.vx > 0 else "left"
                    mps = tr.vx * SHOULDER_METRES
                    print(f"HUSS! {direction} swipe  /  {tr.speed:4.1f} shoulders/s  /  {mps:+.1f} m/s")
                    # throw the word out in the direction of the swipe
                    side = 1 if tr.vx >= 0 else -1
                    pops.append(Pop(
                        x=center[0] + side * random.uniform(60, 160),
                        y=center[1] + random.uniform(-60, 40),
                        vx=side * random.uniform(30, 90), vy=random.uniform(-70, -30),
                        color=random.choice(POP_COLORS),
                        angle=random.uniform(-18, 18),
                        size=random.uniform(1.6, 2.2) * (W / 1280)))
                elif tr.armed and tr.speed >= TRIGGER_SPEED * 0.7 and now - max(tr.last_fire, tr.last_half) > 0.6:
                    half += 1
                    tr.last_half = now  # don't count the same near-miss twice

        max_speed = max((tr.speed for tr in tracks.values() if now - tr.seen < 0.3), default=0.0)
        for label, (x0, y0, x1, y1) in boxes:
            color = LEFT_COLOR if label == "Left" else RIGHT_COLOR
            corner_box(frame, max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1), color, label)

        pops = [p for p in pops if draw_pop(frame, p, now)]

        # HUD
        tag(frame, "HUSS TRACKING", 16, 14)
        tag(frame, f"HUSS {dabs:02d}  /  HALF {half:02d}  /  BEST {best:.1f} SHOULDERS/S", 16, 44)
        fps_n += 1
        if now - fps_t > 0.5:
            fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        tag(frame, f"{fps:4.1f} FPS", W - 110, 14)

        tag(frame, "WRIST SPEED", 16, H - 70)
        speed_bar(frame, 16, H - 34, 220, 14, max_speed, TRIGGER_SPEED)
        status = "MUTED" if sounds.muted else ("NO SOUND" if not sounds.ok else "READY")
        tag(frame, f"{status}  /  Q TO EXIT  /  +/- {TRIGGER_SPEED:.1f}", 250, H - 42)
        if shoulder_px is None:
            tag(frame, "step back so your shoulders are in view", 16, 78, fg=(80, 220, 255))

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('f'), ord('F')):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key in (ord('m'), ord('M')):
            sounds.muted = not sounds.muted
        elif key in (ord('+'), ord('=')):
            TRIGGER_SPEED = min(10.0, TRIGGER_SPEED + 0.25)
        elif key in (ord('-'), ord('_')):
            TRIGGER_SPEED = max(1.0, TRIGGER_SPEED - 0.25)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    pose.close()
    print(f"bye! {dabs} huss, best {best:.1f} shoulders/s")


if __name__ == "__main__":
    main()
