import cv2
import time
import math
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import random

# ---------- FUNCTIONS ----------
def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def point_on_circle(cx, cy, r, angle):
    x = int(cx + r * math.cos(angle))
    y = int(cy + r * math.sin(angle))
    return (x, y)


def draw_shield(frame, cx, cy, size, t):
    radius = int(size * 1.2)
    speed = 0.2

    cv2.circle(frame, (cx, cy), radius, (0, 0, 255), 4)

    corners = []
    for i in range(6):
        angle = t * speed + i * 2 * math.pi / 6
        corners.append(point_on_circle(cx, cy, radius, angle))
    cv2.polylines(frame, [np.array(corners)], True, (80, 80, 255), 2)

    for i in range(3):
        cv2.line(frame, corners[i], corners[i + 3], (80, 80, 255), 2)

    # steady white centre
    glow = np.zeros_like(frame)
    cv2.circle(glow, (cx, cy), max(1, int(size * 0.15)), (255, 255, 255), -1)
    glow = cv2.GaussianBlur(glow, (0, 0), max(1.0, size * 0.10))
    frame[:] = cv2.add(frame, glow)
    cv2.circle(frame, (cx, cy), max(1, int(size * 0.06)), (255, 255, 255), -1)


def draw_fire_glow(frame, hand, size, t):
    h, w, _ = frame.shape
    sw, sh = w // 8, h // 8
    s = size / 8

    points = np.array([(int(p.x * sw), int(p.y * sh)) for p in hand])
    outline = cv2.convexHull(points)

    flicker = 0.9 + 0.1 * math.sin(t * 9)
    glow = np.zeros((sh, sw, 3), dtype=np.uint8)

    cv2.polylines(glow, [outline], True, (0, 70, 255),
                  max(1, int(s * 0.7 * flicker)))
    cv2.polylines(glow, [outline], True, (0, 210, 255),
                  max(1, int(s * 0.25 * flicker)))

    glow = cv2.GaussianBlur(glow, (0, 0), max(1.0, s * 0.15))
    glow = cv2.resize(glow, (w, h))
    frame[:] = cv2.add(frame, glow)
def add_sparks(sparks, hand, size, w, h):
    for _ in range(4):                              # 4 new sparks per frame
        p = random.choice(hand)                     # pick a hand point
        x = p.x * w + random.uniform(-8, 8)
        y = p.y * h + random.uniform(-8, 8)
        vx = random.uniform(-1.5, 1.5)              # sideways speed
        vy = -random.uniform(0.04, 0.10) * size     # negative = upwards
        life = random.randint(8, 20)                # lasts 8 to 20 frames
        sparks.append([x, y, vx, vy, life])

#sparks above closed fist
def update_sparks(frame, sparks):
    alive = []
    for x, y, vx, vy, life in sparks:
        x += vx                                     # move
        y += vy
        life -= 1                                   # get older
        if life > 0:
            color = (0, 220, 255) if life > 10 else (0, 80, 255)
            radius = 6 if life > 10 else 4
            cv2.circle(frame, (int(x), int(y)), radius, color, -1)
            alive.append([x, y, vx, vy, life])
    sparks[:] = alive                               # keep only living sparks

# ---------- SETUP ----------
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev = time.monotonic()

#sparks
sparks = []
# ---------- MAIN LOOP ----------
while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from camera")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = int(time.monotonic() * 1000)
    result = detector.detect_for_video(image, timestamp)

    h, w, _ = frame.shape

    for hand in result.hand_landmarks:
        count = 0
        for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            if distance(hand[tip], hand[0]) > distance(hand[joint], hand[0]):
                count += 1

        if count >= 3:
            state = "OPEN"
        elif count <= 1:
            state = "CLOSED"
        else:
            state = "..."

        cx = int(sum(hand[i].x for i in [0, 5, 9, 13, 17]) / 5 * w)
        cy = int(sum(hand[i].y for i in [0, 5, 9, 13, 17]) / 5 * h)
        size = int(math.hypot((hand[9].x - hand[0].x) * w,
                              (hand[9].y - hand[0].y) * h))

       
        if state == "OPEN":
            draw_shield(frame, cx, cy, size, time.monotonic())
       
        elif state == "CLOSED":
            draw_fire_glow(frame, hand, size, time.monotonic())
       
        elif state == "CLOSED":
            draw_fire_glow(frame, hand, size, time.monotonic())
            add_sparks(sparks, hand, size, w, h)


        cv2.putText(frame, f"{state} ({count})", (cx - 60, cy + size + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    update_sparks(frame, sparks)

    # FPS counter
    now = time.monotonic()
    fps = 1 / max(now - prev, 0.001)
    prev = now
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Arm Aura", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------- CLEANUP ----------
cap.release()
cv2.destroyAllWindows()
detector.close()