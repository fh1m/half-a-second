"""The 2024 tracker, with the fix: filter first, then speak.

Same idea as origin/main.py (detect a bottle, track it, narrate where it's
going), with three changes:

  * the box centre goes through a constant-velocity Kalman filter;
  * the left/right verdict has a dead band, so a still bottle is "still";
  * a ghost marker shows where the filter thinks the bottle will be in 0.5 s.

Detection: YOLO from `ultralytics` if it is installed (class 39 = bottle),
otherwise you drag a box around the object on the first frame.

    python -m halfasecond.live                               # webcam
    python -m halfasecond.live --video clip.mp4 --roi 1200,380,190,500 --headless
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from .run import JITTER_PX

DEADBAND_WIDTHS_S = 0.0625  # "still" below 1/16 of the frame width per second (40 px/s at 640 px)
LOOKAHEAD_S = 0.5


class CV2D:
    """Constant-velocity Kalman filter for a point in the image, real dt."""

    def __init__(self, q: float = 2.5e6):
        self.q, self.x, self.P = q, None, None

    def step(self, z, dt):
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([JITTER_PX**2] * 2 + [1e4] * 2)
            return self.x
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.q * G @ G.T
        if z is not None:
            H = np.eye(2, 4)
            S = H @ self.P @ H.T + JITTER_PX**2 * np.eye(2)
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (np.asarray(z) - H @ self.x)
            self.P = (np.eye(4) - K @ H) @ self.P
        return self.x


def make_tracker():
    for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
        f = getattr(cv2, name, None) or getattr(getattr(cv2, "legacy", None), name, None)
        if f:
            return f()
    raise SystemExit("this OpenCV build has no single-object tracker")


def detect_bottle(frame):
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    detect_bottle.model = getattr(detect_bottle, "model", None) or YOLO("yolov8n.pt")
    r = detect_bottle.model(frame, classes=[39], verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    x1, y1, x2, y2 = r.boxes.xyxy[0].tolist()
    return int(x1), int(y1), int(x2 - x1), int(y2 - y1)


def verdict(vx, frame_w):
    return "still" if abs(vx) < DEADBAND_WIDTHS_S * frame_w else ("right" if vx > 0 else "left")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video")
    ap.add_argument("--roi", help="x,y,w,h for the first frame (skips detection and dragging)")
    ap.add_argument("--headless", action="store_true", help="no window; print a summary")
    ap.add_argument("--out", help="write the annotated video here")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into --video to begin")
    ap.add_argument("--redetect", type=int, default=5,
                    help="re-run the detector every N frames (0: never). Trackers drift; detectors don't.")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video if a.video else 0)
    if a.video and a.start:
        while cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 < a.start and cap.grab():
            pass
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("no frames")
    box = tuple(map(int, a.roi.split(","))) if a.roi else detect_bottle(frame)
    if box is None:
        box = tuple(map(int, cv2.selectROI("pick the bottle", frame, showCrosshair=True)))
        cv2.destroyWindow("pick the bottle")
    tracker = make_tracker()
    tracker.init(frame, box)
    kf = CV2D()
    writer, t_prev, verdicts, n = None, None, [], 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if a.video else cv2.getTickCount() / cv2.getTickFrequency()
        dt = 1 / 30 if t_prev is None else max(t - t_prev, 1e-3)
        t_prev = t
        fresh = detect_bottle(frame) if a.redetect and n % a.redetect == 0 else None
        if fresh is not None:  # a detection beats a drifting tracker: re-seed it
            tracker = make_tracker()
            tracker.init(frame, fresh)
            found, b = True, fresh
        else:
            found, b = tracker.update(frame)
        z = (b[0] + b[2] / 2, b[1] + b[3] / 2) if found else None
        x, y, vx, vy = kf.step(z, dt)
        v = verdict(vx, frame.shape[1])
        verdicts.append(v)

        if found:
            p1, p2 = (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3]))
            cv2.rectangle(frame, p1, p2, (255, 160, 0), 2)
        ghost = (int(x + vx * LOOKAHEAD_S), int(y + vy * LOOKAHEAD_S))
        cv2.circle(frame, (int(x), int(y)), 6, (0, 0, 255), -1)
        cv2.circle(frame, ghost, 14, (0, 0, 255), 2)
        cv2.line(frame, (int(x), int(y)), ghost, (0, 0, 255), 1)
        cv2.putText(frame, f"{v}  {np.hypot(vx, vy):5.0f} px/s  (circle: 0.5 s from now)",
                    (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if a.out:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(frame)
        if not a.headless:
            cv2.imshow("half-a-second", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    moving = [v for v in verdicts if v != "still"]
    flips = sum(1 for p, q in zip(moving, moving[1:]) if p != q)
    print(f"{len(verdicts)} frames; verdict changes between left/right: {flips} "
          f"({flips / max(len(moving) - 1, 1) * 100:.0f}% of moving frames)")


if __name__ == "__main__":
    main()
