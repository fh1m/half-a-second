"""Replay the real 2024 demo video and ask the same questions of real data.

assets/original/demo-2024.webm is a screen recording of the 2024 tracker.
CSRT's box is drawn in pure blue (BGR 255,0,0) and nothing else in my room
is that blue, so the box, and therefore the bottle's track, can be read
straight back off the pixels.

    python -m halfasecond.replay      # prints the numbers, writes assets/replay_2024.png
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run import FPS, kalman, tune_q

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "assets/original/demo-2024.webm"
ASSETS = ROOT / "assets"
SAMPLE_HZ = FPS  # the Kalman model assumes this rate


def extract_track():
    cap = cv2.VideoCapture(str(VIDEO))
    t_next, ts, centres = 0.0, [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t + 1e-9 < t_next:
            continue
        t_next = t + 1 / SAMPLE_HZ
        b, g, r = cv2.split(frame)
        blue = (b > 200) & (g < 60) & (r < 60)
        blue[: frame.shape[0] // 20] = False   # ignore the caption bar
        ys, xs = np.nonzero(blue)
        if len(xs) < 200:                        # no box this frame: tracker lost it
            ts.append(t); centres.append((np.nan, np.nan)); continue
        ts.append(t)
        centres.append(((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))
    return np.array(ts), np.array(centres, float)


def flips(signs: np.ndarray) -> float:
    s = signs[signs != 0]
    return float(np.mean(s[1:] != s[:-1])) if len(s) > 2 else float("nan")


def main() -> None:
    t, c = extract_track()
    seen = ~np.isnan(c[:, 0])
    print(f"{len(t)} samples at {SAMPLE_HZ} Hz over {t[-1]:.1f} s; box visible in {seen.mean() * 100:.0f}%")

    # The 2024 verdict: sign of the frame-to-frame x difference.
    dx = np.diff(c[:, 0])
    raw_sign = np.sign(dx[~np.isnan(dx)])

    # The fix: a constant-velocity Kalman filter, velocity sign with a dead band.
    zf = np.where(seen[:, None], c, 0.0)
    est = kalman(zf, seen, 0, tune_q())          # h=0: filtered position; q tuned on synthetic data
    vx = np.gradient(np.nan_to_num(est[:, 0]), 1 / SAMPLE_HZ)
    kf_sign = np.where(np.abs(vx) > 40, np.sign(vx), 0)[seen]  # 40 px/s: "not really moving"

    print(f"2024 left/right verdict flips on {flips(raw_sign) * 100:.0f}% of samples")
    print(f"Kalman + 40 px/s dead band flips on {flips(kf_sign) * 100:.0f}% of samples")

    plt.rcParams.update({"font.family": "DejaVu Sans Mono", "font.size": 10})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), dpi=150, sharex=True)
    a1.plot(t[seen], c[seen, 0], ".", ms=3, color="#999", label="box centre, read off the 2024 video")
    a1.plot(t, est[:, 0], color="#1f4e8c", lw=1.6, label="Kalman")
    a1.set_ylabel("x (px)")
    a1.legend(frameon=False, fontsize=8)
    a2.step(t[1:][~np.isnan(dx)], raw_sign, where="post", color="#b3261e", lw=0.9, label="2024: 'probably move to …'")
    a2.step(t[seen], kf_sign * 0.6, where="post", color="#1f4e8c", lw=1.4, label="Kalman + dead band (scaled)")
    a2.set_yticks([-1, 0, 1], ["left", "still", "right"])
    a2.set_xlabel("time in the 2024 recording (s)")
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "replay_2024.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
