"""Where will the bottle be half a second from now?

The 2024 tracker printed "probably moving left/right at N px/s" from the
difference between two consecutive box centres. Box centres jitter, so that
number jitters. This script replays the same problem with known ground
truth and compares three predictors.

The motion is a hand waving a bottle: a sum of slow sinusoids at 30 fps.
The tracker sees it with Gaussian centre jitter (CSRT-like, 3 px) and
loses it for a frame now and then.

    python -m halfasecond.run         # prints the table, writes assets/*.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FPS = 30
SECONDS = 60
JITTER_PX = 3.0
DROPOUT = 0.05
HORIZONS = np.arange(1, 31)  # frames ahead: 33 ms … 1 s
ASSETS = Path(__file__).resolve().parent.parent / "assets"


def hand_motion(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(SECONDS * FPS) / FPS
    xy = np.zeros((t.size, 2))
    for axis, amp in ((0, 180.0), (1, 70.0)):
        for _ in range(4):
            f = rng.uniform(0.05, 0.6)
            xy[:, axis] += amp / 2 * rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    return xy + np.array([320.0, 240.0])


def observe(truth: np.ndarray, rng: np.random.Generator):
    z = truth + rng.normal(0, JITTER_PX, truth.shape)
    seen = rng.random(len(truth)) > DROPOUT
    return z, seen


def last_delta(z, seen, h):
    """2024: velocity = this centre minus the previous one."""
    out = np.full_like(z, np.nan)
    prev = None
    for k in range(len(z)):
        if not seen[k]:
            prev = None
            continue
        if prev is not None:
            out[k] = z[k] + (z[k] - z[prev]) * h / (k - prev)
        prev = k
    return out


def moving_average(z, seen, h, n=8):
    out = np.full_like(z, np.nan)
    idx = []
    for k in range(len(z)):
        if seen[k]:
            idx = (idx + [k])[-n:]
        if len(idx) >= 3 and idx[-1] == k:
            ks = np.array(idx)
            v = np.polyfit(ks, z[ks], 1)[0]  # least-squares slope over the window
            out[k] = z[k] + v * h
    return out


def kalman(z, seen, h, q=600.0):
    """Constant-velocity Kalman filter per axis; coasts through dropouts."""
    dt = 1.0 / FPS
    F = np.array([[1, dt], [0, 1]])
    Q = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    R = JITTER_PX**2
    out = np.full_like(z, np.nan)
    for ax in range(2):
        x = np.array([z[0, ax], 0.0])
        P = np.diag([R, 1e4])
        for k in range(len(z)):
            if k:
                x = F @ x
                P = F @ P @ F.T + Q
            if seen[k]:
                S = P[0, 0] + R
                K = P[:, 0] / S
                x = x + K * (z[k, ax] - x[0])
                P = P - np.outer(K, P[0, :])
            if k > 10:
                out[k, ax] = x[0] + x[1] * h * dt
    return out


PREDICTORS = {
    "last two frames (2024)": last_delta,
    "least-squares, 8 frames": moving_average,
    "constant-velocity Kalman": kalman,
}
COLORS = ["#8a8a8a", "#c2571a", "#1f4e8c"]


def error_px(pred, truth, h):
    valid = ~np.isnan(pred[:-h, 0])
    d = pred[:-h][valid] - truth[h:][valid]
    return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))


def direction_flips(z, seen):
    """How often does the 2024 left/right verdict flip between consecutive frames?"""
    dx = np.diff(z[:, 0])
    ok = seen[1:] & seen[:-1]
    s = np.sign(dx[ok])
    return float(np.mean(s[1:] != s[:-1]))


def tune_q() -> float:
    """Pick the Kalman process noise on a *different* trajectory (seed 7),
    scored at the half-second horizon. The test run below never sees it."""
    rng = np.random.default_rng(7)
    truth = hand_motion(rng)
    z, seen = observe(truth, rng)
    grid = np.logspace(2, 7, 26)
    return float(min(grid, key=lambda q: error_px(kalman(z, seen, 15, q), truth, 15)))


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    q = tune_q()
    PREDICTORS["constant-velocity Kalman"] = lambda z, seen, h: kalman(z, seen, h, q)
    rng = np.random.default_rng(42)
    truth = hand_motion(rng)
    z, seen = observe(truth, rng)
    print(f"Kalman process noise q = {q:.3g} px^2/s^3 (tuned on seed 7)")

    err = {name: [error_px(f(z, seen, h), truth, h) for h in HORIZONS] for name, f in PREDICTORS.items()}

    plt.rcParams.update({"font.family": "DejaVu Sans Mono", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for (name, e), c in zip(err.items(), COLORS):
        ax.plot(HORIZONS / FPS * 1000, e, color=c, lw=2.2, label=name)
    ax.axvline(500, color="k", lw=0.8, alpha=0.35)
    ax.text(510, max(max(v) for v in err.values()) * 0.92, "half a second", fontsize=8, alpha=0.6)
    ax.set_xlabel("how far ahead (ms)")
    ax.set_ylabel("RMS prediction error (px)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "error_vs_horizon.png")
    plt.close(fig)

    # Three seconds of the path, predicted 1/6 s and 1/2 s ahead.
    a, b = 600, 690
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150, sharey=True)
    for ax, h in zip(axes, (5, 15)):
        ax.plot(truth[a:b, 0], truth[a:b, 1], color="k", lw=2.5, label="where it actually went")
        for (name, f), c in zip(PREDICTORS.items(), COLORS):
            if name.startswith("least"):
                continue
            p = f(z, seen, h)
            ax.plot(p[a - h:b - h, 0], p[a - h:b - h, 1], color=c, lw=1.2, label=name)
        ax.set_title(f"predicted {h / FPS * 1000:.0f} ms early", fontsize=10, loc="left")
        ax.set_xlabel("x (px)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("y (px)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "three_seconds.png")
    plt.close(fig)

    print("ahead_ms  " + "  ".join(f"{k:>26}" for k in err))
    for i, hh in enumerate(HORIZONS):
        if hh in (1, 3, 5, 10, 15, 20, 30):
            print(f"{hh / FPS * 1000:8.0f}  " + "  ".join(f"{e[i]:23.1f} px" for e in err.values()))
    print(f"2024 left/right verdict flips on {direction_flips(z, seen) * 100:.0f}% of consecutive frames")


if __name__ == "__main__":
    main()
