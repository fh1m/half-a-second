# half-a-second

**Where will the bottle be half a second from now?**

![March 2024: the tracker narrating a bottle](assets/original/demo-2024.gif)

In March 2024 I pointed YOLOv7 and a CSRT tracker at a water bottle and had
the webcam window narrate what it saw: *"Probably move to right with speed of
98.41 px/s"*. It felt like prediction. It was subtraction: this frame's box
centre minus the last one, divided by the time between them.

Box centres jitter. So the narration jittered too, and so did any "prediction"
built on it. This repo asks two honest questions: **how wrong was that, and
how far ahead can anyone see?** It answers them twice: once in simulation,
where the truth is known, and once on the actual 2024 recording.

![RMS prediction error against look-ahead time for three predictors](assets/error_vs_horizon.png)

## Setup

The motion is a hand waving a bottle: four slow sinusoids per axis at 30 fps.
The tracker reports it with 3 px of centre jitter (about what CSRT gave me on a
webcam) and loses it on 5 % of frames. Three predictors guess where the bottle
will be *h* frames later:

- **last two frames (2024).** Velocity = difference of consecutive centres.
- **least squares over 8 frames.** Fit a line through recent centres, take its slope.
- **constant-velocity Kalman filter.** Its process noise is tuned on a *different*
  trajectory, so it doesn't get to study for the test.

## Results

| look-ahead | last two frames | least squares | Kalman |
|---:|---:|---:|---:|
| 33 ms | 9.5 px | 6.0 px | **5.5 px** |
| 167 ms | 35.9 px | 28.2 px | **22.1 px** |
| 333 ms | 79.8 px | 75.4 px | **61.4 px** |
| 500 ms | 138.6 px | 139.1 px | **118.9 px** |
| 1 s | 378.0 px | 375.4 px | **351.2 px** |

![The true path with predictions made 167 ms and 500 ms early](assets/three_seconds.png)

And the narration: in simulation the 2024 left/right verdict **flipped on 17 %
of consecutive frames**. Roughly every sixth frame the window changed its mind
about which way a steadily moving bottle was going.

## The same question, asked of the real 2024 video

The demo recording above draws CSRT's box in pure blue, and nothing else in
my room is that blue. So the bottle's actual 2024 track can be read straight
back off the pixels: 35 s at 30 Hz, box visible in 92 % of samples.
[`halfasecond/replay.py`](halfasecond/replay.py) does that, then runs the same
Kalman filter over it.

![The real 2024 track, and the left/right verdict before and after filtering](assets/replay_2024.png)

| on the real 2024 track | verdict flips between samples |
|---|---:|
| 2024: sign of the last difference | **19 %** |
| Kalman + "still" below 40 px/s | **11 %** |

The simulation guessed 17 %. Reality said 19 %. A model close enough to be
useful, wrong enough to stay humble.

## The tracker, fixed

[`halfasecond/live.py`](halfasecond/live.py) is the 2024 loop rebuilt with
what the analysis says: filter first, then speak.

- The box centre goes through a constant-velocity Kalman filter before anyone
  says "left" or "right".
- **"Still" is an answer.** Below 1/16 of the frame width per second, the verdict
  is "still" instead of a coin flip.
- A ghost circle shows where the filter expects the bottle **half a second from now**.
- **Trackers drift; detectors don't.** YOLOv8 re-seeds the tracker every 5
  frames. Without that, CSRT wandered off the bottle and spent the rest of the
  2024 recording tracking my wall.

![The fixed loop on the 2024 recording: bottle tracked, verdict "still"](assets/live_2024_rerun.png)

Run on the 2024 recording, its verdict changes on **16 %** of moving frames,
against 19 % for the 2024 narration. Better, and not done: every re-seed makes
the box jump a little, and the filter reads each jump as motion. The next fix is
to feed detections into the filter as measurements instead of resetting the
tracker. That's in the issues, not the README.

## What I take from it

- **Filtering is the cheap win.** Close in, the Kalman filter cuts the error by
  about 40 % over raw differencing for a handful of multiplies per frame.
- **Half a second is a long time for a hand.** Past about 150 ms every
  constant-velocity model is wrong in the same way: hands don't move at
  constant velocity. At 500 ms the best predictor is still off by ~120 px
  in a 640 px frame. Better filtering can't fix that. Only a better *model of
  the thing moving* can.
- That second point is the whole game in robotics. An AUV tracking a gate
  doesn't need to predict a hand, it needs to predict *itself*, and its own
  dynamics are knowable. That's where this line of thinking went next.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m halfasecond.run      # ~5 s, the simulation, rewrites assets/*.png
python -m halfasecond.replay   # ~15 s, the real 2024 recording

pip install ultralytics       # for the live loop's detector (YOLOv8, CPU is fine)
python -m halfasecond.live     # webcam
python -m halfasecond.live --video clip.mp4 --headless --out annotated.mp4
```

## The original

`origin/` holds the 2024 webcam script with its own pinned `requirements.txt`,
and [`README-2024.md`](README-2024.md) its README, with the screenshots
"tested in different lighting conditions". It needs the YOLOv7 repository and
`yolov7.pt` placed next to it:

```bash
cd origin
git clone https://github.com/WongKinYiu/yolov7
curl -LO https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt
pip install -r requirements.txt && python main.py
```

Both used to be committed into this repo; they're upstream's to host.


## Licence

[MIT](LICENSE) for my code. YOLOv7 and YOLOv8 are other people's, under the GPL and the AGPL. If you ship something that uses them, their licences count.
