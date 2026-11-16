# half-a-second

**Where will the bottle be half a second from now?**

In March 2024 I pointed YOLOv7 and a CSRT tracker at a water bottle and had
the webcam window narrate what it saw: *"Probably move to right with speed of
412.07 px/s"*. It felt like prediction. It was subtraction: this frame's box
centre minus the last one, divided by the time between them.

Box centres jitter. So the narration jittered too, and so did any "prediction"
built on it. This repo replays that problem with known ground truth and asks
two honest questions: **how wrong was that, and how far ahead can anyone see?**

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

And the narration: the 2024 left/right verdict **flipped on 17 % of consecutive
frames**. Roughly every sixth frame the window changed its mind about which way
a steadily moving bottle was going.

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
python -m halfasecond.run      # ~5 s, prints the table, rewrites assets/*.png
```

## The original

`origin/` holds the 2024 webcam script with its own pinned `requirements.txt`.
It needs the YOLOv7 repository and `yolov7.pt` placed next to it:

```bash
cd origin
git clone https://github.com/WongKinYiu/yolov7
curl -LO https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt
pip install -r requirements.txt && python main.py
```

Both used to be committed into this repo; they're upstream's to host.
