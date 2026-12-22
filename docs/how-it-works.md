# How it works

```mermaid
flowchart TD
    A[Clip] --> B[Decode at 960 px wide, brightness only]
    B --> C[Structure: edges over local brightness]
    C --> D{Does the shot register to one still picture?}
    D -- yes: lock mode --> E[Match each frame to the shot's median picture]
    D -- no: track mode --> F[Match each frame to the one before]
    G[Sony gyro and sensor shift] --> H
    F --> H[Camera path]
    H --> I[Plan a smooth path inside the crop budget]
    E --> J[One warp per frame, at full size]
    I --> J
    J --> K[Lock mode: de-blur from crisper neighbours]
    K --> L[ProRes 422 HQ]
```

## Matching under stage lighting

Most stabilisers match brightness, and stage lighting changes brightness faster than the camera moves. gigsteady matches
edge strength divided by local brightness, so haze, beams and level changes mostly cancel ([`prep.py`](../src/gigsteady/prep.py)).
Frames are aligned with OpenCV's ECC, a dense fit of shift and rotation. Each fit has a correlation, and a poor one is
never used: that frame is filled in from its neighbours, or from the gyro.

## Lock mode

A fixed camera has one right answer: the set doesn't move. So each frame is registered to a reference, not to the frame
before, and errors can't add up ([`lock.py`](../src/gigsteady/lock.py)).

- **Reference:** the median of the shot's frames. People and lights move; the set stays.
- **Mask:** the quarter of the picture that is most textured and least changing, such as drum hardware, stands and screen edges.
- **Lighting states:** a shot that flips between two light levels gets a reference for each. They are tied by the fact that
  the camera is fixed, because matching a bright reference to a dark one was wrong by 3.6 px and the picture hopped at
  every flip.
- **Long shots:** each reference uses at most 600 frames, evenly spread, so memory doesn't grow with a second stack of frames.

## Track mode

The steps between frames add up to the camera's path. The plan is the L1-optimal path of
[Grundmann, Kwatra and Essa (2011)](https://research.google/pubs/auto-directed-video-stabilization-with-robust-l1-optimal-camera-paths/):
still, constant-speed and gently easing sections, with a hard limit on how far it may leave the real path. The limit comes
from the crop budget ([`paths.py`](../src/gigsteady/paths.py)).

## Gyro

Sony's gyro and sensor-shift (IBIS) data say how the camera moved whatever the light does. They don't say how that looks
in pixels, so gigsteady fits one to the other ([`gyro/`](../src/gigsteady/gyro)).

- On a shot that tracks well, the picture supplies the slow part of the path and the gyro the fast part.
- In a close-up, the picture follows the performer. A batch fits each camera file on the shots that track well and scales
  the fit to each shot's focal length. When picture and gyro then differ by more than 20 px a step (at 4K), only the gyro
  is used, and the report says `"gyro": "gyro-only"`.

On one guitar close-up, following the picture alone took the background's shake from 10.2 px to 16.6 px. With the batch's
calibration it fell to 4.5 px.

## De-blur

Stabilising a frame doesn't remove the blur it was shot with, and a sharp set that goes soft on every kick drum looks
worse once it holds still. In lock mode each soft frame is blended with its crisper neighbours, aligned to a fraction of a
pixel ([`fusion.py`](../src/gigsteady/fusion.py)). An area where anything moves is left alone. Movement is judged
against local contrast as well as brightness, because people behind haze change the brightness very little.

## Colour

BT.709 conversion between 10-bit 4:2:2 and RGB is done in numpy, because ffmpeg's range arithmetic is about one 10-bit code
off ([`colour.py`](../src/gigsteady/colour.py)). Sources in other formats are converted by ffmpeg.
