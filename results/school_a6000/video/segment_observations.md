# Rollercoaster sequence

Both models processed frames 0–69 of the pinned official clip at 24 FPS on the school RTX A6000. Each color map uses a single minimum and maximum computed from the corresponding model's complete clip. The 960 × 540 source was resized to 640 × 360, and both networks received 518 × 294 inputs (width × height). DA V2 ran frame by frame. Offline VDA used 32-frame windows with 10 overlapping frames.

- **Frames 0–16.** Both maps resolve the train against the sky, the arc of the near rail, and the support rods. Small gaps between the riders become harder to distinguish than in RGB. As the camera pans, the inferred color along the left-hand rail changes in both maps.
- **Frames 23–26.** The orange rail entering from the left edge is visible in all four frames. DA V2's rendered rail darkens at frame 24 and brightens again over the next two frames. VDA renders the same section with a smaller color change.
- **Frames 48–64.** The train descends the right-hand curve and passes behind diagonal support rods. Both models preserve the train silhouette and the broad rail trajectory. The individual riders and cars merge visually around the crossings, limiting what the depth maps reveal about their relative positions.

The four-frame observation can be checked in the arrays. In each 640 × 360 RGB frame, use the window `x=8:60, y=40:220` and retain the orange rail pixels with OpenCV HSV thresholds `H<25, S>120, V>140`. The values below are median predictions after each model's fixed clip-wide normalization.

| Frame (zero-based) | Orange pixels | DA V2 | VDA |
|---:|---:|---:|---:|
| 23 | 353 | 0.585 | 0.540 |
| 24 | 352 | 0.526 | 0.538 |
| 25 | 310 | 0.576 | 0.540 |
| 26 | 294 | 0.632 | 0.554 |

Camera motion changes which physical rail points enter the window. This example documents the displayed color change on one visible structure. No temporal ground truth is available.

The application video uses VDA's relative-depth 85th percentile as its near-focus threshold, a smooth transition of 12% of the clip range, and a Gaussian blur with a nine-pixel standard deviation. Both 1920 × 398 exports independently decoded to 70 frames at 24 FPS. The input hash, fixed ranges, output hashes, and full-precision rail samples are in [audit.json](audit.json).
