# Stereo results

Across the 15 Middlebury trainQ scenes, the school run gives a mean disparity MAE of **1.9862 px** and mean valid-prediction coverage of **75.2851%**. Each scene contributes one value to each average. MAE uses the intersection of finite, positive prediction and ground-truth disparities. Coverage divides that intersection by the number of finite, positive ground-truth pixels.

| Scene | MAE on overlap (px) | Valid coverage |
|---|---:|---:|
| Piano | 1.247 | 81.849% |
| PianoL | 6.622 | 58.144% |
| Jadeplant | 5.557 | 57.789% |
| Teddy | 0.708 | 81.546% |

Piano and PianoL have byte-identical left images and different right views. Right-image mean luminance falls from 95.9 to 81.4 on an 8-bit scale. In PianoL, invalid predictions extend across the rear wall, piano and bench. Jadeplant loses coverage through overlapping leaves and branches. Teddy recovers broad object surfaces while leaving holes along some silhouettes. The vertical invalid band at the left of each prediction reflects the disparity search range.

Quarter-resolution inputs retain each scene's own calibrated shape. The model divides OpenCV's signed fixed-point output by 16 to obtain disparity in pixels. Metric depth in metres uses `f_px * baseline_mm / (disparity_px + doffs_px) / 1000`. The audit recomputes all scores, depth conversions and invalid masks from the saved arrays. [Per-scene scores](per_scene.csv) · [Dimensions and audit](audit.json) · [Representative scenes](visualizations)
