# View-Angle Coverage of RE10K and DL3DV

Date: 2026-11-26. Question: how far apart are the camera viewing directions inside a scene and between the
context and target views we evaluate on? Can either dataset test reconstruction of a whole room seen from a
new angle?

## Method

- Viewing direction of a frame = camera optical axis (+z in OpenCV) in world coordinates.
- Angle between two frames = angle between their viewing directions. Roll around the optical axis and pure
  translation are not counted (RE10K poses have arbitrary scale).
- Per scene: median per-frame step, median angle between frames 45 apart, rotation summed along the path,
  and **max spread** = largest angle over all frame pairs. Tables show the distribution over scenes.
- Eval indices: per scene the largest angle between context views, per target the angle to its nearest
  context view, and the share of targets outside the context frame range (extrapolation in time).
- RE10K from the raw pose files (`RealEstate10K/{train,test}/*.txt`, full release). DL3DV from
  `transforms.json` (`DL3DV/benchmark`, `DL3DV/480P/{1K,2K,3K}`), same conversion as the upstream converter.
- Scripts: `scripts/view_angles_re10k.py <eval index...>`, `scripts/view_angles_dl3dv.py <asset index...>`
  (CPU only, ~2 min / ~10 min).

## Scenes

| Metric (median over scenes, p90 in brackets) | RE10K train (71,536) | RE10K test (7,708) | DL3DV train 1K-3K (3,000) | DL3DV benchmark (141) |
|---|---|---|---|---|
| Frames per scene | 115 (279) | 117 (279) | 336 (393) | 345 (401) |
| Per-frame rotation step | 0.2° (0.4°) | 0.1° (0.4°) | 1.2° (2.8°) | 1.2° (2.7°) |
| Rotation 45 frames apart | 6.0° (17.7°) | 5.9° (17.8°) | 40.5° (97.4°) | 42.5° (106.9°) |
| Rotation summed along path | 18.6° (65.8°) | 18.6° (66.5°) | 467° (1,191°) | 468° (1,179°) |
| **Max view-direction spread** | **16.5° (59.4°)** | **16.5° (59.7°)** | **140.7° (179.7°)** | **148.3° (179.7°)** |
| Scenes with spread ≥ 90° / ≥ 170° | 3.2% / 0.0% | 3.2% / 0.0% | 77.5% / 29.9% | 77.3% / 29.1% |

RE10K frames are 30 fps video frames, so a RE10K scene is a 4-9 s clip. DL3DV frames are subsampled from a
walk around the whole scene, so one DL3DV frame step is a much larger camera move.

## Eval Indices

| Index | Scenes | Max angle between context views, median (p90) | Target → nearest context, median (p90) | Targets outside context range |
|---|---|---|---|---|
| RE10K upstream `evaluation_index_re10k.json` (2 views) | 6,474 | 8.4° (24.5°) | 1.3° (6.7°) | 0% |
| RE10K `a2_val200` (2 views) | 200 | 7.8° (24.8°) | 1.3° (6.1°) | 0% |
| RE10K `a2_val200_6v` (6 views) | 200 | 9.0° (25.2°) | 0.3° (1.6°) | 0% |
| DL3DV `distance_10_ctx_2v_tgt_4v` (2 views) | 140 | 4.3° (14.2°) | 0.9° (3.9°) | 4.6% |
| DL3DV `distance_50_ctx_2v_video_0_50` (2 views) | 140 | 45.1° (101.4°) | 7.1° (30.5°) | 2.5% |
| DL3DV `distance_50_ctx_6v_video_0_50` (6 views) | 140 | 45.1° (101.7°) | 1.7° (7.6°) | 2.1% |
| DL3DV `distance_100_ctx_12v_video` (12 views) | 140 | 97.4° (165.5°) | 1.9° (7.3°) | 0% |

## Conclusions

- RE10K scenes barely rotate (median spread 16.5°, no scene ≥ 170°), and every RE10K eval target lies between
  its context views, 1-2° from one of them. RE10K measures interpolation between close views only.
- DL3DV scenes cover the surroundings: median spread 141-148°, 30% of scenes look in nearly opposite
  directions. DL3DV train and benchmark have the same statistics.
- DL3DV eval indices with a 50- or 100-frame context span cover 45-97° (median) between context views, so
  they test larger baselines. The 2-view `distance_50` index leaves targets 7° (median) and up to 30° (p90)
  from the nearest context view, the closest thing to a new-angle test among the existing indices.
- Even DL3DV with 6-12 views keeps targets near a context view (median ~2°). A real "unseen angle" test needs
  a new index with targets held out from a range of viewing directions.
