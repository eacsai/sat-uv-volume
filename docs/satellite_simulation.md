# Simulating the satellite camera

How to render synthetic satellite images whose geometry matches the real CrossGeo satellite images and the labels of
this package: the camera to simulate, the lean measured on real images, the lean range the simulator samples, simulated
examples next to real images, and why a tilted orthographic camera alone is not enough.

The figures were made with analysis scripts that are not part of this repository (their footers name those scripts
and internal records). Their labels are in Chinese; each figure is described here in English. In the labels,
CrossGeo+ is the CrossGeo data used here and c3 is its corrected satellite pose. All simulated scenes are untextured
synthetic solids (boxes, or in the last column of `sim_vs_real_6_scenes.png` a real footprint extruded to roof
height); the sun in them is only for illustration.

## 1. The camera to simulate

The same affine "leaned" camera as `sat_uv.camera.SatelliteCamera`. A point at local East/North (E, N) metres and
h = U − h0 metres above the ground datum h0 appears at

```
col = (E − c_e + b_e + ℓ_e·h) / g + W/2
row = (−(N − c_n) − b_n − ℓ_n·h) / g + H/2
```

(continuous pixel coordinates from the top-left corner, pixel k spans [k, k+1), image right = East, up = North).

- ℓ = (ℓ_e, ℓ_n), the **lean**: how far a roof moves horizontally per metre of height (m/m). Every point is viewed
  along the same direction (ℓ_e, ℓ_n, −1): a parallel projection. The satellite is on the side opposite to ℓ. Here
  θ = atan|ℓ| is called the off-nadir angle; strictly it is the view angle from the vertical at the ground, and the
  off-nadir angle measured at a satellite is slightly smaller because the Earth is curved.
- b = (b_e, b_n): ground offset in metres (where ground content sits relative to the nominal placement).
- g: metres per pixel; W × H: image size; (c_e, c_n): the nominal image centre (the world point placed at the image
  centre when b = 0).

## 2. Lean measured on real satellite images

99 CrossGeo scenes, 3 satellite images per scene drawn at random (seed 1111) from the verified or corrected ones:
297 images. For each image, ℓ is found by a grid search (step 0.025, precision about ±0.05) that matches the image
against the UAV height surface of the same place. b is first fitted on ground pixels (h < 2 m), then re-estimated
once on all pixels with the fitted ℓ applied; the statistics below use that second estimate. Confidence tiers, fixed before
the results were looked at: **A** (172 images) measurable and consistent within 0.1 across at least two image
quadrants; **B** (60) measurable; **C** (65) not measurable (low buildings or weak signal; this is not ℓ = 0). A
scene's ℓ is the per-axis median of its A and B images: 92 scenes are measurable.

| | median | p10 | p90 | max |
|---|---|---|---|---|
| \|ℓ\|, 232 A+B images | 0.175 (9.9°) | 0.150 (8.5°) | 0.202 (11.4°) | 0.688 (34.5°) |
| \|ℓ\|, 92 scenes | 0.175 (9.9°) | 0.150 (8.5°) | 0.202 (11.4°) | 0.688 (34.5°) |

- Most scenes lean the same way: ℓ ≈ (0, 0.175), roofs shifted north by 0.175 m per metre of height, the satellite
  looking from the south (scene ℓ_e median 0, ℓ_n median 0.175).
- A few scenes lean much more: Hong Kong 0501 ℓ = (−0.225, 0.65), 34.5°, from its one tier-A image (its other two
  images are tier C); Budapest 0377 (−0.15, 0.575), 30.7°; Copenhagen 0515 (−0.15, 0.3875), 22.6°, which is the
  midpoint of its two tier-A images at 12.6° and 31.3°: images of one scene can disagree.
- One scene leans south: San Juan 1006 (−0.075, −0.175), 10.8°. Its three images (one tier A at 13.9° towards the
  southwest, two tier B at 9.0° and 12.1° towards the south-southwest) are low-signal fits, among the lowest fifth of
  the measurable images by fit gain. No measurable image leans east. Bern 1017 is almost nadir: (−0.05, 0.025), 3.2°.
- b relative to the street-view station's GPS position (290 images with a ground fit): |b| median 0.53 m, p90 1.20 m.

`lean_1_measured_scatter.png`: ℓ of all 297 images (green A, orange B, grey C, which is shown for completeness and is
not a measurement); black rings = the 92 scene medians; dotted circles = off-nadir angle.

![measured lean](figures/simulation/lean_1_measured_scatter.png)

`lean_2_measured_zoom.png`: the A and B images only, zoomed.

![measured lean, zoom](figures/simulation/lean_2_measured_zoom.png)

`lean_3_offnadir_hist.png`: off-nadir angle of the 232 A+B images (blue) and of the 92 scenes (black outline).

![off-nadir histogram](figures/simulation/lean_3_offnadir_hist.png)

`offset_b_measured.png`: b relative to the station GPS position, i.e. the centre of the raw satellite PNG (left), and
relative to the centre of the dataset's corrected satellite pose (right).

![measured b](figures/simulation/offset_b_measured.png)

## 3. Lean range used for simulation

Each simulated sample draws its camera as follows (not tuned):

| branch | share | lean ℓ | building |
|---|---|---|---|
| scene | 70% | one of the 92 measured scenes, uniformly; ℓ = its measured ℓ + U(−0.025, 0.025) on each axis | from that scene's measured buildings (the pooled list when it has fewer than 5) |
| generalisation | 30% | θ ~ U(0°, 15°), φ ~ U(0°, 360°) (direction the roofs move, clockwise from north); ℓ = tan θ · (sin φ, cos φ) | from the pooled list of all scenes |

Also: b ~ N(0, σ) on each axis with σ = 0.5 m (2.5 m with probability 10%); g ~ U(0.13, 0.28) m/px; the building's
length, width and height each × exp(U(−0.1, 0.1)), yaw ± 5°, except that near-square footprints (L < 1.15 W) and
small ones (L·W < 150 m²), whose rectangle yaw is unreliable, get a uniform yaw in 0–180°; L, W ≥ 6 m, H ≥ 3 m.
Building heights come from UAV height surfaces and are only a rough reference (in Hong Kong 0501 the median building
height moves between about 11 and 33 m with the hole-filling choice).

The range is the **union** of the two branches: the generalisation branch stays within 15°, while the scene branch
follows the measured scenes, up to 35.7° (Hong Kong ± 0.025). In 5000 draws (seed 1111) the off-nadir angle has
median 9.8°, p90 12.6°, p99 31.7°, max 35.6°; 2.7% of the draws are above 15°, all from the scene branch.

`lean_4_sampling_range.png`: left, the ℓ plane: orange squares = the scene branch (each measured scene ± 0.025), blue
disc = the generalisation branch (θ ≤ 15°), small dots = the 5000 draws, black rings = the measured scenes. Right, the
off-nadir angle of the draws stacked by branch (percent of all draws per 1° bin); black ticks at the bottom = the 92
measured scenes.

![lean sampling range](figures/simulation/lean_4_sampling_range.png)

## 4. Simulated examples

`sim_samples_01-10.png`, `sim_samples_11-20.png`: 20 consecutive samples of the sampler above (seed 1111, not
cherry-picked). Each sample: the 3D box (left) and its satellite view (right, north up; + = the nominal building
position). Yellow = roof, orange/blue = walls shaded by an illustrative sun, grey = ground shadow, thick dark line =
wall foot. Odd samples show the whole building with surroundings, even samples a photo-like crop (aspect 0.4–2.4)
with the share of the projected building kept inside the crop. The text under each sample gives ℓ, θ, the roof
direction, b, g, the illustrative sun and the crop size.

![samples 1-10](figures/simulation/sim_samples_01-10.png)
![samples 11-20](figures/simulation/sim_samples_11-20.png)

`sim_same_building_lean.png`: one 40 × 28 × 60 m building (yaw 20°, b = 0, the same 135 × 135 m crop) under the
measured ℓ of six scenes, and two generalisation examples, 20° with roofs moving east and 35° with roofs moving
southwest. Those two are outside the current 0–15° generalisation range and are shown for comparison only.

![same building, different lean](figures/simulation/sim_same_building_lean.png)

## 5. Simulated vs real satellite images

`sim_vs_real_6_scenes.png`: one row per scene, showing the tallest compact, flat-roofed building that automatic
filters found in the scene's measured images (its height H = the median UAV roof height). Columns:
(1) a box of the same size as the real building (minimum bounding rectangle of its footprint × its UAV roof height),
drawn with the scene's median ℓ and b = 0; (2) the real satellite image; (3) the real image with the base (dashed) and
roof (yellow) outlines predicted by the camera formula from this image's fitted ℓ and b and the UAV building height,
red arrow = roof displacement; (4) the same building simulated: its footprint extruded to roof height and drawn with
the camera of (3). The outlines are computed, not drawn by hand.

| scene | box L × W × H (m) | scene median ℓ | this image's ℓ | roof shift |
|---|---|---|---|---|
| New York 0102 | 72 × 33 × 56.4 | (0, 0.175), 9.9° | (0, 0.175), 9.9° | 9.9 m |
| Bern 1017 | 61 × 29 × 23.6 | (−0.05, 0.025), 3.2° | (−0.05, 0.025), 3.2° | 1.3 m |
| Copenhagen 0515 | 102 × 68 × 25.6 | (−0.15, 0.3875), 22.6° | (−0.2, 0.575), 31.3° | 15.6 m |
| Budapest 0377 | 139 × 74 × 25.3 | (−0.15, 0.575), 30.7° | (−0.075, 0.55), 29.0° | 14.1 m |
| Hong Kong 0501 | 57 × 43 × 126.5 | (−0.225, 0.65), 34.5° | (−0.225, 0.65), 34.5° | 87.0 m |
| San Juan 1006 | 78 × 34 × 28.2 | (−0.075, −0.175), 10.8° | (−0.05, −0.15), 9.0° | 4.5 m |

![simulated vs real](figures/simulation/sim_vs_real_6_scenes.png)

`sim_vs_real_rotated.png`: the two generalisation examples of section 4 ("page 3" in the figure; 35°, roofs moving southwest; 20°,
roofs moving east), the same views rotated by 180° (ℓ reversed), and a real satellite image rotated to the same lean
direction: Hong Kong 0501 rotated 244° clockwise (ℓ ≈ (−0.49, −0.49), 34.5°) and Copenhagen 0515 rotated 109°
(ℓ ≈ (0.61, 0), 31.3°). Rotating a north-up image is the same as seeing the rotated scene with a rotated ℓ, so this
shows what such directions look like on real imagery: none of the 232 measurable sampled images leans east, and the
only southwest-leaning one (San Juan 1006) is at 13.9°, far from 35°. This figure predates the 15° cap and uses the
older drawing style.

![rotated real images](figures/simulation/sim_vs_real_rotated.png)

## 6. Rendering it in a virtual scene

- **A renderer with a custom projection** (your own rasteriser, or a programmable projection matrix) can use the
  formula directly: x_ndc = 2(E − c_e + b_e + ℓ_e·h)/(W·g), y_ndc = 2(N − c_n + b_n + ℓ_n·h)/(H·g), depth from h
  (higher = nearer to the satellite), lighting with world normals.
- **A renderer with only standard cameras** needs two steps for correct shading: an orthographic camera looking along
  (ℓ_e, ℓ_n, −1), then a resampling of its image. (For depth, masks and labels alone there is an exact one-step
  alternative: shear the scene, (E, N, h) → (E + ℓ_e·h, N + ℓ_n·h, h), and render it with a nadir orthographic
  camera; the shear changes the normals, so shading would be wrong.)

`tilted_ortho_squash.png` shows why the second step is needed. The image plane of a standard camera is perpendicular to its
view direction, but the satellite image is a map: its "image plane" is the horizontal ground. For ℓ pointing north, a
tilted orthographic camera records (E, N·cos θ + h·sin θ) = (E, cos θ · (N + h·tan θ)): the target image squashed by
cos θ along ℓ. Top: side view at θ = 34.5°, the 10 m ground cells projected along parallel sight lines onto the image
plane, 100 m of ground becoming 82.4 m; the red dashed sight line through the roof edge lands 41.3 m north. Bottom, for
θ = 34.5° (Hong Kong) and 9.9° (most scenes): (1) the target (real satellite geometry), (2) what the tilted
orthographic camera records, (3) both overlaid (red = the target's 10 m grid and roof). For a 60 m building the roof
shift drops from h·tan θ to h·sin θ: 41.3 → 34.0 m at 34.5°, 10.5 → 10.3 m at 9.9°; 50 m from the centre the ground
is off by 8.80 m (44 px at 0.2 m/px) and 0.75 m (about 4 px).

![tilted orthographic camera squashes the ground](figures/simulation/tilted_ortho_squash.png)

The resampling is geometrically exact (only the colour interpolation adds error), because the orthographic camera
and the satellite look along the same direction: every point on one sight line lands on the same output pixel, and
the renderer has already resolved which surface on that line is visible. The point at the datum h0 only names the
sight line; the real ground need not be at h0. For each output pixel (col, row):

1. its ground point at the datum: E = c_e − b_e + (col + 0.5 − W/2)·g, N = c_n − b_n − (row + 0.5 − H/2)·g, U = h0;
2. project that point with the orthographic camera into its image;
3. take the colour there (bilinear; nearest neighbour for masks and instance labels).

Both steps are affine, so the whole resampling is one 2D affine warp that maps output pixels to orthographic-image
pixels, e.g. `cv2.warpAffine(ortho, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)` with M from three
pixels. OpenCV puts pixel centres at integer coordinates, so subtract 0.5 from the continuous coordinates of steps 1–2
on both sides when building M. b, g and the crop enter only step 1, so one render can give many samples; only a new
ℓ, sun or scene needs a new render. Two conditions: the orthographic render must cover the sight lines of every output
pixel (near plane above the tallest building), and its pixels must be at most g·cos θ along ℓ and g across ℓ for the
finest g it serves (prefilter, e.g. `cv2.INTER_AREA`, before going to a coarser g). Check the half-pixel convention
once on a test grid: the cell size (10 m cells = 10/g pixels) cannot show a half-pixel shift, so the building feet must
line up with `SatelliteCamera.project_enu` to a fraction of a pixel.

## Attribution

The real satellite imagery in `figures/simulation/sim_vs_real_6_scenes.png` and
`figures/simulation/sim_vs_real_rotated.png` is © Google.
