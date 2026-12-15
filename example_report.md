# Processing report: example.mp4

## Video

- 848x478, 24.000 fps, 240 frames, 10.00 s
- h264, yuv420p, 8 bit, grayscale
- Noise estimate 0.41 levels (8-bit scale); intensity mean 100.2, spread 28.5
- Scene motion 1.61 px/frame; interface: fixed layout

## Detected UI

- Panel [611, 334, 199, 115], frames [0, 239]
  - area [611, 334, 199, 14]: translucent, 59% overlay opacity, fit 0.72
  - area [611, 348, 199, 101]: translucent, 30% overlay opacity, fit 0.90
- Panel [37, 335, 199, 115], frames [0, 239]
  - area [37, 335, 199, 14]: translucent, 28% overlay opacity, fit 0.91
  - area [37, 349, 199, 101]: translucent, 34% overlay opacity, fit 0.97
- Panel [611, 24, 199, 94], frames [0, 239]
  - area [611, 24, 199, 14]: translucent, 63% overlay opacity, fit 0.96
  - area [611, 38, 199, 80]: translucent, 37% overlay opacity, fit 0.95
- Panel [37, 24, 199, 95], frames [0, 239]
  - area [37, 24, 199, 14]: translucent, 40% overlay opacity, fit 0.95
  - area [37, 38, 199, 81]: translucent, 48% overlay opacity, fit 0.89
- Panel [324, 24, 199, 57], frames [0, 239]
  - area [324, 24, 199, 14]: translucent, 34% overlay opacity, fit 0.76
  - area [324, 38, 199, 43]: translucent, 50% overlay opacity, fit 0.90
- line [281, 131, 29, 29], confidence 1.00, frames [0, 239]
- line [537, 131, 28, 29], confidence 1.00, frames [0, 239]
- line [281, 318, 28, 28], confidence 1.00, frames [0, 239]
- line [536, 318, 29, 28], confidence 1.00, frames [0, 239]
- uncertain [488, 368, 26, 6], confidence 0.39, frames [0, 47]
- point [423, 236, 5, 5], confidence 0.50, frames [0, 239]
- uncertain [510, 456, 41, 8], confidence 0.40, frames [24, 71]
- uncertain [452, 453, 64, 8], confidence 0.42, frames [48, 119]
- uncertain [355, 364, 29, 5], confidence 0.36, frames [72, 119]
- uncertain [418, 452, 32, 7], confidence 0.40, frames [72, 143]
- uncertain [332, 363, 26, 6], confidence 0.38, frames [96, 143]

## Reconstruction

| Method | Share of rebuilt pixels | Mean confidence |
|---|---|---|
| un-blending of translucent panels | 31.6% | 0.89 |
| motion-compensated / inpainted strokes and areas | 68.4% | 0.41 |

## Quality (1.0 = same as surroundings)

- Pixels outside the mask: mean difference 0.0000, largest 0 (measured on the written file: 240 frames compared, largest difference outside mask 0)
- Screen-fixed edges where the UI was: 18.96 before, 0.38 after, natural scene 0.61
- Contrast along mask borders: 4.65 before, 0.94 after
- Frame-to-frame change: 0.92; fine texture: 1.01
- Point-like spots per 10,000 px: 4.99 rebuilt, 8.03 around
- Self-test on hidden clean pixels: mean error 1.33 levels for thin marks, 4.99 for large areas (plain smooth inpainting, all areas: 4.34, noise floor 0.47)

No PSNR or SSIM is given: the true clean scene is unknown.

## Limitations and low-confidence areas

- Panel area [611, 334, 199, 14]: background recovered with moderate certainty (fit 0.72, edge drift 7.9 levels).
- Panel area [611, 348, 199, 101]: background recovered with moderate certainty (fit 0.90, edge drift 18.9 levels).
- Panel area [37, 349, 199, 101]: background recovered with moderate certainty (fit 0.97, edge drift 12.5 levels).
- Panel area [37, 38, 199, 81]: background recovered with moderate certainty (fit 0.89, edge drift 9.0 levels).
- Panel area [324, 24, 199, 14]: background recovered with moderate certainty (fit 0.76, edge drift 6.0 levels).
- Panel area [324, 38, 199, 43]: background recovered with moderate certainty (fit 0.90, edge drift 4.3 levels).
- 1 small dot(s) stay fixed on the screen at [[423, 236, 5, 5]]. This can be a reticle dot, a bad pixel or a target held at the centre by a tracker. See 'ambiguous_points' in the configuration.
- 6 doubtful structure(s) were left in the picture (see detected_regions).

Processed 240 frames in 69.0 s.
