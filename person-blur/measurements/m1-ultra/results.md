| Variant | Lever | CPU % | GPU % | GPU % (system) | Frame p50 ms | Frame p99 ms | CPU W (process) | GPU W Δ idle | Chip W Δ idle | Mask flicker % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | GPU, mask 256, every frame, half-res Gaussian r8, 1 pass, softening on | 22.6 | 0.5 | 17.8 | 8.74 | 12.22 | 0.29 | 0.13 | 1.07 | 4.97 |
| mask-192 | segmentation.long_side = 192 | 20.4 | 0.5 | 17.7 | 8.10 | 13.58 | 0.17 | 0.13 | -2.77 | 3.10 |
| mask-128 | segmentation.long_side = 128 | 17.7 | 0.5 | 17.3 | 6.59 | 11.82 | 0.09 | 0.12 | 1.36 | 2.04 |
| every-2nd | segmentation.every_n_frames = 2 | 18.0 | 0.5 | 13.4 | 5.63 | 16.74 | 0.16 | 0.11 | 0.10 | 4.71 |
| every-3rd | segmentation.every_n_frames = 3 | 16.3 | 0.5 | 12.5 | 3.90 | 17.83 | 0.12 | 0.11 | 1.73 | 4.44 |
| blur-full | blur.scale = full | 22.7 | 1.3 | 17.9 | 9.17 | 12.76 | 0.29 | 0.28 | 1.60 | 4.97 |
| blur-quarter | blur.scale = quarter | 21.8 | 0.3 | 16.9 | 8.32 | 12.19 | 0.31 | 0.08 | 3.69 | 4.97 |
| box-kernel | blur.kernel = box | 20.8 | 0.5 | 17.2 | 8.06 | 12.38 | 0.34 | 0.12 | 2.19 | 4.97 |
| radius-4 | blur.radius = 4 | 21.1 | 0.4 | 16.9 | 8.35 | 10.68 | 0.34 | 0.10 | 1.44 | 4.97 |
| radius-16 | blur.radius = 16 | 20.6 | 0.8 | 17.4 | 8.24 | 10.86 | 0.35 | 0.17 | 2.46 | 4.97 |
| two-passes | blur.passes = 2 | 21.0 | 0.9 | 17.5 | 7.91 | 12.87 | 0.33 | 0.17 | 1.74 | 4.97 |
| no-softening | edge.softening = false | 20.5 | 0.5 | 17.1 | 7.54 | 12.45 | 0.29 | 0.12 | 2.45 | 4.97 |
| cpu | backend = cpu | 483.8 | n/a | 1.1 | 13.66 | 22.94 | 13.66 | -0.00 | 19.33 | 4.97 |

Idle chip power in the windows before each run: 3.46 to 18.37 W.

Mean time per frame in each stage, in milliseconds:

| Variant | Upload ms | Segment ms (when run) | Segmented frames | Mask ms | Render ms | GPU ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1.07 | 5.86 | 600 | 0.54 | 1.16 | 0.17 |
| mask-192 | 1.33 | 4.93 | 600 | 0.38 | 1.24 | 0.17 |
| mask-128 | 1.63 | 3.69 | 600 | 0.21 | 1.24 | 0.17 |
| every-2nd | 1.27 | 7.14 | 300 | 0.63 | 1.30 | 0.17 |
| every-3rd | 1.42 | 7.68 | 200 | 0.72 | 1.39 | 0.17 |
| blur-full | 1.04 | 5.90 | 600 | 0.54 | 1.45 | 0.43 |
| blur-quarter | 1.01 | 5.66 | 600 | 0.52 | 1.12 | 0.12 |
| box-kernel | 0.96 | 5.40 | 600 | 0.48 | 1.16 | 0.17 |
| radius-4 | 0.97 | 5.45 | 600 | 0.50 | 1.12 | 0.12 |
| radius-16 | 0.95 | 5.34 | 600 | 0.48 | 1.26 | 0.27 |
| two-passes | 0.95 | 5.51 | 600 | 0.50 | 1.28 | 0.30 |
| no-softening | 1.00 | 5.71 | 600 | 0.02 | 1.17 | 0.17 |
| cpu | 0.00 | 4.11 | 600 | 0.38 | 9.54 | n/a |
