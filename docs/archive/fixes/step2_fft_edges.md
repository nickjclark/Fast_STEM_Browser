# Step 2: FFT edge effects (A10)

**Status:** fixed. Not yet judged by eye in the viewer.

## The problem

ABSF, Wiener and the Bragg filter treat the image as if it repeated. A crystal lattice doesn't line
up across opposite edges, so the filter removed real signal near the border and left that edge
noisy.

## The fix

1. Noise levels are measured on a tapered copy of the image, so the edges can't create false
   spots.
2. The filter runs on the image with a 64-pixel border. In the border, the strongest lattice spots
   continue past the edge, and whatever they don't explain is reflected.
3. One filter pass refines the border, a second gives the result, and the border is cropped off.

## How it was tested

On real images there is no known correct answer, so the test uses a crop:

1. Filter a large real image. Well inside it, the result has no edge effects.
2. Filter a central crop of the same image on its own.
3. Compare the crop's result with the same area of the large result.

Run it with `cargo run --release -p browse_core --example fft_edges -- <image files>`.

## Results

Mean difference from the large image's result on four real WS2 and TMD images (512 px crops of
1024 px areas). Lower is better.

| Filter | Within 3 px of the edge, before | After | Middle, before | After |
|---|---|---|---|---|
| ABSF | 0.081 | 0.063 | 0.053 | 0.051 |
| Wiener | 0.092 | 0.081 | 0.072 | 0.073 |
| Bragg | 0.090 | 0.066 | 0.040 | 0.037 |

On a synthetic lattice with a known answer, Bragg's error at the edge fell from 0.36 (with a
filled border alone) to 0.04, against 0.03 in the middle. These Bragg results were measured with
its automatic peak search, since set aside. The filter now keeps only spots selected by hand.

Time for a 4096 px image: about 200 ms before, about 500 ms after, for each filter.

## Options tried

| Option | Result |
|---|---|
| Mirror padding alone | Set aside: a reflected lattice adds wrong frequencies, and Bragg's error stayed high |
| Border refilled from the filter's output only | Set aside: too slow to spread into the border, edge error 0.36 on the synthetic lattice |
| Fitted lattice in the border, no refill | Set aside: worse on real lattices, which drift |
| Fitted lattice plus one refill | **Chosen** |
| Fitted lattice plus two or three refills | Set aside: Bragg's edge error improves by a further 8-12%, at 670-860 ms for 4096 px |
| Automatic Bragg peak search | Set aside: Nick wants peaks chosen by hand; on a real WS2 image it picked 106 peaks, 11 of them finer than 60 pm. The lattice fit for the border stays, and has no say in which spots are kept |

## Still open

- The edge is improved, not perfect: Bragg's edge error is still about 1.8 times its middle error.
- Spots closer together than about 4 FFT pixels can merge in the lattice fit for the border.
- The crop test used WS2 and TMD images. Other materials and nanoparticles are untested.
