# What to see while tweaking each tool

Status: proposal for Nick, written overnight 24 to 25 November 2026. Nothing here is decided
unless it says built. Each tool gets a view made for its own job; there is no shared frame.
Options set aside are kept with the reason.

## What every layer already has (built)

Selecting a layer puts its comparison views on the bar above the image: After, Before, Residual,
Split image and Split FFT. Before is what goes into the layer (for Patch-PCA, the image its
patches are cut from). A tool's own views follow on the same bar, as Patch-PCA's Peaks,
Components and Component maps do. Its main setting is in its row in the layers list, the rest in
the bar under the image. The Original row at the bottom of the list shows the file's own image.
Measuring tools read whatever the main view shows, so a line profile can be taken on Before or
After.

## How to judge a setting

What you need to see depends on what the setting controls.
- A size in the image (a blur, a radius, a window, a patch) is judged zoomed in, ideally at 1:1,
  on Split image: detail lost against noise removed.
- A frequency (a cut-off, a spot, the strength of an FFT filter) is judged on the FFT, with what
  the filter keeps drawn over it, and on Split FFT.
- Anything that removes something is judged on Residual: it should look like noise, and any
  structure in it (columns, edges, lattice fringes) means the setting is too strong.
- A measurement across the image (a line profile over a few columns) shows sharpness and
  contrast as numbers rather than by eye.

Each tool opens on the view that suits its main setting, as Bragg opens on the FFT (built 28 Nov;
the list is in `docs/viewer.md`, Comparing).

In Split image, a line profile is plotted for both halves on one plot, Before and After in two
colours, so the effect of a setting on column contrast and width reads directly. Built overnight.

## Each tool

### Gaussian blur
Setting: Sigma. Want: Split image at 1:1; Residual, where columns appearing mean too much; on the
FFT a ring where the blur halves the signal, so you can see which lattice spots it starts to cut.
Built: the comparison views. Missing: the ring on the FFT (the FFT filter already draws rings, so
this is small).

### Median
Setting: Radius (and window shape). Want: as Gaussian; Residual shows edges and column tops once
the radius is too large. Missing: nothing specific to it.

### Non-local means
Settings: Strength, Patch, Search. Want: Residual; a map of how many similar patches each pixel
found, which shows where it can denoise and where it can't. It currently doesn't denoise well
(`TODO.md`), so its view waits on that.

### Despike
Settings: Threshold, Radius. Want: the spikes it replaced marked on the image (a Marks view like
Patch-PCA's Peaks), and their count, so the threshold can be set to catch the spikes and nothing
else. Missing: both. The Marks view is built and would take little to reuse.

### Patch-PCA (built overnight)
Peaks (on its input, following the peak settings live), Components (variance plot, components and
example patches, large) and Component maps (each patch coloured by one component's weight), and
Before showing where the patches come from. Still to do, from the Python app's steps: flicking
through components one at a time with the eigen-template large. Built overnight: leaving out
single components (right-click), the centre spike fix. Built overnight: the square one patch covers, drawn round the peak under
the pointer in the Peaks view. Starting to drag Peak distance or Peak threshold opens Peaks.

### FFT filter (radial)
Settings: Keep, Smallest and Largest feature kept, Sharpness. Nick's spec: the FFT with its radial
profile, the cut-offs set on it, and a falloff setting. Built: the radial profile of the layer's
input under the filter's response, in its row, with the cut-offs dragged directly on it; the mask
and its rings over the FFT; Sharpness (a Butterworth order) sets the falloff. Set aside: the
Gaussian shape and the choice of shape (`docs/viewer.md`, FFT filter); its code stays in
`layers/dsp.rs`. Missing: nothing from the spec; Nick to judge whether the plot belongs in the
main area while the layer is selected.

### Wiener / ABSF
One filter since 28 Nov (Nick: the same idea on the power or the amplitude). Settings: Strength;
Method, Power (Wiener) or Amplitude (ABSF), in the bottom bar. Want: the radial profile with the
noise level it measured (built, in the settings bar); Split FFT (opens on it); Residual.

### FFT peak mask (Bragg)
Rebuilt 25 Nov (`docs/bragg_design.md`): the FFT of its input beside the image, apertures placed
by hand as spots, hexagons or rectangles with their orders, fitted with the engine's lattice fit,
Keep and Remove, twist and moiré, boxes and polygons drawn on the FFT. Residual shows what lies between the
lattice spots. Outputs shows each output side by side. Automatic picking stays set aside: on a
real WS2 image it picked 106 spots.

### Strain (GPA)
Settings: Output, Mask, Axes; its two spots come from a Bragg lattice. Maps (built 28 Nov): every
map at once, strain and rotation in a diverging map, shear in OKLCH with its key. Reference:
Whole image, or an Area drawn on the image (built 28 Nov). Missing: the main view in a diverging
map for strain.

### Background flatten
Settings: Method and its one setting. Want: the background it takes off, as an image (Residual
shows exactly that); a line profile across the whole image before and after, which shows a
gradient going flat. Missing: its extras; the two-curve profile above would serve it.

### Scan-line correction
Settings: Brightness, Shift, Strength. Want: the shift and brightness of each line (built, in the
settings bar); Split image zoomed onto a feature that crosses many lines, where a jagged edge
straightening is the test. Missing: nothing specific.

### Mains noise
Settings: Mains, Harmonics, Strength and more. Want: the wobble against time and along the scan
(built); Split image on a lattice row running across the scan. Missing: a real line-synced image
to try it on (`TODO.md`).

### CLAHE
Settings: Tile size, Clip limit. Want: the tile grid drawn over the image while Tile size is
dragged; the histogram before and after. Missing: both.

### Sobel edges and Local entropy
Sobel has no settings. Entropy: Window. Want: the window's size drawn at the pointer while it is
dragged, for scale. Their output is another quantity, so Before and After keep their own contrast
(built).

### Channel mix
Setting: a weight per channel. Want: the channels side by side, small, each with its weight, so
the mix can be read at a glance. Missing.

## What each filter still lacks

From reading each filter's code. "Fixed" means the program decides it and the user can't change it.
Which of these are worth building is Nick's call. The comparison views (Residual, Split image,
Split FFT) now do what a tool window's Removed and FFT views did.

| Filter | Settings it has | Proper settings it lacks | GUI it lacks |
|---|---|---|---|
| Gaussian blur | Sigma | Sigma in nm as well as px. Separate x and y sigma. Edge handling is fixed (mirrored) | The ring on the FFT (above) |
| Median | Radius, window shape | Radius in nm. Edge handling is fixed | Nothing beyond Residual |
| Wiener (local) | Radius, strength | Radius in nm. The noise is fixed at strength x the mean variance of all windows. Edge handling is fixed (mirrored) | Nothing beyond Residual |
| Non-local means | Strength, patch, search, patch weighting, search shape | The noise level is measured and can't be seen or typed in. Patch and search are not scaled on a reduced preview, so the preview can differ from the result | The measured noise level, shown. A region to test settings on |
| Patch-PCA | Patch size (nm), peak distance, threshold, components, channels, Patches from, components left out, centre spike fix, noise scaling, sub-pixel alignment, patch shape; a second pass as a second filter | Exact or fast solver. Which channel places the patches | Add or remove peaks by hand. Flicking through components one at a time |
| Noise2Void | Average flips, Output (with DecoNoising); training is in its own view | A saved stack keeps no model (`TODO.md`) | Nothing beyond the comparison views |
| FFT filter | Keep, the band, Sharpness, Show on FFT | Masks that aren't rings: wedges, or notches at chosen spots. Separate x and y cut-offs | Drag the cut-off rings on the 2D FFT. They can only be dragged on the plot |
| Wiener / ABSF | Strength, Method (Power or Amplitude) | The noise estimate is fixed (ring background, leaving out spots above 4 x the mean), as are the ring width and the lowest gain. Amplitude has no limit on how far an amplitude can be cut | Choose or draw the noise curve on the plot. Protect chosen spots |
| FFT peak mask (Bragg) | Aperture (shared, or per spot or lattice), Softness, Output (Keep/Remove, Lattice 1 to 4, The rest), spots and lattices with orders, boxes and polygons, Keep or Remove | The image mean is always kept, with no way to leave it out | Lattice labels on the image |
| Strain (GPA) | Output, Mask, Axes, Reference (whole image or an area) | Always the lattice's first two spots | The main view in a diverging map (only Maps has one) |
| Background flatten | Method, order, sigma, ball radius | Sigma is in px only. Fitting only part of the image, leaving out features. Output the background instead of the corrected image | Draw the region to fit (Residual shows the background) |
| Scan-line correction | Direction, brightness, shift, strength, show | One Strength covers both corrections. Fixed: largest shift (6 px), trend windows, the test for regular patterns, the correlation a line needs to be moved | Exclude lines by hand on the plot. See which lines were left alone and why |
| Mains noise | Frequency, harmonics, strength, direction, show, dwell, flyback, line sync | One Strength for all harmonics. Fixed: smoothing along the scan, the noise test for accepting a harmonic, segments per line. A harmonic can't be forced on when the test rejects it | Turn each harmonic on or off in the table. Show the measured shifts behind the fit |
| Despike | Threshold, radius, window shape | Radius is not scaled on a reduced preview. The low-count limit is fixed and hidden. Replace value is always the median | Mark the replaced pixels, and give their count |
| CLAHE | Tile size, clip limit | One tile size for x and y. Number of histogram bins is fixed at 256. The value range is fixed at the 0.1 to 99.9 percentiles | The tile grid over the image |
| Sobel edges | None | No choice of direction (x, y or magnitude), of pre-blur, or of scale | None until it has settings |
| Local entropy | Window, shape, grey levels | The value range for the grey levels is fixed | A histogram of the levels |
| Channel mix | One weight per channel | No alignment between channels, and no normalising them to a common scale before mixing. A channel of another size is refused | All channels side by side with the mix |

## Order I'd suggest

1. Patch-PCA: Nick tries it; then component flicking (leaving components out is done).
2. Despike's marks, and Gaussian's ring on the FFT (both small).
3. Bragg's rewrite, with lattice-assisted picking: done, as of 28 Nov 2026 (`docs/bragg_design.md`).
