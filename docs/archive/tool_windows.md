# Tool windows

**Status:** set aside 2026-11-24. The window competed with the settings bar under the main view. Its comparisons are the top bar's views, its extras are in the settings bar or on the FFT (`docs/viewer.md`, What tools add). Kept for the record of what each tool showed.

**Built:**

- Before, After, Removed, FFT and FFT after views, with their own pan and zoom.
- The layer's settings, shared with the side panel.
- Bragg: adding the layer opens this window on the FFT. Click spots to select them. Only selected
  spots are kept. Each mark is drawn at the true size of the mask, and the list gives d-spacings.
- Patch-PCA: its component plot, its peaks on the image, and a **Components** tab with the first
  12 component images and example patches.
- Mains: a **Wobble** tab with the harmonics found, the wobble against time and its size along the
  scan.
- Scan lines: a **Lines** tab with each line's shift and brightness change.
- ABSF and Wiener: a **Noise** tab with the FFT by spatial frequency and the measured noise level.
- FFT filter: its mask over the FFT views, with rings at the cut-offs.

**Checked:** automated tests, and real mouse events sent to the window. Those added the Bragg layer
from the menu, selected and deselected spots at fit, zoomed in and panned, moved the radius slider,
and ran on a 2048 px WS2 image and on 1200 x 700 and 3000 x 1800 test images with known spots. How
it looks and feels needs Nick's eye.

**Not built yet:** the extras for Background flatten and Channel mix. Those tools already get the shared views.

## FFT peak mask (Bragg)

- A new layer has no spots, and the image passes through unchanged. The panel says to open the
  window and click spots on the FFT.
- Adding the layer opens the window on the FFT tab.
- Click a spot to select it. The click moves to the bin that stands highest above the noise nearby,
  and the mirror spot is selected with it. Click a selected spot to deselect it.
- Hovering shows the d-spacing. Only selected spots are marked.
- Each mark is the mask at true size: full strength inside the solid ring, fading to nothing at the
  faint ring. On a non-square image the rings are ellipses, because an FFT pixel covers a different
  spatial frequency along each side. Marks follow the Mask radius as it moves.
- Spots are stored in cycles across the image, so they mean the same on a reduced preview, at full
  size and in a saved file.
- The border that protects the image's edges still fits the lattice to fill itself. That fit has
  no say in which spots are kept.
- The result holds only the selected spots and the image mean. The background near the edges is
  not put back, because it showed as a bright smear on a real WS2 image.

**Automatic peak search:** set aside: Nick wants peaks chosen by hand; on a real WS2 image it picked 106 peaks, 11 of them finer than 60 pm.

The FFT views show smaller copies when the whole FFT is on screen. Each pixel of a copy is the mean
power of the pixels it replaces, which keeps spots and averages out the speckle of the noise. Black
is set just above the noise and white near the strongest spot away from the centre.

## Plan for the extras

Each tool lands in its own commit, in this order. Its line here is updated when it does.

| Tool | The window adds | State |
|---|---|---|
| Patch-PCA | A **Components** tab: the first 12 component images and example patches, measured above rebuilt. Clicking component N keeps N components, as clicking the plot does | Built. Automated tests of the data and of a click. On a 2048 px WS2 image, a click sent to component 4 set Components to 4 and the image was rebuilt |
| Mains noise | A **Wobble** tab: a table of the harmonics, the wobble against time, and its size along the scan | Built. Automated tests that the curve is the shift the correction applies, that the window reuses the finished measurement, and 2,100 repeated runs of the threading tests, six copies at once. On a test image with a known 1.2 px and 0.5 px wobble, the window reported 27.7 pm and 11.5 pm, which are those sizes at this image's 23 pm pixels. None of 28 real images had a wobble above the noise, so the plots have not been seen on real data |
| Scan-line correction | A **Lines** tab: the largest and typical change, and each line's shift and brightness change | Built. Automated tests that the plots match the correction's own numbers, that the window reuses the last full-size run, and that a reduced preview doesn't replace it |
| ABSF, Wiener | A **Noise** tab: the radial FFT with the measured noise level and the level taken off | Built. Automated tests with white noise of known power, a lattice spot that must not move the noise level, and the level each filter takes off |
| FFT filter | Its mask drawn over the FFT views, with a switch to hide it | Built. An automated test that the mask matches what the filter does to test waves, for every mode and shape |

How a tool hands its window the data:

- A filter can answer one question, "what should your window show?", with charts, a table, small
  images and an FFT mask. Filters with nothing extra don't answer it.
- The window asks on its own plain thread, never on the image thread pool, and only while the tab
  that shows the answer is open.
- It asks once the layer's result exists, so a filter can hand over what it already measured
  instead of measuring again. Patch-PCA uses its last fit, Mains its finished measurement, and scan
  lines keep the shifts from their last run. The FFT mask needs no measurement and follows the
  sliders at once.

## What each filter still lacks

From reading each filter's code. "Fixed" means the program decides it and the user can't change it.
Nothing here is built yet. Which of these are worth building is Nick's call.

| Filter | Settings it has | Proper settings it lacks | GUI it lacks |
|---|---|---|---|
| Gaussian blur | Sigma | Sigma in nm as well as px. Separate x and y sigma. Edge handling is fixed (mirrored) | A window with Removed and the FFT, to judge the blur |
| Median | Radius, window shape | Radius in nm. Edge handling is fixed | A window with Removed, which shows lost signal |
| Non-local means | Strength, patch, search, patch weighting, search shape | The noise level is measured and can't be seen or typed in. Patch and search are not scaled on a reduced preview, so the preview can differ from the result | The measured noise level, shown. A window region to test settings on |
| Patch-PCA | Patch size, peak distance, threshold, smoothing, components, channels | The engine already supports these, with no control: leaving out chosen components, flattening the central spike, Poisson scaling, sub-pixel alignment, passes, exact or fast solver, which channel places the patches. Patch size in nm | Click a component to leave it out. Add or remove peaks by hand |
| FFT filter | Keep, shape, two cut-offs, order | Masks that aren't rings: wedges, or notches at chosen spots. Separate x and y cut-offs | Drag the cut-off rings on the 2D FFT. They can only be dragged on the small plot |
| Wiener | Strength | One slider hides real choices. The noise estimate is fixed (ring background, leaving out spots above 4 x the mean), as are the ring width and the lowest gain | Choose or draw the noise curve on the Noise plot. Protect chosen spots |
| ABSF | Strength | As Wiener: the noise estimate and ring width are fixed. There is no limit on how far an amplitude can be cut | As Wiener, and FFT before and after side by side |
| FFT peak mask (Bragg) | Mask radius, selected spots | One radius for all spots. The soft edge is fixed at 1.5 x radius. The image mean is always kept, with no way to leave it out | Select a whole lattice from two spots. Spot labels. A radius for each spot |
| Background flatten | Method, order, sigma, ball radius | Sigma is in px only. Fitting only part of the image, leaving out features. Output the background instead of the corrected image | The fitted background, as a picture. Draw the region to fit |
| Scan-line correction | Direction, brightness, shift, strength, show | One Strength covers both corrections. Fixed: largest shift (6 px), trend windows, the test for regular patterns, the correlation a line needs to be moved | Exclude lines by hand on the Lines plot. See which lines were left alone and why |
| Mains noise | Frequency, harmonics, strength, direction, show, dwell, flyback, line sync | One Strength for all harmonics. Fixed: smoothing along the scan, the noise test for accepting a harmonic, segments per line. A harmonic can't be forced on when the test rejects it | Turn each harmonic on or off in the table. Show the measured shifts behind the fit |
| Despike | Threshold, radius, window shape | Radius is not scaled on a reduced preview. The low-count limit is fixed and hidden. Replace value is always the median | Mark the replaced pixels, and give their count |
| CLAHE | Tile size, clip limit | One tile size for x and y. Number of histogram bins is fixed at 256. The value range is fixed at the 0.1 to 99.9 percentiles | The tile grid over the image |
| Sobel edges | None | No choice of direction (x, y or magnitude), of pre-blur, or of scale | None until it has settings |
| Local entropy | Window, shape, grey levels | The value range for the grey levels is fixed | A histogram of the levels |
| Channel mix | One weight per channel | No alignment between channels, and no normalising them to a common scale before mixing. A channel of another size is refused | All channels side by side with the mix |

## The idea

The right-hand panel stays simple: a few sliders, enough for most uses. A tool that has more to
show or set also gets an **Open window** button.

- The window is optional. Every tool still works from the panel alone.
- The panel and the window change the same settings, and the main image updates live from either.
- Closing the window changes nothing.
- Tools that are fully served by a slider don't get a window.

## Which tools get what

| Tool | Panel | Window shows |
|---|---|---|
| Gaussian, Median, Despike, Sobel, CLAHE, Local entropy | Sliders | No window of its own |
| Background flatten | Sliders | The fitted background and what was removed |
| FFT filter | Sliders and response plot | Large response plot over the FFT, with the mask on the 2D FFT |
| ABSF, Wiener | Strength | FFT before and after, the noise curve, what was removed |
| **Bragg peak mask** | Mask radius, and how many spots are selected | FFT with the selected spots marked at true size. Click to select or deselect. List of spots with d-spacings |
| **Patch-PCA** | Auto, components | Large component plot, component images, peaks on the image, example patches, what was removed |
| Non-local means | Sliders | What was removed |
| Scan-line correction | Sliders | Shift and brightness of each line, as a plot |
| Mains noise | Sliders | Wobble against time, the harmonics found, what was removed |
| Channel mix | Weights | All channels side by side with the mix |

## Window layout

```
+--------------------------------------------------------------+
| FFT peak mask (Bragg)                                    [x] |
+--------------------------------------------+-----------------+
| Before | After | Removed | FFT             | Settings        |
|                                            |  Radius     -o- |
|                                            |                 |
|        Large view, with its own pan        | Selected spots  |
|        and zoom, and the tool's marks      |      Clear all  |
|        drawn on it                         |  1  0.246 nm  x |
|                                            |  2  0.213 nm  x |
|                                            |  ...            |
+--------------------------------------------+-----------------+
```

Every window shares the same frame:

- **Before, After, Removed and FFT views.** Removed is the difference between Before and After. It
  is the quickest way to see whether a filter took away real signal, or left an edge effect.
- **The tool's own settings** on the right, built from the same list as the panel.
- **The tool's own extras**, such as the Bragg spot list or the PCA component plot.

## Build order

1. The shared window with Before, After, Removed and FFT views, offered on the tools listed above.
2. Bragg: click spots on the FFT to select them, with a list of d-spacings.
3. Patch-PCA: large component plot, peaks on the image, component images.
4. Mains noise and scan-line plots.
5. ABSF, Wiener and FFT filter extras.

## What the program needs for this

- A way for a window to get one layer's input and output from the engine, without recomputing.
- A general report from each tool to its window. Patch-PCA has one now, shaped around PCA.
- Selected Bragg spots stored as a layer setting, so that they're saved with the recipe and
  still apply when the image is reloaded.
- Window code in its own file, `app/src/layers_ui/tool_window.rs`, so that it doesn't add to the
  main program file.

## To decide

- **Inside the main window or a separate one?** The first version floats inside the main window. A
  separate window that can move to a second monitor is possible later.
