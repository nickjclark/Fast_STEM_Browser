# Overnight work, 24 to 25 November 2026

Asked by Nick on the evening of 24 November: work overnight, look at the old to-dos, rethink what
you want to see while tweaking each tool, make sure each selected layer has its before and after
in view (for Patch-PCA the before is the image the patches are cut from), make the original image
a layer, add the measuring tools, and improve whatever else can be improved. Peaks for Patch-PCA
are to be seen while tuning, on the image they are found on, in a colour that stands out against
the colour map, with the automatic peak distance guided by the FFT and the pixel size, and the
threshold found by trying it.

## For the morning

Patch-PCA's peaks now follow the settings. Select a Patch-PCA layer and click Peaks on the bar
above the image: the peaks are ringed on the layer's input and move as you drag Peak distance and
Peak threshold, before any run. The threshold used to do nothing on most HAADF images, and the
automatic distance missed about half the columns on the Kasia images; both were changed after
trying them on real files (details below). Components and Component maps are on the same bar, and
Before is the image the patches are cut from. From the Python app's steps there are now sample
patches at the chosen size before a run, right-click to leave a component out, a Centre spike fix,
Noise scaling, Sub-pixel alignment, and Add a second pass.

The layers list ends with an Original row. Measure on the tools bar has Distance, Angle, Line
profile and Region statistics, with a panel under the image; in Split image the profile plots
Before and After together. `docs/tool_views.md` goes through what you'd want to see while
tweaking each tool.

All of it is checked by tests, screenshots on real images, and a scripted run that drags the
controls with real pointer events. How it looks and feels is for you to judge. The new build is
`C:\STEM Viewer\stem_browser.exe`. Your viewer was still open, so the old program was renamed
`stem_browser (before 25 Nov).exe` beside it (delete it when you like); close the open window
and start the viewer again to get the new one.

Questions for you, when you've tried it:
- The automatic patch size (1 nm, as in the Python app) gave 123 px on a 12 Mx image. Keep it?
- Should a selected layer open on the view that suits it (as Bragg opens on the FFT)?
- Should a new Patch-PCA fit clear the components left out (they are kept by number now)?

Nick didn't answer two questions, so I chose:
- Peaks view: it stays until another view is picked. Later, on Nick's word: starting to drag
  Peak distance or Peak threshold opens it as well.
- Auto peak distance uses the image's own FFT. A lattice fitted by hand in the FFT pane isn't
  used yet; noted as a later option.

## Plan, in order

1. Patch-PCA rebuilt around a live peak search.
   - The peak search is its own fast step on the layer's input, run again whenever a peak setting
     or the input changes, without waiting for the PCA run.
   - The PCA run uses exactly those peaks.
   - Auto peak distance from the strongest spots in the 2D FFT within a range of real spacings.
   - Threshold: tried on the real sample files, judged from pictures of the peaks.
   - Views in the top bar while it is selected: Peaks (its input with the peaks drawn on it),
     Components, Component maps (as in the Python app: each patch centre coloured by how much of
     that component it has).
   - Before is the level the patches are cut from.
   - The old overlay and its "Show the peaks used" tick box go.
2. The original image as the bottom row of the layers list.
3. Before and After for every selected layer: checked one by one.
4. Measuring tools on the image: line profile, distance, angle, statistics of a region.
5. A note per tool on what you'd want to see while tweaking it (`docs/tool_views.md`), for Nick to
   go through. Built only where Nick has already said what he wants.

## Progress

### 1. Patch-PCA peaks (done)

**Why the peaks didn't follow the settings.** Two separate causes.
- The peaks were only worked out inside the full PCA run, so dragging a peak setting showed
  nothing new until a whole denoise finished, and the circles were drawn on the result.
- The threshold did nothing. It was the Python app's: a share of the image's 99.9th
  percentile. On an image with a large background level (most HAADF images), every threshold
  from 0.1 to 0.4 sits below even the darkest pixel. On the Kasia 12 Mx, 8.5 Mx and 4.2 Mx images
  and the 4k WS2 image, 0.1, 0.25 and 0.4 gave exactly the same peaks.

**What it does now** (`crates/engine/src/columns.rs`, `crates/engine/src/layers/pca_layer.rs`).
- The peak search is its own step on the layer's input, run again whenever a peak setting or the
  input changes. The FFT spacing, the flattened image and the candidates for each distance are
  kept, so the threshold only filters. On a 1024 px image a new distance takes about 25 ms, on
  4096 px about 35 ms; the first search on an image adds the FFT (10-50 ms) and the flattening.
- The search runs on the image minus a blur as wide as the lattice spacing, so a thickness
  gradient or iDPC's broad bands can't swamp it.
- Every point that is the brightest within the distance is a candidate. The threshold is a share
  of the way from the background (median) to the bright peaks (90th percentile of the candidates):
  0 keeps all, 1 about the brightest tenth, and a higher threshold never keeps more. Auto 0.25.
  Measured against all pixels instead, it still did almost nothing, because with a large
  distance every candidate is far above most pixels. Set aside: a share of the 99.9th
  percentile of the image (the Python app's), and of the flattened image's pixels.
- Auto distance: 0.6 of the finest strong spacing in the 2D FFT. Strong means at least a fifth
  of the strongest spot's ratio to its background. Plain second orders are skipped; sums of
  two spots (such as a hexagonal (1 1)) are not.
- The run uses exactly the peaks shown (`pca_core::patch::run_with_peaks`). Given the peaks the
  old searching run finds, it gives the identical image, with and without sub-pixel alignment
  (test in `crates/pca/tests/basic.rs`), so the maths checked against the Python app is unchanged.

**Trials on real images** (`crates/engine/examples/columns_check.rs`, pictures checked by eye):

| Image | Python ring rule | New rule | Result by eye |
|---|---|---|---|
| Kasia 1326 HAADF 12 Mx, 8.2 pm/px | 23 px (0.6 of 37.9) | 13 px (0.6 of 21.0) | Python's rings about half the columns; 13 px rings nearly all |
| Kasia 1327 HAADF 8.5 Mx | 16 px | 9 px | Same pattern as 1326 |
| WS2 HAADF_4MX_0337, 4096 px | 13 px (0.6 of 20.9) | 7 px (0.6 of 12.2) | Rings on the bright dots, both sites |
| Test EMD 1531, DF-C channel, 12 Mx | 61 px | 40 px | Lattice partly outside the band (fringes finer than 0.15 nm); vacuum-like top gets peaks too |
| Au on G BF 1.5 Mx (0.134 nm/px) | 2.7 px | 2 px | Lattice not resolved; Patch-PCA isn't meant for it |

Threshold on an image with a particle on a thin support (Kasia 1329, 3 Mx, distance 6 px):
15,556 peaks at 0, 10,797 at 0.25, 5,805 at 0.5. At 0.5 only the particle keeps peaks (its
thinner edges lose some); at 0.25 the support's own fringes keep some too, which does Patch-PCA
no harm. Auto stays at 0.25.

Set aside: the Python app's rule (finest spacing that isn't a higher order of another). It
skips the (1 1)-type spots, which on these images are as strong as the lowest ones and set the
real column spacing. A first version of the new rule that skipped every sum of two spots gave
the same 23 px. Also set aside: counting all spots at least a tenth as strong, which let a faint
0.154 nm spot set 11 px on 1326.

**Views.** While Patch-PCA is selected the view bar has Peaks, Components and Component maps
after the usual five. Screenshots on 1326 checked that each appears and shows what it should; how
they look is for Nick to judge.
- Peaks: the layer's input, every peak ringed (dark outline under a colour chosen against the
  colour map: of cyan, magenta, green, yellow, red, blue and white, the one furthest in OKLab from
  every colour of the map; green on torch). Zoomed far out, every n-th is drawn and it says so.
- Components: the variance plot, 12 components and 6 example patches, large. Clicking keeps that
  many. The small pane shows the result.
- Component maps: as in the Python app, a dot per patch coloured by its weight on one component,
  on the dimmed image the patches come from, with arrows to step through 24 components.
- Before (and Residual, the splits) for Patch-PCA is the level the patches come from.

### 2. The original image as a layer (done)

The layers list always ends with an **Original** row: the image as it is in the file, named by
its channel ("HAADF, as in the file"). It can't be switched off, moved or deleted. Clicking it
shows the original, labelled so, with no view bar; clicking it again, or Esc, goes back. Up and
Down reach it like any row. It is never selected together with layers. In **Patches from**, the
first choice is now called Original to match. Checked in a screenshot with a blur below
Patch-PCA: Before shows the unblurred original.

### 3. Before and After for every layer (checked)

With each of the 16 filters selected in turn on the Kasia 8.5 Mx image, Split image showed its
input beside its output (a contact sheet of screenshots). No change was needed beyond Patch-PCA's
Before. Not changed: selecting a layer still opens on After; Before and the splits are one click
away on the bar.

### 4. Measuring (done, first version)

`app/src/measure_ui.rs`, on `browse_core::measure`. Measure on the tools bar: Distance, Angle,
Line profile, Region statistics. Drag on the image with a tool out; drag the ends afterwards;
Esc puts the tool away. A measurements panel under the image lists them and plots the chosen
profile, with hover marking the place on the image and Copy the values. Checked by unit tests
and a screenshot with one of each (`--measure-demo`); using them by hand is for Nick. In Split
image both halves are measured: the profile plot shows Before and After together, and each
half's box label gives its own mean (screenshot with Patch-PCA on 1326).

### 5. What to see while tweaking each tool (written)

`docs/tool_views.md`: for each tool, what you'd want to see while moving its settings, what is
built and what is missing, and a suggested order. For Nick to go through.

Later the same night: in the Peaks view, pointing at a peak draws the square one patch covers
round it (not seen working: a scripted screenshot has no pointer), and zoomed out too far for
rings every peak is a dot (drawing every n-th ring looked like random scatter at 4096 px). The
first search on a 4096 px image takes about 210 ms (FFT 48, flattening 70, candidates 91); a new
distance about 90 ms; a new threshold no time.

Also from the Python app's steps: right-click a component to leave it out (crossed out, counted
in the row) and a Centre spike fix setting (its "fix centre c1"). Both rebuild from the same fit;
an engine test checks the result changes and no new fit is made.

Before a run, the Components view (and the settings bar) shows twelve patches cut at the
current Patch size around peaks spread through the image, as the Python app's template-size
step did. They come from the layer's input, not the Patches from level, which only the run reads.
The component picture beside the maps is now 150 points across.

Measurements are drawn into exported pictures (Copy all panels) as on screen, with the export
font given the degree sign and the middle dot; Delete removes the chosen measurement.

Add a second pass, in Patch-PCA's settings bar: a new Patch-PCA just above, finding its peaks on
this one's result and cutting from the original (Nick's two-layer decision), opening on its Peaks
view. Built but not clicked: scripted runs can't press it.

Noise scaling (Auto, Poisson, None) and Sub-pixel alignment (Off, On) as settings, from the
Python app's decompose step; the library had both. Tests check each setting sits at its number
and that both give a new fit and a different result.

Line profiles give the strongest repeat along the line (the spacing of the columns it crosses):
352 pm over 3.5 nm on 1326, matching the ten peaks of its plot; a test checks a known wave.

The scripted check (`--bench-layers`) now drags a distance and an angle on the image with real
pointer events and presses Delete. It found that the angle tool's second arm never opened for
the click (fixed); the distance matched the drag exactly, and the angle drawn read 90.0°. All
the check's other steps still pass.

The scripted check also clicks Peaks on the bar and drags Peak distance with the pointer: on
1327 the peaks went from 2,399 to 168 as the distance went to 41 px, with no run. This is the
check of what Nick found broken. On Auto, Peak distance, Peak threshold and Patch size now show
the values chosen at once (from the live search) instead of "…" until a run.

The scripted check also clicks the Original row (the original shows) and clicks it again (the
result comes back).

### A review of the night's code

A separate read-only review found six faults; five are fixed and checked by tests and the
scripted run:
- A Centre spike fix wider than the patch (for example 5 px on a 7 px patch) set the whole mean
  patch to zero, so the result came out near zero. It now changes nothing in that case.
- Dragging the end of an existing distance or angle close to its start deleted it.
- Which measurement was chosen, dragged or waiting for its second arm was kept as a place in the
  list across images, so Delete on another image could remove the wrong one, and a drag could
  crash. These now reset when the image changes.
- With the FFT swapped into the main area, Peaks and Component maps showed the FFT. They now
  always show the image.
- Region labels in an exported picture could carry the main view's numbers on a picture of
  another version. They are now worked out on the picture exported.

Left for Nick: components left out are kept by number when a peak or patch setting changes and
the layer runs again, so "component 2" is then a different pattern. The cross on its picture and
"1 left out" in the row show it. Should a new fit clear the list?

Not done: the Peaks view doesn't open by itself while a peak setting is dragged; the 123 px
automatic patch size on 1326 (1 nm, as in the Python app) looks large and is Nick's call.
