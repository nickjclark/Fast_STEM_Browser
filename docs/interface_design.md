# Interface design

**Status:** the main screen is built, as described below; how to use it is in `docs/viewer.md`. How
it looks is for Nick to judge. Patch-PCA's and Bragg's specialised views are built; the others are
designed one at a time with Nick (`docs/tool_views.md`).

**Set aside:** the floating tool windows (`docs/archive/tool_windows.md`), because they cover the image and
browser and repeat the settings. Their maths and plots move into the specialised views below.
**Set aside:** separate workspaces for each job, and one fixed layout with plots for everything.
Nick didn't want either.
**Set aside:** one shared frame for every specialised view. Nick: "you cannot force this".
**Set aside:** the View menu (with its switches for the view bar and the info panels). Nick didn't
understand it (25 Nov): the view bar is always there, Info is a section of the right column, and
the speed figures were removed.

## Main screen

```
+-----+----------------------------------------+---------------+
|     | Tools     After Before Residual Split    Filter menus   |
|  B  +----------------------------------------+---------------+
|  r  |                                        |  Info         |
|  o  |                                        +---------------+
|  w  |                                        |  FFT          |
|  s  |              main image                +---------------+
|  e  |                                        |  Display      |
|  r  |                                        +---------------+
|     |                                        |  Filters      |
|     +----------------------------------------+  > Gaussian   |
|     |  settings bar (while a filter is       |  v Wiener/ABSF|
|     |  selected)                             |    Strength   |
+-----+----------------------------------------+---------------+
| file · size · pixel size · value under cursor · d-spacing    |
+--------------------------------------------------------------+
```

| Part | What it does |
|---|---|
| Main image | Always the largest thing on screen |
| FFT | Always visible, smaller, top right, with its own display settings. Calibrated in 1/nm. A Swap button exchanges it with the image |
| Layers | Under the FFT. One compact row per layer. The selected row opens to show its main settings |
| Browser | Collapses to the left |
| Tools bar | Above the image: Fit, 1:1, Measure and the channel on the left, the view bar in the middle, menus of filters to add on the right. Tools that don't exist yet are not shown |
| View bar | Same row, in the middle. Only appears when a layer is selected |
| Status line | File, size, pixel size, value under the cursor, d-spacing under the cursor on the FFT. Video controls at its right |
| Info | A section at the top of the right column: key facts, with a full view of everything in the file |
| Display | A section of the right column: histogram with handles, colour map, contrast and gamma |

## Comparing

What is compared follows the selection in the layers panel:

- **One layer:** the image going into it against what comes out.
- **Several layers:** before the first against after the last.
- **Nothing selected:** no view bar, and the final image.

| View | Main area | Small pane |
|---|---|---|
| After, Before | That version, in place | Its FFT |
| Residual | Before minus After, on a diverging colour map centred on zero | Signed difference of the two FFT magnitudes, on the same map |
| Split: Image | Image before and after, side by side | FFT of After |
| Split: FFT | FFT before and after, side by side | Image After |

- Pan and zoom are always shared across a comparison.
- **Before and After use the same contrast**, otherwise the difference on screen is partly a
  contrast change. The separate limits used in the tool windows were misleading.
- The residual always uses a diverging colour map, with one limit either side of zero.
- Deselecting a layer returns to the final image, so nobody is left in a split by accident.

## Settings

On the main screen, a layer's settings appear bottom right, under the FFT.

1. **Click a layer:** its row opens with its one to three main settings. Only one row is open.
2. **The settings bar** under the main view holds the rest. Set aside: a **More** fold in the row
   (see (c) below).
3. **Specialised view:** a tool that needs one has its own, described below.

Each setting has one home on screen at any moment, so there are never two sliders for the same
thing.

## Specialised views

Each tool that needs one gets **its own view, designed for that tool's job**. There is no template.
What is on screen, how large it is, where its settings go and how you get in and out are decided
tool by tool, with Nick, before that view is built.

Tools that need one:

- Built: Patch-PCA (Peaks, Components, Component maps), the FFT peak mask (Bragg: its FFT beside
  the image, and Outputs) with lattice fitting in it, Strain (GPA) (Maps), and Noise2Void (its
  training view)
- Not designed yet: FFT filtering, Wiener / ABSF, Mains noise, Scan lines

Gaussian, Median, Wiener (local), Despike, Sobel, Entropy, CLAHE, Non-local means, Flatten and
Channel mix stay in the layer row.

## Usability rules for the main screen

1. **Nothing moves by itself.** Selecting a layer never resizes or shifts the image.
2. **Nothing pops up over the image.** Menus are the only exception.
3. **A layer's settings are always in the same place.**
4. **Clicking looks, Esc comes back one level.**
5. **Results update live while dragging.**
6. **Work directly on the picture** wherever possible: drag a ring, click a spot.
7. **Swap the small pane and the main area** with the button in the pane's corner, or from either pane's right-click menu. There is no key for it.
8. **Left and Right change file**, Up and Down change frame. New controls are visible buttons, not new keys. Esc backs out.
9. **Empty states say what to do**, in one line, where you would act.

## Build plan for the main screen

Built in stages. Each is one commit, made only when it builds and all tests pass.

### (a) Panes and layout

- The main image is the largest area. On the right, the FFT is above Layers. On the left, the
  browser folds to a thin strip with a button to bring it back. The tools bar is above the image
  and there is one status line. The dividers can be dragged.
- The status line gives the file, size, pixel size, the value under the pointer, and the d-spacing
  when the pointer is over the FFT. Video and channel controls also sit on it, so that opening a
  video never moves the image.
- Image details are in the Info section of the right column, never over the image. (Set aside:
  turning them on from the View menu; the speed figures were removed.)
- The tools bar has Fit, 1:1, Measure and the filter menus by group.
- In the code, an image pane is one self-contained thing (image, view, GPU state), so that two can
  be on screen.

### Display settings and the active view

- Pressing in a pane makes it the active view, marked by a thin outline that moves nothing.
- **Display**, a section of the right column, shows and edits the active view's settings and says which it is
  (Image or FFT): colour map (a drop-down list with gradients and a live preview, and Reverse),
  histogram with draggable min and max, gamma, and for the FFT
  Normal or Log.
- There are two sets of settings, Image and FFT. Every extra view uses the set of its kind: Before,
  After and Split image use Image; the FFT of each, and Split FFT, use FFT. Settings carry on as you
  flick between files, because limits are relative to each image.

### (b) FFT pane

- It follows what the main image shows, and is worked out only while a pane shows it. The work is
  done off the window thread, requests that have gone stale are dropped while a key is held, and
  the last FFT stays up until the next is ready.
- **Default look** (the recipe already validated in the Python app): Hann window, then 2x zero
  padding, then the magnitude. Black is the floor and white is the brightest pixel outside a small
  disc around the centre, which grows with the padding so the central peak can't set the scale.
  Gamma 0.3 is applied to the data. **Log** is the alternative, with its own limits.
- Large images are binned rather than cropped, so the FFT covers the whole field. The finest
  frequency kept is about 30 pm and the padded size is at most 4096.
- It opens on the same frequency range at every magnification: up to 10 per nm from the centre to
  the pane's nearer edge, or the whole FFT if the image doesn't reach that far (uncalibrated: the
  central 36%). Calibrated in 1/nm where the image is. Its pan and zoom are its own and stay at the
  same reciprocal-space scale as you flick between magnifications. Any new FFT view should keep its
  place in 1/nm the same way (`FftView` in `app/src/fft_pane.rs`). (The tool windows' FFT views,
  which worked in fractions of the picture, were set aside with those windows.)
- **Right-click menu:** Window (Hann, Blackman, Off), Padding (None, 2x, 4x), Contrast, Display
  (Cartesian, Log-polar), FFT from (Whole image, Rectangle, Circle), Rulers on image, Lines across
  the whole image, Clear marks, Reset view, Swap with the main area. These change the FFT display
  only, never a filter, last for the session and write nothing to disk. The menu also has Copy
  FFT, Export FFT PNG… and Copy all panels; the image's right-click menu has Copy all panels too.
- The swap button in the pane's corner exchanges the image and the FFT.

### (b2) Spot marks and rulers

- A click on the FFT marks the strongest spot nearby and its mirror, if one stands out from the
  noise. Clicking a marked spot removes it. Marks are view-only and never reach a filter or a saved
  file. Bragg apertures are placed on the FFT in the main area while that filter is selected.
- Each mark draws a short **ruler** on the image: 9 parallel lines at the true spacing, along
  the lattice planes, with an arrow and a label such as `0.277 nm · 32°`. The angle is measured
  from the image's horizontal, anticlockwise. It starts at the centre of the view and can be
  dragged. If the lines would be under about 4 screen pixels apart they are left out, with a hint
  to zoom in.
- The lines are placed on the fringes using the pixels **under the ruler itself**, so they stay on
  the real fringes wherever it is dragged, even on a drifting lattice.
- Each mark and its ruler share a colour. With two marks the angle between them is shown.
  Uncalibrated images read in px and 1/px.
- Marks belong to their image and last for the session, in memory only.

### (b3) FFT region

- **Region**, in the small FFT pane's corner (on the tools bar while the FFT is in the main area),
  draws a square or a circle on the image. Drag
  inside it to slide it, drag an edge or corner to resize it (32 px up to the image). Dragging
  outside it still pans.
- The FFT follows live while sliding, and says what it shows, such as `Region 512 x 512 px`.
- A region is padded to the same size as the whole image's FFT, so frequency bins line up and spots
  stay in place when the region changes.
- Flicking keeps the region on, at the same relative position and the same size in nm (or the same
  fraction of the image if either image is uncalibrated).

### (c) Compact layers

- One compact row per layer: visibility, name, short summary, delete. Rows drag to reorder.
- Clicking a row selects it and opens it in place with its one to three main settings. The rest
  of its settings, its plot and explanation are in the settings bar under the main view (Nick,
  2026-11-24; set aside: a **More** fold in the row, which made the layers panel long and hid the
  plot in a narrow column). One row is open at a time. Ctrl or Shift-click selects several. Esc or clicking
  empty space deselects. Slow layers keep Run, Stop and progress in their row. Set aside 2026-11-24:
  the **Open window** pop-out, which competed with the settings bar; see `docs/viewer.md`, What
  tools add.
- Each filter declares its main settings. The list is below, for Nick to correct.

### (d) Comparison

- The view bar `After | Before | Residual | Split image | Split FFT` appears in the middle of the
  tools bar only while a layer is selected, in space that is always reserved, so the image never
  moves. (Set aside: a View menu option to hide it.)
- One layer: its input against its output. Several: the input of the lowest against the output of
  the highest. Deselecting returns to the final image.
- Before and After share their limits, unless the filter's output is a different quantity (Sobel,
  entropy, Channel mix, Strain (GPA), "show what was removed"), which keeps its own.
- **Residuals always use a diverging colour map** (CMasher `iceburn` unless another is chosen in
  Display), centred exactly on zero,
  with symmetric limits, one adjustable limit, and gamma applied symmetrically.
  - Image residual: Before minus After.
  - FFT residual: |FFT Before| minus |FFT After|, with the same window, padding and region.
- Save and copy are unaffected by the comparison view.

### Arrow keys

Views have no letter keys: each is a visible control. The arrows follow where you are.

| Clicked last | Left, Right | Up, Down |
|---|---|---|
| The image, the FFT or the browser | Change image | A video's frames, otherwise a row in the browser |
| A layer, the layers panel or the settings bar | One small step of the layer's main setting | The layer above or below, stopping at the ends |
| A slider | One step of that slider | The layer above or below |
| The comparison bar | Step the view: After, Before, Residual, Split image, Split FFT, stopping at the ends | The layer above or below |
| In a text box | Belong to the text box | Belong to the text box |

**The arrows act on whatever was clicked last** (`docs/viewer.md`, Keys). A click on the image,
FFT or browser gives them to changing images; a click on a layer, the layers panel or the settings
bar to the layers, where Left and Right nudge its main setting; a click on a slider to that
slider; a click on the comparison bar to its views. Adding a layer leaves them where they were. A
thin coloured line shows where they are. Set aside: the arrows following the selection, as adding
a layer then moved them to the layers without showing it, and with the browser folded Esc was the
only way back; and Left and Right on the layers stepping the views (reason not recorded).

Esc, a click on empty space in the layers panel, or a click on a file goes back to browsing. Panning,
zooming, marking a spot or clicking in a pane does not. An accent line down the layers panel shows
that the arrows are on it. On a video with a layer selected, frames are changed with the slider.

### Main settings of each filter

These show as soon as a row is opened. Everything else is in the settings bar. For Nick to correct.

| Filter | Main settings | In the settings bar |
|---|---|---|
| Gaussian blur | Sigma | |
| Median | Radius | Window |
| Wiener (local) | Radius, Strength | |
| Non-local means | Strength, Patch, Search | Patch weighting, Search area |
| Despike | Threshold, Radius | Window |
| Patch-PCA | Components | Patch size, Peak distance and threshold, Channels, Patches from, scree plot, run on all frames |
| Noise2Void | Average flips, and Output with DecoNoising | |
| FFT filter | Everything in the row: the plot, Keep, the band, Sharpness, Show on FFT | No settings bar |
| Wiener / ABSF | Strength | Method |
| FFT peak mask (Bragg) | Aperture, Softness | Output; spots, lattices, boxes and polygons placed on the FFT, and their list |
| Strain (GPA) | Output | Mask, Axes, Reference |
| Background flatten | Method, and the one setting that method uses | |
| Scan-line correction | Brightness, Shift, Strength | Fast scan, Show |
| Mains noise | Mains, Harmonics, Strength | Direction, Show, Dwell time, Flyback, Line sync |
| CLAHE | Tile size, Clip limit | |
| Sobel edges | None | |
| Local entropy | Window | Shape, Grey levels |
| Channel mix | Weights | |

Filters whose output is a different quantity keep their own contrast in a comparison: Sobel, local
entropy, Channel mix, Strain (GPA), and Scan-line correction or Mains noise when set to show what
was removed.

### (e) Log-polar FFT

Built: FFT right-click menu, Display: Cartesian or Log-polar. How it works and how its profiles
are averaged is in `docs/viewer.md`, The FFT.

## To decide

Open questions are in `TODO.md`, Decisions for Nick. The panel redesign's notes, other programs
and Nick's answers are in `docs/archive/panel_redesign.md`; Nick chose to build straight into the
app rather than a mock-up first.

## Build order

1. Main screen: panes, tools bar, compact layers, hidden info panels.
2. Comparing: After, Before, Residual, both splits, shared pan and zoom, shared contrast.
3. FFT: always visible and calibrated, follows you as you flick, with spot marks and a region tool.
4. The specialised views, one at a time, each designed with Nick first.
