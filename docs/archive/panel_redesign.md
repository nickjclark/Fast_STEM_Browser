# Panel redesign: notes

Status: notes for the redesign Nick is leading. Nothing here is built or decided unless it says
so. Section 5 is a proposal, for Nick to change. Options set aside stay listed with the reason.

Related: `docs/interface_design.md` (the main screen as built), `docs/code_map.md` (where the code
is), `docs/archive/look_study_2026-11-23.md` (colours and type).

## 1. Everything asked for so far

### The whole screen
- The look is bad and it isn't usable yet. Fixing colours alone doesn't fix it: the problems are
  the arrangement and how the panels behave.
- **Every panel collapsible, resizable and editable**, especially the browser. Collapsing must look
  good: perhaps a thin vertical line with a small arrow to click.
- Logical layout, extensible, fast. Not like Velox. A menu bar across the top (File, Edit, ...).
- Main image always the largest thing on screen.
- FFT always visible, smaller, top right.
- Layers panel bottom right, under the FFT.
- Most info panels are no use and should be optional, somewhere out of the way.
- **Right column, top to bottom: Info, FFT, Display (contrast), Layers.** Each hides in stages and
  expands. Info's first stage holds only the key facts (pixel size); it expands to show more.
- Docking (dragging panels anywhere): not yet, perhaps later. It would suit a very large screen.
- Tools are not in the layers panel. Things in menus and right-click menus are fine.
- "The top bar is a random mixture of stuff."
- "You can't see the effects of stuff."
- Saves nothing on the computer by default, so panel sizes and arrangement last for the session
  unless the user turns on remembered settings.

### Browser
- Simple to find and view images, with live, very fast thumbnails.
- System Open dialogs, Back, Forward, Up, a clickable path, subfolders. Add folder belongs by the
  path at the top left, not in the middle.
- Collapses to the left.
- Recent folders only when the user opts in (it needs something saved).
- Later: metadata for browsing, filtering and sorting (the engine reads it, about 5-11 ms a file).

### Layers and settings
- Layers work like editable history, a bit like Photoshop. A simple list. No named groups. Select
  several to compare across them.
- Main settings (such as strength) appear when a layer is clicked, but **not all of a filter's
  settings can be hidden in the layers panel**.
- **In the layers panel, a layer's main setting (one or two sliders) can expand below its row.
  Every other setting of the selected layer goes in a bar along the bottom of the main view**,
  under the image or the FFT, whichever is in the main area. View options that depend on the
  selected layer go in a bar along the top.
- Tools that need it get **their own specialised view, designed for that tool**. Not every view can
  use the same frame: no template.
- Peak mask: complete rethink. Radial filter: the FFT and its radial profile, two sliders for min
  and max (band pass) or one (low or high pass), and a falloff slider. ABSF undecided. Wiener is
  probably an ordinary filter, not an FFT one. Bragg spots are always picked by hand in a view,
  never automatically.
- Patch-PCA and spectrum-image PCA: one view, manual or automatic, multichannel when several
  channels are loaded.
- Noise2Void: the image shown at every iteration, with Stop.

### Comparing
- For a selected layer or layers: After, Before, Residual, Split image, Split FFT. Pan and zoom
  together. Flicking between two, or side by side. The bar only appears when a layer is selected
  and can be turned off.
- Before and After share contrast. Residuals always use a diverging colour map, image and FFT.
- Later: comparing two different images.

### Display
- An active view (the pane last pressed). Its gamma, min, max, and Normal or Log for the FFT, are
  what the display controls change. Extra views inherit from the main view.
- **Histogram: no sliders underneath. Drag min and max directly on the histogram, each with a small
  handle at the bottom. Dragging min past max inverts the map.**
- Colour maps: torch or ember as default (torch now). Far future: an OKLCH (or CAM16-UCS) colour
  map designer, including 2D maps.

### FFT
- Window (Hann by default) and padding, from right-click. FFT of a region you can slide around.
- **Every FFT opens on the same spatial-frequency range**, set by the pixel size, not the image's
  size in pixels (done 2026-11-24).
- Click a spot: its spacing and direction drawn on the image.
- Log-polar view with angle and radial profiles either side, 0 to 180 degrees only.
- Later: lattice fitting with triangular and rectangular sets of spots, labelled reflections,
  spacings, with a slick GUI and the mouse feeding back.

### Keys
- Arrow keys used a lot, few other shortcuts. Letter keys for views removed: clicks only.
- On the layers, Left and Right must not change image.
- Videos: Left and Right change file, Up and Down step through frames.
- See section 5, item 6, for the arrow-key problem found on 2026-11-24.

### Still to come that will need space on screen
Measuring (profiles, distances, angles, statistics), lattice fitting, metadata, spectrum images
(EELS, then EDS), Noise2Void's live view, live mode (load files as they are saved), comparing
images, export, series align and average, batch (rare: apply as you scroll), atom column finding
(maybe), GPA and DPC (later), the colour map designer (far future).

## 2. What is on screen today

```
+--------------------------------------------------------------------+
| File  Edit  View  Image  Process  Help                     (menu)  |
+------+-------------------------------------------------+-----------+
|      | Display  Fit  1:1  FFT region  Filters...  | After Before... |
|  B   +-------------------------------------------------+-----------+
|  r   |                                                 |  FFT      |
|  o   |                                                 |  (small   |
|  w   |               main image                        |   pane)   |
|  s   |                                                 +-----------+
|  e   |                                                 |  Layers   |
|  r   |                                                 |  Info     |
+------+-------------------------------------------------+-----------+
| file . size . pixel size . value . d-spacing        video controls |
+--------------------------------------------------------------------+
```

| Part | Today | Problems found |
|---|---|---|
| Menu bar | File, Edit, View, Image, Process, Help | Process has greyed-out Patch-PCA and Noise2Void items |
| Tools bar | Display (a popup with colour map, histogram, gamma), Fit, 1:1, FFT region, filter menus by group, channel, and the comparison bar at its right | Mixed: view controls, a tool, filters and comparison in one row |
| Browser | Back, Forward, Up, path, grid or list, name filter, Newest, Subfolders | Folds to a 24-point grey strip with a "»" button. Resizable |
| Right column | Small pane (FFT) above Layers and the optional info panels | Resizable. The FFT and layers can't be folded |
| Layers | One row per layer; the open row shows main settings and More | Too many settings end up here; slow layers' plots too |
| Tool window | A floating window with tabs for a layer's plots | Set aside, still in use until specialised views exist |
| Status line | File, size, pixel size, value under the pointer, d-spacing; video controls at the right | |
| Display popup | Histogram with sliders underneath for min and max | Nick: janky. Handles on the histogram instead |
| Look | Dark theme | Bars of 26, 30 and 32 points; text at eight different sizes; slightly blue greys |
| Keys | Arrows follow "browsing" or "on the layers" | Adding a layer takes the arrows with no sign; with the browser folded only Esc gets them back |

All panel positions are in `app/src/layout.rs` since 2026-11-24, so moving, folding or resizing a
panel is now an edit in one file.

## 3. How other programs do it

| Program | What it does | Worth taking | Not for us |
|---|---|---|---|
| **Lightroom Classic** | Four edge panels round the image: folders and collections left, adjustments right, filmstrip bottom, modules top. Each folds with a thin bar and a small triangle on its outer edge. Tab hides both side panels. Panel sections fold, and "solo mode" keeps only one section open | The thin fold bar with a triangle (Nick's idea). Solo mode for the right column. Filmstrip as an option. Tab to see only the image | Modules that replace the whole screen for every job. Users complain that the fold bar is too easy to hit by accident |
| **darktable** | Same arrangement. A triangle on each panel's outer edge folds it. Panel widths drag. Tab fills the window with the image. Panel sizes and visibility are kept separately for each view. Processing modules are collapsible sections in the right panel, with search and favourites | Remembering panel state per view (main screen vs each specialised view). Collapsible module headers. A search box for filters | Hundreds of modules; too much in one column |
| **Photoshop** | Panels dock in columns, collapse to icons, drag anywhere, stack as tabs. Saved workspaces | Panels that shrink to an icon strip instead of vanishing | Floating panels over the image, which Nick rejected. Workspaces were set aside |
| **Affinity Photo** | "Personas": separate screens for separate jobs (Photo, Liquify, Develop, Tone Mapping, Export), each with its own tools and panels | The closest match to Nick's specialised views: each job gets its own screen, designed for it, with an obvious way back | A persona bar always on screen |
| **VS Code** | Activity bar of icons on the far left switches what the side bar shows; side bar and bottom panel fold; panels can move between areas | One thin icon strip that stays when the side bar is folded, giving a place for future panels (metadata, measuring) without new columns | Too many views for this app |
| **Blender** | The window splits into areas, each showing any editor; headers fold; a sidebar (N) per area | Areas that each show a chosen view, for comparing | Hard to learn; too much freedom |
| **napari** | Layer controls above the layer list on the left, canvas right, plug-in panels dock at the edges | Controls for the selected layer sit directly above the list | Controls change shape with each layer type, which jumps around |
| **Fiji / ImageJ, DigitalMicrograph** | Floating windows for everything | | Windows pile up over the image |
| **Velox** | Nick: definitely not | | |

What they share: **the image in the middle, panels on the edges that fold to a thin edge and drag
to any width, one key or click to see only the image, sections inside a panel that fold**, and a
separate screen for jobs that need their own layout.

Sources: darktable manual, screen layout (`https://docs.darktable.org/usermanual/development/en/overview/user-interface/screen-layout/`);
Adobe Lightroom Classic help, workspace basics (`https://helpx.adobe.com/lightroom-classic/help/workspace-basics.html`);
napari viewer tutorial (`https://napari.github.io/dev/tutorials/fundamentals/viewer.html`);
egui_dock (`https://docs.rs/egui_dock/`).

## 4. Choices to make

### A. Fixed places, or panels you can drag anywhere?
- **Fixed places, each folding and resizing** (Lightroom, darktable). Predictable, the simplest to
  build, and the layout file already supports it. egui 0.37 can animate a panel between a thin
  folded strip and its full width.
- **Docking** (Photoshop, VS Code): drag a panel to any edge, or stack panels as tabs. The
  `egui_dock` library does this. More freedom, but more to learn, and the arrangement would need
  saving between runs, which only happens if the user turns remembered settings on. Its version must
  match egui 0.37 (not checked).
- Earlier review recommended against docking unless Nick wants users to drag panels around. "Editable"
  may mean exactly that, so this is Nick's call.

### B. Where the browser goes
- Left column, as now, folding to a thin edge.
- Or a filmstrip along the bottom (Lightroom, darktable), which keeps the full width for the image
  and suits flicking with Left and Right. The left column would then be for folders only.
- Or both, with the filmstrip shown while the left column is folded.

### C. The right column
- Sections with headers that fold: FFT, Display (histogram with handles, colour map, gamma),
  Layers, Info. Optional solo mode (opening one folds the others).
- Whether the FFT stays always visible (agreed) or can fold like the rest.
- Whether Display moves out of the tools-bar popup into this column, so the histogram is always
  there to drag.

### D. Specialised views
- Each takes over the centre, and perhaps the edges, with its own design (like Affinity's
  personas). How you get in (a button in the layer's row, a menu) and out (Esc, a Done button)
  is decided per tool.
- Panel visibility and sizes kept separately for the main screen and each view (darktable).

### E. The tools bar
- Split by purpose: view controls (Fit, 1:1) by the image; filters in the Process menu and a
  search box; comparison on its own bar that appears with a selection. Or remove the tools bar and
  rely on menus, right-click and the panels.

### F. Seeing only the image
- One key (Tab, as in Lightroom, darktable and Photoshop) or a button to fold every panel and fold
  them back. It would be one of the few shortcuts.

## 5. Proposal (for Nick to change)

1. **Fixed places, everything folds and resizes.** Each edge panel folds to a thin line with a
   small arrow, the same everywhere. Clicks on the line are hard to make by accident: the arrow is
   the target, not the whole bar.
2. **Left: browser.** Folds to the thin line. Optional filmstrip at the bottom when it is folded.
3. **Right column: sections that hide in stages**, in this order (Nick, 2026-11-24): Info, FFT,
   Display (contrast), Layers. Info's first stage is only the key facts (pixel size); it expands to
   show more. FFT and Display also hide and expand. Set aside: the order FFT, Display, Layers, Info
   with Info folded by default, which was my first proposal.
4. **Display as a section**, with the histogram and its draggable handles, so contrast is changed
   without opening anything.
4a. **Layer settings in two places** (Nick, 2026-11-24). In the layers panel each row has its main
   setting (one or two sliders), which can expand below the row. Every other setting of the selected
   layer goes in a bar along the bottom of the main view, under the image or the FFT, whichever is
   in the main area. View options that depend on the selected layer go in a bar along its top.
5. **Specialised views take the centre**, each designed with Nick, with panel state kept per view.
6. **Arrow keys follow the last area clicked**, shown by a thin coloured edge on that area. Click the
   image or browser to change images; click the layers to move between layers. Adding a layer shows
   its settings but leaves the arrows where they were. On the layers, Left and Right flick Before
   and After (to be confirmed: today they step through all five views).
7. **Tab hides and restores all panels** (to be confirmed: Nick wants few shortcuts).
8. **One size scale** for bars and text, from the look study.

## 6. How it would be built

- Panel positions, sizes and folding: `app/src/layout.rs`.
- Folding: egui 0.37 panels animate between two widths (`show_animated_between_inside`), so a
  folded panel can be a thin strip with its arrow.
- Sections that fold: egui's collapsing headers, restyled.
- Before the redesign, still to do from the restructure: automatic numbering of image panes (so new
  panes can't overwrite each other) and one list of menu commands and shortcuts (so moving a button
  keeps its behaviour and greys it out when it can't run). See `docs/archive/review_extensibility_2026-11-23.md`.
- Checks: screenshots before and after each change in the same window size, and Nick looks.

### Build order (Nick chose straight into the app, 2026-11-24)

1. Done 2026-11-24: strips along both window edges with a small arrow to fold the browser and the
   right column; the right column as Info, FFT, Display, Layers, each folding at its header; the
   FFT's drag handle; Info's short view; Display moved out of the tools bar, short (histogram) and
   full (More).
2. Done 2026-11-24: Info's full view: everything in the file, with a search box and pins to add
   to or remove from the short view (pins last for the session).
3. Done 2026-11-24: Display: min and max handles dragged on the histogram, dragging past each
   other inverts; a colour strip shows what each value gets; double-click resets; the Min and Max
   sliders are gone.
4. Done 2026-11-24: the settings bar along the bottom of the main view, resizable, for the
   selected layer: explanation and plot on the left, other settings side by side; each layer row
   keeps its main settings. The More fold in the row is gone.
5. Done 2026-11-24: arrow keys act on whatever was clicked last (images, layers, one slider, the
   comparison bar), shown by a thin accent line; adding a layer leaves them where they were.
6. Done 2026-11-24: the browser glides to the current file while flicking (most of the way in a
   tenth of a second, so it keeps up with a held key; the mouse wheel stops it). Switching
   between grid and list still jumps. Browsing speed unchanged: about 1 ms from key to image on
   the 154 local EMDs in `Kasia 2D metals/20260625 Iliad session`, tapping or holding.

### After trying it (Nick, 2026-11-24)

- **Top bar:** done the same day: view controls on the left, comparison views in the middle,
  filters on the right. Nick still finds the view bar jank; to find out why.
- **The Open window pop-out is gone (done 2026-11-24).** It competed with the settings bar. Its comparison views are
  the same as the view bar's in the main area (Removed is Residual, the FFTs are Split FFT).
  What only it had now lives elsewhere: Bragg spot picking and the FFT filter's mask, on the FFT in
  the main area while the layer is selected; the Details page (what scan lines, mains and PCA
  measured, PCA's scree plot and components), in the settings bar. Bragg picking is to be rewritten.
- **Patch-PCA is jank and doesn't follow the old app's logic.** The Python app went through four
  steps: 1 find peaks (raw against smoothed), 2 template size, 3 decompose and choose the cutoff
  (and components to leave out), 4 repeat: find peaks again on the denoised image and run again,
  still cutting patches from the original (`denoise_auto(passes=...)` and the wizard's Refine
  button in `../Patch_PCA_denoise/src/patch_pca`). The Rust layer runs once with every setting
  at once, with no second pass.
  Decided (Nick, 2026-11-24): each pass is its own Patch-PCA layer, since the passes often
  need different settings. A layer finds peaks on its input and cuts patches from the level chosen
  in Patches from (the original by default); its own smoothing is gone, as a Gaussian blur below
  does that. Done the same day. Set aside: one layer with a Passes setting (one set of settings
  for both passes), and two layers where the second cuts from its own input (denoises twice).
- **Patch-PCA does not work (Nick, 2026-11-24, after trying the layers version).** Moving the
  settings does not change where the peaks are: the peak search is broken. Nick's requirements:
  - Showing the components and the component maps are view options in the top bar.
  - Showing the peaks draws them on the peak search image (the layer's input), not the result.
  - The view and UI are poorly thought out and need redoing.
  Known faults in the code: the peaks shown come only from the finished fit, so they lag a run
  behind; with two Patch-PCA layers the circles always show the first layer's peaks; the circles
  are drawn on the result. The cause of the search not following the settings is not yet found.

## 7. Questions for Nick

1. Fixed places with folding and resizing, or panels you can drag anywhere (docking)?
2. Browser on the left, a filmstrip at the bottom, or both?
3. Should the FFT be able to fold like everything else?
4. Display (histogram, colour map, gamma): a section in the right column, or a popup as now?
5. What should the tools bar keep, if anything?
6. Tab (or a button) to see only the image?
7. On the layers, Left and Right: flick Before and After, or step through all five views?
8. Mock-up first (screenshots of the real app with panels moved), or straight into the app?

### Nick's answers, 2026-11-24

- **1. Docking:** undecided. Tempted not to have it yet, but it would suit a very large screen and
  it would be nice to give users that freedom. So build fixed places first, keeping each panel's
  contents separate from where it sits (as `app/src/layout.rs` already does), so docking can be
  added later without redoing the panels.
- **3 and 4. Right column:** Info at the top, then FFT, then Display (contrast), each hiding in
  stages and expanding. See proposal 3 and 4.
- **5. Tools bar:** the top bar becomes view options for the selected layer, and the selected
  layer's full settings go in a bar along the bottom of the main view. See proposal 4a.
- **FFT zoom:** every FFT opens on the same spatial-frequency range, set by its pixel size, not its
  size in pixels. Done 2026-11-24: up to 10 per nm from the centre to the pane's edge, or the whole
  FFT if the image doesn't reach that far (`docs/viewer.md`, FFT).

- **2. Browser:** stays a left column, as now. Set aside: a filmstrip along the bottom, because
  Nick prefers the column and the bottom of the main view is for the settings bar. Wanted: when
  flicking with the arrows, the column glides to keep the current file in view rather than
  jumping (today it jumps a row at a time). It must keep up when a key is held down.

- **6. See only the image:** not now, perhaps later. The image is already the largest thing, the
  browser folds away, and the bottom bar is only there while a layer is selected.

- **7. Arrow keys act on whatever was clicked last.** A layer: Up and Down move between layers,
  Left and Right nudge its main slider one small step. A slider in the layer's settings: Left and
  Right nudge that slider. A view button on the comparison bar: Left and Right step through the
  views until something else is clicked. The image or browser: Left and Right change image. Set
  aside: Left and Right stepping the comparison views whenever a layer is selected (today's
  behaviour), and only flicking Before and After; Nick wants them to change the setting.

Still open:
8 (mock-up first), and these new ones:
- Info (answered 2026-11-24). Closed: the header only. Short view: pixel size, image size in
  pixels, field of view, voltage, dwell time, detector, date and time. No magnification. Anything a
  file doesn't have is left out, not shown blank. Full view: everything in the file, each item with
  a pin; pinning adds it to the short view, and the short view's own items can be unpinned there.
  Pins last for the session unless the user turns on remembered settings.
- FFT and Display stages (answered 2026-11-24). FFT: closed (header only) or open, no larger
  stage: to see it bigger, Swap puts the FFT in the main area and the image in the side pane.
  Display: closed, the histogram with its min and max handles, or everything (colour map, gamma,
  Normal or Log). It shows the settings of the active view, image or FFT, and the image's when
  neither is active.
- Which one or two settings count as each layer's main setting: decided per tool, when the tools
  are gone through one by one.
- Bottom settings bar with no layer selected (answered 2026-11-24): there is no bar. It appears
  only while a layer is selected.
- Tool screens and the bottom bar (answered 2026-11-24): a tool's settings go in the bottom bar
  there too. The bar can be resized taller, and holds the tool's plots as well as its sliders: for
  the radial filter, the radial profile with its min and max is in the bar, under the FFT in the
  main area. What is inside the bar is still designed for each tool.
