# Nick's walk through the window, 25 Nov 2026

Each point as Nick gave it, turned into work. Numbers follow the list he answered.

## New
- Read HyperSpy files. Done: `.hspy` reads, images and series, checked against HyperSpy. `.zspy`
  set aside (`PLANNING.md`).

## 1. Menus
- Edit > Copy image: not understood, looks like filler. Remove it. Done: copying is in the right-click menus of the image and FFT.
- View menu: not understood. Comparison bar (the toggle for the view bar) to go or move. Done: View and Edit menus gone; the menu bar is File, Image, Filters, Help; the view bar is always there; Theme is in Settings.
- Speed figures should have been removed: remove them, code included. Done (the benchmark switches still time things).
- Process: drop the two greyed items (Patch-PCA denoise, Noise2Void). Filters shouldn't sit in a submenu. Done: a Filters menu lists them in their groups.
- Rename "Layers" to "Filters" throughout. Done in the window and the manual.

## 2. Settings window
- No explanatory text at all (done in fc31962).
- An option to choose where things are saved. The default stays as now (AppData). Done: Folder in Settings, with Change and Default; files are moved.

## 3. File browser
- Mostly good.
- Replace the tile size control with a number of columns, 1 to 4. Done.
- Filter by metadata, pixel size in particular, using what is already read for the thumbnails. Done: a button beside the filter box, with Pixel size, Size, Frames and Channel. Magnification and beam energy aren't read with the thumbnails, so they aren't offered.

## 4. Edge strips
- Put the arrow on the inner side of the strip, with a slightly larger button around it. The button bulges round the arrow; the strip itself doesn't get wider. Done: the strips sit between each panel and the image.

## 5. Tools bar and measuring
- Fit and 1:1 are good.
- FFT region: to be unified with one set of shape tools (rectangle, circle, polygon) with a good UI, used by every region tool. It may not belong on this bar. Done: one shape module; Region statistics has all three shapes; the FFT region is a rectangle or a circle (a polygon is set aside: its sharp edge streaks the FFT), and its switch moved to the FFT's own controls (the small pane's corner, and the tools bar only while the FFT is in the main area).
- Distance is good. Right-click a marker to select or delete it. Done: right-click a measurement for Delete.
- Distance should work on the FFT when the FFT is in the main area. Done: Distance and Angle, reading |g| and the spacing 1/|g|, kept apart from the image's measurements.
- The FFT pane needs 1:1, Fit and a default zoom button. Done: Fit, 1:1 and Reset in the small pane's corner, and on the tools bar when the FFT is in the main area.
- A line profile's line colour matches its plot. Done.
- A Clear all button for measurements in the bottom bar. Done.
- Bug: dragging a line profile makes the bottom bar keep growing taller. Done: the plot asked for more height than the panel had; the scripted check now drags a profile and checks the height.
- The line profile plot needs a scale, and measurements on the plot itself. Done: both axes, and spans dragged across the plot (any number, draggable, also marked on the line in the image) give their length and the change in value. Nick, 25 Nov: the plot was small and it wasn't clear which profile was plotted. Done: the plot takes most of the panel's width, the panel starts taller, and numbered buttons above the plot pick the profile.
- Remove "Put the tool away". Esc or right-click puts the tool away. Done.

## 6. View bar
- Good. In the split views, show an echo of the cursor in the half it isn't over. Done: a small crosshair.

## 7. Main image
- Scale bar: black with a white outline, no box behind it, a bigger label to the left or right. Done: label above, from the outer end, white or black by the picture under it; the same in PNGs and pane pictures.

## 8, 9. Status bar, Info
- Good.

## 10. Small pane (FFT)
- Good. The colours of the FFT peak marks and lines must contrast on each image.

## 11. Display
- Good. Reverse may not be needed if the min and max handles can be swapped.
- Ideas offered: a gamma or log setting, a one-click contrast that saturates 0.1 % at each end.

## 12. Layers (Filters) panel
- Good.

## 13. Settings bar under the image
- Seems fine. Each filter's bar to be gone through one by one.

## 14. Measuring panel
- Covered under 5.

## 15. Saving and exporting
- Not tried yet.

## 16. Keep layers when changing image
- Good.

## 17. Patch-PCA
- Patch size (the template size) wasn't found. It is in the Patch-PCA row in the filters list.
- Patch size in nm, not px, falling back to px without a calibration. Done.
- Component strength plot in the bottom bar:
  - click a bar, or near it, to show that component and its map
  - drag a handle on the plot to choose how many components to keep
  - the plot is too long and wide: make it 1.3 as wide as it is tall
  - put the components beside the plot, not below it
  - while the handle is dragged, the strip of components scrolls with it, so the line between
    kept and left out moves past
  - Done: the component bar at the top of the settings bar after a run, with all five of these

## 18. Bragg (FFT peak mask): a big rethink
- Before and After are confusing here.
- Tools needed:
  - drag apertures
  - add a hexagon of spots, or a rectangular array of spots
  - buttons to add higher orders and fit them
- Layout: the FFT (always Before, larger) beside the image (After by default, with the split views available).
- Spot finding shared with other tools, with automatic lattice finding.
- Two lattices: a twisted sample or overlaid materials, split apart. Suggested supermoiré between two lattices.
- Done (hand tools), see `docs/bragg_design.md`, "What was built":
  - the FFT beside the image
  - snapping, hexagon, rectangle, orders and Fit
  - dragging, Keep/Remove
  - twist, mismatch and moiré
  - Duplicate to split
  - overlay colours chosen together

  The automatic lattice search was tried on 11 real images and set aside: it found nothing on 4
  with clear lattices.

## 19. FFT filter
- One slider with two handles for a band-pass. Done.
- Maybe no bottom bar: the plot with its two handles, and a sharpness slider. Done: all in the filter's row, no settings bar.
- The Gaussian / Butterworth choice isn't wanted. Done: Butterworth only, its order as Sharpness (Gaussian set aside).

## 20. Other filters
- To be gone through one at a time later.

## 21, 22. Video, keyboard shortcuts
- Video OK. Shortcuts not looked at yet.

## Additions offered, and Nick's answers
- Small pixel sizes shown in nm, not "0.003 µm": yes. Done.
- Beam energy and detector read with the thumbnails, for the metadata filter: yes. Magnification: no, pixel size is better. Done (Voltage and Detector).
- Measuring on the line profile plot: already asked for (under 5). Done.
- Column fitting (2-D Gaussians on the peaks): not yet.
- Strain mapping (GPA): maybe, with column fitting; needs a much better tool to be reliable.
- Pixel size from a known lattice spacing on the FFT: asked why.
- Radial and angular profiles of the FFT: already asked for. Where they go in the window is still to work out.
- Frame alignment and averaging, saved recipes and batch: not wanted for now.
- Two files together: later, as composite images (difference, sum, mixing), probably after each is processed. How it would work in the window is open.
