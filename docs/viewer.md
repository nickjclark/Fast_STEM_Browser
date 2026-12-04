# Fast STEM Browser: user manual

A fast viewer and workbench for STEM images and 4D-STEM scans: a file browser on the left, the
image in the middle, and the FFT, display settings and live filters on the right.

## Getting it

Download the file for your computer from the project's **Releases** page on GitHub:

- **Windows:** the `...-windows-x64.zip`. Unzip it anywhere and double-click
  `fast_stem_browser.exe`. The first time, Windows may say it protected your PC: choose **More
  info**, then **Run anyway**. Make a shortcut to it if you like.
- **Mac (Apple silicon):** the `...-macos-arm64.zip`. Unzip it and drag **Fast STEM Browser** into
  Applications. The first time, right-click it and choose **Open**, then **Open** again, as it
  isn't signed by a registered developer.
- **Linux (Ubuntu 22.04 or newer):** the `.deb`. Install it with
  `sudo apt install ./fast-stem-browser_*.deb`; it appears in the app menu. More in
  [linux_build.md](linux_build.md).

Noise2Void needs an add-on of 1 to 4 GB, which the program offers to download the first time you
use it. Nothing else is installed or written to your computer unless you turn it on in Settings.

To build it yourself: [windows_build.md](windows_build.md), [mac_build.md](mac_build.md) and
[linux_build.md](linux_build.md).

## First steps

1. **Open folder** at the top left (or Ctrl+O), or drop a folder or file on the window. The folder's
   images appear as thumbnails on the left.
2. Click a thumbnail, or press ← and → to flick through them. Drag the image to pan, use the wheel
   to zoom, double-click to fit.
3. The right column shows the file's details (Info), its FFT, the contrast and colour map
   (Display) and the filters.
4. Add a filter from the **Filters** menu, and drag its sliders: the image follows
   as you drag. **Before** and **After** compare it with the original.
5. **File › Save** (Ctrl+S) keeps the result with its calibration; Export TIFF and Export PNG are
   beside it. Right-click the image to copy it for a slide.

Help › Keyboard shortcuts lists every key; the rest of this manual says what each part does.

## Running it

With no folder on the command line the viewer opens nothing. Use **Open folder** at the top left.
A folder path opens that folder. A file path opens its folder with that file selected.

Options:

| Option | What it does |
|---|---|
| `--threads N` | Use only N of the processor's threads, for a slower PC: the whole program is held to them, the Noise2Void trainer too (on a Mac, each kind of background work is held to N) |
| `--integrated` | Draw with the processor's built-in graphics instead of the graphics card |
| `--software` | Draw without any graphics hardware, using Windows' software renderer (WARP) |
| `--verbose` | Print details such as the graphics adapter in use. Normal start-up prints nothing |
| `--help` | List the options, and quit |
| `--version` | Print the version and the commit it was built from, and quit |

On Windows, when Vulkan offers a separate graphics card the viewer sets up only Vulkan, which
starts 0.2 s sooner than setting up DirectX 12 too; it draws on the same card either way.
Otherwise, and with `--integrated` or `--software`, both are set up. Setting
`WGPU_BACKEND=dx12` before starting it uses DirectX 12 instead.

On Windows, started from a Command Prompt or PowerShell, the text comes after the next prompt,
as the terminal doesn't wait for a windowed program. The test options (`--bench`, `--screenshot`
and others) are only in a build made for developers: see "The dev build" in `CONTRIBUTING.md`.

Keys:

| Key | What it does |
|---|---|
| ← → | Act on whatever was clicked last. The image, FFT or browser: previous / next image. A filter's row, the filters panel or the settings bar: one small step of the selected filter's main setting. A particular slider, also in an open row that isn't selected: one step of that slider. Held down on a setting, it shows quick previews and works out the full result once let go. The comparison bar: step the view (After, Before, Residual, Split image, Split FFT, Divider), stopping at the ends |
| ↑ ↓ | The image, FFT or browser: on a video, previous / next frame, hold to scroll at 30 frames per second; otherwise a row in the grid or list. Anything else: the filter above / below |
| Esc | Close a menu, or deselect the filters and go back to browsing (with several boxes selected, back to the one clicked last) |
| Ctrl+C, Ctrl+V, Ctrl+D | On the Graph with the pointer over it: copy, paste and duplicate the selected boxes |
| Delete | On the Graph: remove the selected boxes, or the wire clicked |
| Home, End, Page Up, Page Down | Jump |
| Ctrl+S | Save |
| Ctrl+Z, Ctrl+Y (or Ctrl+Shift+Z) | Undo, Redo the last change made to the file, on any of its channels, and say what was undone in the status line for a few seconds ("Undo: Gaussian blur, Sigma"; a change on a channel that is not on screen adds its name). A step is the file's whole graph, its measurements and the pixel size set by hand, which goes back only on the channel it was set on. Moving boxes and Tidy are steps (moves one after another are one); showing a box's picture or settings is not. Undo never changes the file, and the picture keeps showing what it shows unless that box is gone. Each file keeps its own history until the viewer closes, 200 steps; a drag, or placing an angle or polygon, is one step. What the viewer changes by itself (filters carried from the last image, a lattice passed from the FFT peak mask, Patch-PCA renumbering its components) is not a step of its own |
| Space | Play / pause a video |
| T | Tick or untick the image, to choose files for Batch (Ctrl+click a thumbnail does the same) |
| Ctrl+E | Switch the Filters between List and Graph (a file whose filters are a graph stays on Graph) |
| Ctrl+A | Tick every file the browser shows: after the filter box or the metadata filter (Pixel size, say), all those files |
| , and . | Previous / next frame of a video, wrapping round at the ends |
| Ctrl+O | Open a folder |
| Ctrl+L | Type or paste a path |
| Alt+Left or Backspace | Back |
| Alt+Right | Forward |
| Alt+Up | Up one folder |
| Enter | Open the subfolder picked out |

**Where the arrows go.** The arrow keys act on whatever was clicked last. A thin coloured line
shows where they are: down the left of the filters, round a slider, or under the comparison bar.
Nothing extra is shown while they are on the images. Adding a filter from a menu leaves them where
they were, so you can keep flicking through images. With no filter selected they always change
image. A step is a hundredth of a slider's range (of the ratio on a logarithmic slider), or one
for whole numbers; a setting on Auto starts from the value the program chose.

Fit, 1:1, Before and After, grid or list, and the channel are visible controls, with no key. A menu item
that can't do anything at the moment (Save with no image, Next channel on a one-channel file,
Back with nowhere to go back to) is greyed out, and its shortcut does nothing.

Mouse: drag the image to pan, use the wheel to zoom, double-click to fit. On a trackpad, pinch to
zoom and move two fingers to pan, as in Preview; the same on the FFT, the log-polar view and the
4D panes. Help › Keyboard shortcuts lists the keys in the app.


## What it does

The main screen has:
- a menu bar across the top: **File** (open, recent folders, refresh, save and export, Settings,
  quit), **Edit** (Undo, Redo), **Image** (Fit to window, Actual pixels, Next channel),
  **View** (Browse, Graph, and on Windows Graph in its own window), **Filters** (every filter, in its group, and Keep filters when changing image) and **Help**
  (keyboard shortcuts), and at its right end **Undo** and **Redo** as two curved arrows, greyed
  out when there is nothing to undo or redo;
- the file browser on the left: Back, Forward and Up buttons, clickable path, filter, Subfolders,
  the order (Sort: Time, oldest first, by default; Name; Newest first), with ticked files a
  ✓ switch that shows only them (Image › Untick all clears them; ticks last until the program
  closes), a thumbnail grid (1 to 4 columns, filling the width) or a list. While you flick through images
  it glides to keep the current one in view, keeping up with a held key; the mouse wheel stops it;
- a tools bar: on the left Fit, 1:1 (and, with the FFT in the main area, Reset and Region), Measure
  and the channel when a file has several; in the
  middle, while a filter is selected, the comparison views; on the right the filter menus, or
  for a 4D scan or spectrum image with nothing or its Original row selected, the **4D** or
  **Spectrum** menu instead;
- the image in the middle, the largest thing on screen;
- the right column, top to bottom: **Info**, the **FFT** (the image when they are swapped),
  **Display** and **Filters**;
- one status line: file, size, pixel size, the value under the pointer, the d-spacing over the FFT,
  and video controls at its right.

The window carries no explanatory text: no tooltips, captions or instructions, only names, numbers
and short status and error messages. What each part does is in this manual.

**Folding and resizing.** A thin strip runs down the inner side of the file browser and of the
right column, between each and the image, with an arrow in a small rounded button at its middle.
Click the left arrow to fold the file browser away or bring it back, and the right arrow for the
right column; folded, the strip stays at the window's edge. Dragging a panel's inner edge resizes it; dragging it far enough in folds it.
Each section of the right column folds to its header with a click on the header. The handle under
the FFT drags it taller or shorter. All of this lasts for the session; with "Remember my folders and
settings" on, whether the browser and the right column are open is kept.

**Info** shows pixel size, image size, field of view, voltage, dwell time, detector, and the date
and time the image was acquired (Acquired). The last four are read from the file just after the image is on
screen. A fact the file doesn't record is left out.

**More** on Info's header lists everything the file records for the image (a few hundred values
for a Velox or DM file), with a search box. Each row has a pin: click it to add that value to the
short view, and click a filled pin to take it off. The key facts can be taken off the same way,
and put back from the rows under them. Pins last for the session. Above the list, **This file
holds** names the file's other channels and any spectrum images (each EELS cube's kind, scan size
and energy range; EDS is mentioned but not read). The browser marks such files on their tile,
for example "4 ch · EELS". Large blocks of numbers, such as
the pixels, are given only by their length.

Pressing in a pane makes it the active view, with a thin outline. **Display** edits the active
view's colour map, limits and gamma; its header says which view that is, and it follows the image
until the FFT is pressed. Folded open it shows the histogram; **More** on its header adds the colour
map, Normal or Log for the FFT, the black and white points as numbers, and gamma. There is one set
of settings for images and one for FFTs. The FFT's right-click menu also has its settings.

**The histogram's handles.** Under the histogram are a colour strip, showing the colour each value
gets, and two handles: dark for black (min) and light for white (max). Drag a handle, or anywhere
nearer it than the other, to move it. Drag one past the other to invert the map; the image, the
FFT, PNG files and copies all show it inverted. Double-click the histogram to go back to the
defaults. A line over the histogram is the response: how bright each value is drawn, from black at
the dark handle to white at the light one, bent by gamma. Right-click the histogram to show
**Counts** (on a log scale) or **Cumulative** (the share of pixels at or below each value), and to
hide or show the **Response curve**; the choice is the same for every histogram and lasts for the
session. A residual's two handles both set its one limit either side of zero. There are no Min and
Max sliders.

**Auto** (under the histogram, with More open) sets black and white so 0.1 % of the pixels are
saturated at each end. **Linear** and **Log** beside it choose the scale; the black and white
points stay where they are. On a log scale, values at or below a ten-thousandth of the brighter end
are black, so an image whose values span less than a factor of ten looks almost as it does on a
linear scale. Set aside: Auto pressed again switching to Log, which was the only way to Log.

### Colour maps

**Display** (with More) has a drop-down list of every map, each with its name and a gradient. They are grouped
as Standard (Grey, Inferno, Viridis, Neutral), Warm, Pink and purple, Blue, Green and Multicolour.

- **Trying a map:** hover over it, or move with the arrow keys, Page Up, Page Down, Home and End. It
  shows on the image straight away, but nothing is chosen yet.
- **Choosing:** click it or press Enter. **Esc**, or a click elsewhere, goes back to the map you had.
  The current map has a tick.
- **Images and FFTs** each have their own map, torch by default.
- **Residuals** each have their own too, iceburn by default. In the Residual view the list holds only
  the 12 diverging maps, so a residual can't be put on any other kind.
- **Saving:** PNG files and copies to the clipboard use the chosen map, reversed or not, and never one you are only
  trying. TIFF and HyperSpy files hold the data, with no colour map. Thumbnails stay grey.
- **Remembered:** with "Remember my folders and settings" on, the image's, the FFT's and the
  residuals' maps are kept, including Reverse.
- **Reverse** is ticked whenever the picture is the other way round, by Reverse or by the
  histogram's handles dragged past each other. Unticking it puts the handles back.

The screen, PNG files and the clipboard use the same colours, converted to 8 bits as matplotlib
does it.

Changing the map runs no filter again, so arrowing through maps keeps up even with filters on.

### The FFT

- **It follows what the image shows.** It is worked out in the background, and only while a
  pane shows it: with the right column or its FFT section folded (always, for a 4D file), none
  is made. It starts once the file or frame stops changing, so a held key queues nothing. The
  last FFT stays up until the next is ready. While a video plays it follows the frames as fast
  as it is worked out, skipping frames as needed, without slowing playback. While it is of an
  earlier image or frame, its caption says so and clicks on it are ignored.
- **The recipe is the Python app's:** Hann window, 2x zero padding, the magnitude with no mean
  removed. Black is the floor, white the brightest pixel outside a disc around the centre, gamma
  0.3 on the data. The disc is the central peak and its first side lobes, and grows with the
  padding. **Log** uses log10 of the magnitude, from the median to the same white.
- **Large images are binned**, so the FFT covers the whole field: down to about 30 pm and so that
  the padded size is at most 4096. The picture shown is at most 2048 across, each pixel the
  RMS of those it covers.
- **Pan and zoom** are in reciprocal space, so the scale holds between magnifications. A
  calibrated FFT opens showing up to 10 per nm from the centre to the pane's nearer edge (0.1 nm
  spacings), whatever the magnification, so one lattice's spots land in the same place. An image
  whose FFT doesn't reach that far opens on its whole FFT. An uncalibrated one opens on its central
  36%. Reset view, in the right-click menu, goes back to the same.
- **Zoom buttons.** The small pane has **Fit**, **1:1** and **Reset** in its bottom right corner.
  With the FFT in the main area, the tools bar's Fit and 1:1 (and Image › Fit to window and
  Actual pixels) zoom the FFT instead of the image, and a **Reset** button joins them. Fit shows
  the whole FFT, out to the Nyquist frequency on the pane's shorter side; 1:1 puts one FFT sample
  on each pixel of the screen, keeping the centre; Reset is the view it opens on. Pan and zoom
  are shared by every pane showing an FFT.
- **Right-click:** Window (Hann, Blackman, Off), Padding (None, 2x, 4x), Contrast, Display (Cartesian,
  Log-polar), FFT from (Whole image, Rectangle, Circle), Rulers on image, Lines across the whole image, Clear
  marks, Reset view, Swap. These change the display only and last for the session. The same menu
  has **Copy FFT**, **Export FFT PNG…** and **Copy all panels** (see Saving).
- **Swap**, the double arrow on the strip between the image and the right column, level with the
  small pane, or Swap in either pane's right-click menu, exchanges the image and the FFT. Set
  aside: a Swap button in each pane's corner, which looked out of place.

**Spot marks and rulers.** A click on the FFT marks the strongest spot nearby and its mirror, if
its power is at least 10 times the background at that frequency. A click on a mark removes it.
Each mark draws a ruler on the image: 9 lines at the true spacing, an arrow, and a label such as
`0.277 nm · 32°`. The angle is the direction of the spot from the image's horizontal, anticlockwise.
Drag a ruler to move it. Its lines are placed from the pixels within about 4.5 spacings of its
centre, so they follow a drifting lattice. Lines closer than 4 screen pixels are left out, with a
hint to zoom in. Marks belong to their image, last for the session in memory, and never reach a
filter or a saved file. A mark and its ruler take colours that stand out from the FFT's colour map
and from each other (see **Colours** under Measuring); right-click a mark, on the FFT or on its
ruler, for **Colour** and **Delete**.

**FFT region.** The FFT's own controls switch it on: **Region** beside Fit, 1:1 and Reset in the
small FFT pane's corner, or on the tools bar while the FFT is in the main area. Its shape is chosen
under FFT from in the FFT's right-click menu: **Rectangle** (a square) or **Circle** (the disc
inside that square, taken through a round window of the chosen kind, so the corners don't count).
A polygon isn't offered: its sharp edge would put streaks across the FFT. The region is drawn on
the image in the colour picked against the colour map, with a thin black or white outline. Drag
inside it to slide it, or drag an edge or corner to resize it (32 px up to the image). The FFT
follows live and says what it shows. The buttons in the pane's corner keep their text on one line
and are left out, Region first, when the pane is too narrow for them. A region is padded to the size of the whole image's FFT, so their frequency
bins line up. On another file it keeps its relative place and its size in nm, or its fraction of
the image if either file is uncalibrated.

**Log-polar.** Display › Log-polar in the FFT's right-click menu.
- The picture has angle across (0 to 180 degrees only, no repeat, the same angle convention as the
  rulers) and log |g| up. The central peak is left out. It uses the FFT's display settings,
  window, padding and region, and shares the spot marks.
- In the main area it has an **angle profile** and a **radial profile** along its edges, sharing
  its axes. Drag on one profile to choose the band the other averages over; double-click to reset
  it. The small pane shows only the picture.
- **The ordinary FFT in the main area** has the same two profiles in a strip under it: Radial,
  against |g| on a log scale (in /nm and nm), and Angle, 0 to 180 degrees. Dragging on one sets
  the band the other averages over, shared with the log-polar view. The bands are marked on the
  FFT above in light blue: two circles for the |g| band, and two lines through the centre for the
  angle band. Right-click either for
  **Save CSV…**: both profiles as a table (|g| and spacing, or angle, and the mean magnitude).
- **How the profiles are averaged.** Each pixel of the FFT's half-plane (0 up to 180 degrees) is
  counted once, in one cell of the picture. The angle profile at an angle is the plain mean of the
  magnitude over the FFT pixels at that angle within the chosen |g| band. The radial profile at a
  |g| is the plain mean over the FFT pixels at that |g| within the chosen angle band, and is drawn
  on a log scale. Because the mean is over FFT pixels and not over cells of the log scale, the log
  spacing doesn't change the relative height of peaks.
- A cell of the picture holds the RMS of its FFT pixels, so a small spot stays visible. Cells near
  the centre that are smaller than an FFT pixel read the FFT directly.

### Comparing

While a filter is selected, the bar in the middle of the tools bar offers After, Before, Residual,
Split image, Split FFT and Divider. One filter compares its input with its output. Several selected with Shift+click compare the input
of the lowest with the output of the highest; two selected with Ctrl+click compare their two results (below). Before and After share one contrast, unless the
filter's output is a different quantity. Residuals use a diverging colour map, `iceburn` unless you
choose another, centred exactly on zero, so the middle of the colour map is no change. The FFT residual is |FFT before| minus |FFT after|. Deselecting returns to
the final image. Click the bar, and Left and Right step through its views. **Copying uses the final image**, whatever the view. Save writes what the picture shows (see Saving).

Selecting a filter opens on After, except Crop and Rotate, which open on Split image so their
rectangle can be drawn on the input. Set aside: each filter opening on the view that suited it
(Split image for most denoising, Split FFT for the FFT filters, Residual for Background flatten),
as Residual was an odd view to land on.

In Split image and Split FFT, a small crosshair in the other half marks the point matching the
pointer, so the same feature can be found on both sides.

**Divider** puts both in one picture: Before left of a line you drag, After right of it
(double-click the line to put it back in the middle). It follows the pan and zoom of the split,
and is on the bar for a filter's Before and After as much as for two boxes.

**Two boxes.** Ctrl+click a second box (or its output's name, or a second row of the list, or the
Original row) and the picture compares the two results, the first one clicked on the left. The
bar then reads the first box's name, the second's, Difference, Split image, Split FFT and Divider,
and the picture opens on Split image. The two can be on one line or on different branches,
and the file's channel (or Original) can be either. Ctrl+click a third and a fourth to see up to
four side by side, each named; the bar then reads Split image and Split FFT.
A fifth replaces the fourth, and Ctrl+click one already picked takes it out. Two of different sizes are shown side
by side with the same place under the pointer, and have no Difference. To see what a run of
filters did together, select the top one and Ctrl+click the row under the run (or Original). With
two compared there is no settings bar. Right-click a box and choose **Add Compare** to make a
Compare box from the two (see The graph). File › Save with two compared offers each of the two and their Difference.

The original never stands in for a result that hasn't arrived. The label on each picture says when
it is still working, is a quick preview, is still the previous result, or when a slow filter hasn't
run on this frame.

**On a video**, every part of the picture shows the same frame. Stepping through the frames or
playing moves the picture to a frame only once all its parts for that frame are ready, Before as
well as After; until then the previous frame's stay on screen, and the label at the top right says
which frame is coming. When the video is processed in the background (see Videos with filters),
the versions compared are processed with it, so a comparison keeps going while the video plays,
and the FFT panes follow as fast as they are worked out. A filter's own views, and a video
processed as it is shown (with a crop, bin or rotate, or Patch-PCA not run on the whole video),
show the final image while it plays. Set aside: no comparison at all while a video plays, as each
frame's comparison was worked out only once it was on screen.

### Files it reads

- **Velox EMD**: every image in the file is a channel; series as frames.
- **DM3 and DM4**: images, stacks and spectrum images (below). Some DM stacks say "scale 1, no unit" in the usual place and
  keep the real calibration in `ImageTags.plane info`; the viewer then uses that one, so it gives
  these files a pixel size where HyperSpy gives 1 and no unit.
- **HyperSpy (`.hspy`)**, including the viewer's own saved files. Each image in the file is a
  channel, named by its title. A series with one navigation axis is shown as frames. The pixel
  size, unit, date, magnification and beam energy come from HyperSpy's metadata, and Info's full
  view lists the metadata and original metadata. Spectra aren't shown ("spectrum only"); 4D-STEM
  data opens as below. Compressed data, which is what HyperSpy writes by
  default, is decompressed whole when the image opens, so a large compressed series is slower to
  open than the same series in an EMD.
- **TIFF (`.tif`, `.tiff`)**, including Velox's TIFF export and the viewer's own. Pages of the
  same size are frames; preview pages are left out. A colour image opens as three channels: red,
  green and blue. An ImageJ hyperstack's channels are channels (Channel 1, 2, ...), its slices
  and frames frames; it is decoded into memory. The pixel size comes from the Velox metadata in the file, else Thermo Fisher's
  `[Scan] PixelWidth` text block (SEM and FIB images too), else ImageJ's unit and resolution.
  Other TIFFs open uncalibrated. A Velox TIFF also gives the detector, beam energy,
  magnification, date and time, dwell and line times (for the mains correction), and Info's full
  view lists everything Velox wrote, laid out as for an EMD, with the TIFF tags under `TIFF.`.
  ImageJ's value calibration is applied, so a 16-bit export from the viewer reads back as the
  original values (32-bit floats). Uncompressed little-endian files are read straight from
  disk; compressed, big-endian or colour ones, and stacks whose pages aren't stored one after
  another, are decoded into memory when opened. Pixels of 1 to 15 bits (12-bit camera images,
  for example) open as 8 or 16 bits, uncompressed or with LZW, Deflate or PackBits; with a
  predictor, in tiles, or with reversed bit order they aren't read yet. Not read: 16-bit floats,
  64-bit integers, CMYK and YCbCr colour.
- **NumPy (`.npy`)**: one array, of any integer type (8 to 64 bits, signed or not), 32- or
  64-bit floats or booleans, in either byte order, in C or Fortran order. There is no pixel size
  unless you set one.
  - Two dimensions: an image. Four: a 4D-STEM scan (scan rows, scan columns, pattern rows,
    pattern columns), opened as below.
  - Three dimensions are read from their sizes. Two of about the same size (within 4 times) and
    the frames along the other, first or last: a video. Two scan axes of about the same size and
    a long last one (100 channels or more, longer than both): a spectrum image, shown for now as
    a series of energy slices. A square number of patterns first (16 × 16 positions or more): a
    4D-STEM scan listed position by position, taken as square.
  - When more than one reading is likely, each is a channel of the file, the likeliest first:
    the channel list on the tools bar switches between Video, Spectrum image and 4D-STEM.
  - Python objects, complex numbers, 16-bit floats, text and records are refused with a message.
  - Little-endian arrays in C order are read straight from the file. Big-endian ones, Fortran
    order and 64-bit integers are put in order in memory when the file opens.
- **4D-STEM**: Merlin `.mib` files (frames already assembled: `U08`, `U16`, `U32`; the scan's
  rows are found from the frames' times, each row ending where the beam flies back, and the
  flyback frames and those before the first row are left out), and
  HyperSpy or pyxem files (`.hspy`, `.hdf5`, `.h5`) with two scan and two pattern axes, and
  NumPy files (above). See 4D-STEM below.
- Not read: `.zspy`, HyperSpy's Zarr format.

### Channels and spectrum images

- **Several channels in one file** (Velox detectors, EDS element maps, DM files with several
  images): the browser marks the file "4 ch", the tools bar has a channel list, and Image › Next
  channel steps through them. Info's full view lists every channel and marks the one shown.
  The list also holds the file's **4D scan** and each of its spectrum images (**EELS low-loss**,
  **EELS core-loss**, **EDS**), after the images, once the file has been read. Picking one gives
  it a first box if nothing reads it yet, a virtual detector for a scan or an energy window for a
  spectrum image, and shows that box's image; the bottom row of the list is named by the scan or
  spectrum image. The picture area takes its view from what is shown: the 4D view for the picture
  of a scan, the spectrum view for the picture of a spectrum image, and none for an image made of
  other images. Whatever the file is working on (reading patterns, a run) is listed over the
  picture in every view. Patch-PCA can denoise all channels together (Channels: All together), and Channel mix makes one
  image from weighted channels. Filters belong to one file and channel; saving with filters saves
  one channel.
- **Spectrum images** (Velox EELS and EDS, DM EELS): the browser marks a file holding them "EELS"
  or "EDS" after its channel count; picking one of them in the channel list shows the spectrum view (below). Info's full view
  lists each one in plain words, for example "EELS core-loss: 100 × 100 px, 900 to 2149 eV, 2048
  channels of 0.61 eV", and says when a file is incomplete.

### Spectrum images

Pick a spectrum image (**EELS low-loss**, **EELS core-loss**, **EDS**) in the channel list and the main area takes the spectrum view: the spectrum on the left, the image on the right. A file with spectrum images opens on the output you were on; the file's own images are the first in the list. Drag the line between the panes to share the width differently. The image is the picture of an **Energy window** box, which picking a spectrum image gives it if nothing reads it yet. Each spectrum image of a file has its own, so both halves of a dual EELS file are in use at once: each keeps its window while you look at the other, and Ctrl+clicking the two Energy windows compares them.

- **What it reads.** Velox EMD: each EELS energy range (dual EELS gives low-loss and core-loss),
  and EDS. DM3 and DM4: a spectrum image (Gatan writes dual EELS as two files, low-loss and
  high-loss; each opens on its own).
  - EELS values are the file's own: Velox's raw detector values (zero counts read about 100), DM's
    as stored. The energy axis is in eV, as in HyperSpy.
  - EDS: Velox stores each detector's X-rays as a stream. Every frame of every detector is added
    together, as HyperSpy does by default, and the energy axis is in keV. A 771 × 732 scan of
    4096 channels with 27 million X-rays takes about 60 MB and under a second to read.
  - DM spectrum images are read into memory (the file's size); one that needs more than half the
    free memory is refused with the sizes.
- **The image** is each spectrum's total (**Sum**) until an energy window is set, then that
  window's. It is an image like any other as far as the rest of the program goes: Save, Copy,
  measuring, the FFT and the filters work on it, and filters added go on top of the Energy window.
  Its label at the top left says which (Sum, an energy range).
- **Element map** (EDS) has **Element**, **Line** (Auto is the strongest line in the energy range) and **Width** in keV (Auto is twice the peak's width at half height); its image is the counts in that window, named by the line (**Fe Ka**).
- **Energy window** has **From** and **To**, in the energy axis' unit; both on Auto is every
  energy. **Edit energy window** on the box brings its spectrum beside the picture of another box
  selected.
- **Background** (Add › Spectrum) takes a power-law background off every spectrum: it is fitted to the window **From** to **To** (in eV) and extended to higher energies, and the channels below the window are zero. Pick an **Element** and an **Edge** and an Auto window ends 5 eV before the edge's onset (a tenth of the onset long, 20 to 60 eV); with the box selected the spectrum marks the window and the edge.
- **The spectrum** is the whole image's sum until something is picked on the image.
  - **Point at the image** to see that position's spectrum; **click** to keep it; **drag** a
    rectangle to see its summed spectrum. What is picked is how you look: it is not a step of
    Undo. **Sum**, at the spectrum's top right, goes back to the whole image's.
  - **Drag on the spectrum** to make an energy window; drag its inside to move it or an edge to
    resize it. The drag sets From and To, so it is one step of Undo, and the image follows as you
    drag. On a large EELS file the window's edges may snap to every few channels while you drag
    (the label starts with ≈); the exact image follows when you let go. **Sum**, at the image's
    top right, sets From and To back to Auto.
  - **Wheel** on the spectrum zooms the energy axis about the pointer; **Fit** or a double-click
    shows all of it. **Log** shows counts on a log scale (on at first for EDS, whose noise peak
    near 0 keV dwarfs the X-ray lines).
- **PCA and NMF** are boxes (Add › Spectrum). **PCA** is HyperSpy's
  `decomposition(normalize_poissonian_noise=True)` (without the weighting, and saying so, when the
  data has negative values). **NMF** finds **Components** parts that are never negative, which
  often look like real spectra. The settings are under the picture with **Run** and **Stop**; the
  box says **Not run** until it has run. **In the rectangle** runs on the rectangle only (ticking
  it takes the rectangle dragged on the image); **In the energy window** on the window's energies
  only (ticking it takes the Energy window's **From** and **To**). Many channels (EDS's 4096) are added in
  pairs first, and NMF adds more together when the spectra don't fit in memory. **Rebuild from n**
  gives the data rebuilt from that many components on the **Rebuilt** output (not for a rectangle).
  The components appear in a strip under the panes that scrolls left and right: each one's map,
  number and share (of the variance for PCA, of the counts for NMF), and the scree plot at its
  left. Click one to show its map as the image and its spectrum on the spectrum pane. As a guide on this PC: PCA 0.8 s and NMF of 4
  components 0.9 s for 78 × 81 × 2048; for a 771 × 732 EDS scan, PCA 12 s and NMF 3 s. EDS
  spectra of single positions hold only a few dozen X-rays, so NMF of a whole EDS scan fits
  poorly: use a smaller energy window around the lines of interest.
- **Work in the background** (opening, decoding EDS, the energy table, PCA) shows at the bottom
  left of the panes with its progress and **Stop**. Sums and windows are made in the background
  too: the image on screen stays until the new one is ready.
- Not yet: other blind source separation (ICA), background subtraction, peak finding and X-ray
  line labels.

### 4D-STEM

A 4D-STEM file is listed with the other files. Opening one shows two panes side by side: the
diffraction pattern on the left and, on the right, the scan image of a **virtual detector** on
**Sum** (each pattern's total counts), which the file's graph reads from its **4D scan**. The
right column stays open, and under the panes are the detector's settings. Drag the line between
the panes to share the width differently. The channel list names the file's outputs: its summed
image, then **4D scan**; picking the summed image shows it as any image.

- **Both panes show the sum until you pick something on the scan image.** The pattern is the
  mean of all the patterns.
  - **Click the scan image** to see the pattern at that scan position; **drag** a rectangle to
    see the sum of its patterns. It follows the rectangle as you drag. While the patterns are
    still being read, a click shows that one pattern straight from the file. What is picked is
    outlined in white and is how you look: it is not a step of Undo and is let go when you leave
    the file. **Sum**, at the pattern's top right, goes back to the sum of all of them.
    Drag inside the rectangle to move it; drag outside it to draw a new one.
  - **Arrow keys** move what is in hand one step at a time: after a click on the scan image, the
    rectangle picked there (one scan position a step); after a click on the pattern, the detector
    (one pattern pixel a step).
  - **Click the pattern** to make that pixel the detector, **drag** a rectangle of pattern pixels
    to make their sum the detector: a rectangle detector, shown on the scan image as you drag.
    This works while the detector is **Sum** or a rectangle; with a ring placed, a press away from
    it does nothing. On binned patterns a pixel is a binned one.
- **The scan image** is the picture of the box you are looking at: the virtual detector's, or
  what a filter above it makes of it (a Gaussian blur above it blurs the image, and the ring on
  the pattern can still be dragged). Its label at the top left names the detector (Sum, BF, Ring
  1.2–3 α and so on) and, while the image is made from binned patterns, ends "binned 4 × 4"; the
  finished one replaces it a moment after you stop. While the patterns are read, it is the sum of
  those read so far, and "Reading patterns" shows at the bottom left.
- **The pattern** is the mean pattern, a scan position's, or a rectangle's sum, with the detector
  drawn on it. Its label says which (Sum, a scan position, or the rectangle summed).
- **Moving about:** wheel or pinch to zoom, two fingers on a trackpad or a right-drag or
  middle-drag to pan (a left drag picks),
  double-click to fit. **Each pane has its own Fit and 1:1** at its top right; the pattern's also
  has **Log**. The tools bar's Fit and 1:1 are hidden for a 4D file.
- **The pattern's look**, as for the FFT: right-click the pattern (away from a detector) for
  Normal or Log, the histogram with its black and white handles (double-click it to reset),
  gamma, the colour map and Reset view. With the right column open, its Display section shows
  the same for the pattern while the pattern pane was the last pressed, with the full colour-map
  list. Black and white are fractions of each pattern's own range (0 to its 99.9th percentile),
  so the look carries over as the pointer moves. The pattern's right-click menu also has the
  **Convergence** angle, in mrad: from the microscope's file when it gives one, else typed in. It
  makes everything made from the scan afresh (a PCA has to be run again); the file is not read
  again.
- **Profiles**, at the pattern's top right, shows the pattern's radial and angle profiles in a
  strip under it, about the bright disc's centre. The radial one is against mrad once the
  convergence angle is known (pixels before), on the pattern's Log or Normal scale; the angle one
  goes round the whole turn, 0 to 360°, anticlockwise from the right. As under the FFT, drag on
  one to choose the band the other averages over, double-click it to go back to all of it, and
  right-click either for **Save CSV…** (both profiles as a table). They follow the pattern shown:
  the sum, a scan position or a rectangle's sum. Pixels left out of the detectors
  (the file's mask, the cross, hot pixels) are left out of the profiles too.
- **Measuring** works on both panes, as it does on the FFT: the pane last pressed is the one
  measured. On the pattern, Distance and Angle read in mrad once the bright disc and the
  convergence angle are known (in pixels before), and a measuring tool out takes presses before
  the detectors do. The convergence angle is known when the microscope's file beside the data
  gives it, or once it is typed in the pattern's right-click menu.
- **Reading:** the summed image opens at once, made from about 4000 patterns spread over the
  scan (also the browser's thumbnail). Every pattern is then read into memory in the
  background, and the summed image sharpens to the exact one as they arrive. If they don't fit
  in half the free memory, together with the full-size copy below, they are binned 2 x 2, 4 x 4
  and so on until they do. A 17 GB file takes a few seconds once it is in the computer's file
  cache.
  - On a network share or a removable drive (and on Mac and Linux), the file is read piece by
    piece, so a share that drops or a drive pulled out gives a message instead of ending the
    program.
  - A frame that can't be read (cut short, or badly compressed) is left at 0, and a note at the
    bottom left says how many. More than one in a hundred stops the reading with the reason.
  - A file whose scan has no frames yet (an acquisition stopped early, or still being written)
    is refused with a message.
- **Full size, when the patterns had to be binned:** the same read also keeps every pattern at
  full size, packed in memory. A counting detector's patterns pack to about an eighth: a
  17 GB scan takes about 2.3 GB. The binned patterns are for following a detector while you
  drag it; a moment after you stop, the image is made again from the full-size patterns and
  replaces it. Until then its label ends "binned 4 × 4" (or whatever the binning is).
  - The same goes for the centre of mass and DPC, and for a rectangle's sum of patterns. A single
    pattern and the mean pattern show at full size at once.
  - PCA, NMF and SSB run on the binned patterns first, then again at full size with a progress
    bar of their own ("PCA, full size"); the full-size result replaces the binned one.
  - Centring and binning show the binned patterns first; the full-size copy follows ("Making the
    full-size copy after the 4D filters").
  - PCA and NMF at full size keep their working sums within a quarter of the free memory,
    binning further if a very large detector needs it.
  - Patterns that don't pack small enough (a detector that gives decimals or high counts) are
    read from the file again for each full-size result: the same, but slower.
  - **Stop** on a full-size bar keeps the binned result until something changes.
- **Work in the background** (reading, PCA, NMF, SSB, the 4D filters) shows at the bottom left
  of the panes, each with a progress bar and **Stop**. The window carries on meanwhile.
  Detector images and the centre of mass are made in the background too: the image on screen
  stays until the new one is ready.

The virtual detector's settings are under the picture while its box is selected: a ring of
buttons for the ready-made detectors (**Sum**, **BF**, **ABF**, **ADF**, **HAADF**) and a second
row for the shapes to draw (**Disc**, **Ring**, **Rectangle**, **Polygon**). The other 4D
boxes (4D filters, Centre of mass, DPC, iDPC, Mean pattern, Pattern profile, PCA, NMF, SSB) are in the **4D** menu at the
right of the tools bar, which takes the place of the filter menus while nothing or the Original row
is selected. Select a box that makes an image (the virtual detector, SSB, a filter) and the filter
menus come back. A box that
reads the scan the picture's line reads is a second branch: the Filters show the graph and the
new box is selected. Centre of mass, DPC, PCA, NMF and SSB show their settings under the picture
while their box is selected, side by side, with their units (kV, mrad, pm, nm, µm, °). A box that
runs on **Run** (PCA, NMF) has **Run** and **Stop** there and says **Not run** on its box until
it has been run.
**Pattern profile** takes a pattern (the output of Mean pattern, or any image of a pattern) and has
two outputs, **Radial** and **Angular**: the mean of the pattern in each ring about the bright disc,
and in each degree round it. Radial is against mrad when the pattern's pixel size is in mrad, else
against pixels. A pattern with no bright disc says **No bright disc** on the box.
A box that reads the same scan as another is a second detector: the pattern draws it thinly, and
a click on its rim selects its box. **Edit detector**, on the box or row of a detector that is
not the picture's, brings its pattern and detector beside the picture of the box selected.

- **Detectors:** one detector to a box; a second is a second box.
  - **Sum** is each pattern's total. **BF**, **ABF**, **ADF** and **HAADF** place a ready-made
    ring on the bright disc when the file has been read (ADF if HAADF would reach past the
    pattern). **Disc**, **Ring** and **Rectangle** arm a tool: drag on the pattern to draw one;
    **Polygon** by clicking its corners, closed by clicking the first corner again or
    double-clicking. A ready-made detector placed on a different scan sits on that scan's disc.
  - **BF**, **ABF**, **ADF** and **HAADF** are rings whose edge is the probe's convergence
    semi-angle (α) whatever the camera length: BF 0 to α (the whole disc), ABF α/2 to α, ADF 1.2 α
    to 3 α (just clear of the disc's soft edge) and HAADF 3 α to 6 α. A ring reaching past the
    pattern's farthest corner is cut there; past its nearest edge, the camera's edges cut it. The
    detector's label gives its range, in mrad once the convergence angle is known, else in
    pattern pixels.
  - Drag a detector's outer or inner rim to resize it, a rectangle's or polygon's corner to
    reshape it, and its inside to move it. Dragging a ready-made detector makes it a Disc (BF) or
    a Ring with the shape it had. Each move is a change of the box's settings: the image follows
    while you drag, even on a large scan, and the whole drag is one step of Undo.
  - **Centre of mass:** **x**, **y**, **Size** or **Integrated** show the centre of mass of each
    pattern over the chosen detector's area (the whole pattern while the sum is shown), in
    pattern pixels from its mean. The turn between the pattern's axes and the scan's (and
    whether they are mirrored) is found as the one that leaves the field with the least curl;
    it can be set by hand, and **Auto** finds it again. A turn and the same turn plus 180° look
    alike but make an integrated image of opposite sign. **Integrated** (iCoM) is the phase whose
    gradient the field is, from the field in Fourier space.
  - **DPC, four quadrants:** the same four choices from a segmented detector made from the
    patterns: the chosen detector's area split into four quadrants about the bright disc's centre
    (a ring detector's own centre if it is a ring), right less left and bottom less top over
    the total, so the patterns needn't be centred. It shares the centre of mass's turn.
    **Integrated** is iDPC.
- **PCA** and **NMF** boxes, with **Components**, **Region** (**Whole pattern**, **Inside disc**,
  **Outside disc**; the disc and, for Outside disc, where the outside starts are outlined on the
  pattern) and **Run**, on the patterns as they are after the 4D filters (bin them with the Bin
  filter for speed): on the held patterns, then at full size when those are binned (above). Their
  outputs are **Maps**, **Patterns** and **Rebuilt**. After a run the
  components appear in a strip under the panes that scrolls left and right: each one's map,
  number and share (of the variance for PCA, of the counts for NMF), and the scree plot at its
  left. Click one to show its map as the scan image and its pattern on the pattern pane. PCA's
  patterns are grey at zero, lighter where positive and darker where negative; NMF's go from
  black at their lowest to white.
  - The large sums run on the graphics card when there is one (its name is shown with the
    result), else on the processor. The data is put on the card in the background as soon as
    it has been read ("Putting the data on the graphics card", with its progress), so PCA and
    NMF start at once. The binned result comes first, then the full-size one. The first
    full-size PCA or NMF puts the full-size patterns on the card too ("Putting the full-size
    data on the graphics card") and keeps them there for later runs on the same file. A card
    without room for everything holds what it can and the processor does the rest.
  - As a guide, a 17 GB scan with 8 components at full size: on a PC with an RTX 5090, PCA about
    3.5 s the first time (including putting the data on the card) and NMF about 2.6 s; on the
    processor alone about 11 s and 14 s.
  - On a Mac the graphics share the computer's memory. They are used for the binned patterns only
    when their copy fits in what is free; otherwise the result says "processor", which is as fast
    there. Full-size results on a Mac run on the processor.
  - **Rebuild from** with **First components** puts the data rebuilt from that many components
    (PCA: the mean pattern plus them; NMF: their sum) on the **Rebuilt** output: a detector, centre
    of mass or SSB box after it works on that. Changing either shows the new result at once, without Run.
- **SSB** (single side-band ptychography) makes the **Phase** image (about half a second
  for a 17 GB scan), in the background while its box is shown. **Guess** works out the
  probe's defocus, two-fold and three-fold astigmatism and spherical aberration from the data
  (about 5 s for a 17 GB scan), writes them into the settings as one step of Undo and makes the
  phase with them. Three-fold
  astigmatism and Cs are only changed if the guessed ones make a sharper phase than those
  already set. Its settings are below:
  **Beam energy** (kV), **Convergence** (mrad) and **Scan step** (pm), filled in from the microscope's file
  beside the data when there is one (Diamond's `name.hdf` beside `name_data.mib` or
  `name_data.hdf5`, which also gives the scan image its scale in nm), and the aberrations
  corrected: **Defocus** (nm), two-fold astigmatism (**A1**, nm, and **A1 angle**), three-fold
  astigmatism (**A2**, nm, and **A2 angle**) and spherical aberration (**Cs**, µm); angles are
  in degrees on the pattern's axes.
  Signs depend on the microscope's conventions, so try them both ways. Changing any setting, or
  the centre of mass's turn, redraws the phase almost at once. The bright disc
  is found in the mean pattern.
- **4D filters** change the patterns before everything else:
  - **Hot pixels:** pixels of the mean pattern over five times brighter than their neighbours
    are left out, like the file's mask; how many is shown.
  - **Centre patterns:** the bright disc's drift across the scan (descan) is fitted with a plane
    and each pattern moved back by it, in whole pixels.
  - **Bin:** off, 2 × 2 or 4 × 4.
  - **Cross:** leaves out the rows and columns through the middle of the pattern, where a
    Merlin Quad's chips meet and the pixels are wider; its width is how many pixels either side
    of the middle (1: the two middle rows and columns). On by itself for a Merlin Quad's MIB
    file, which has no mask.
  Centring and binning make a new copy of the held patterns in the background (a second or two
  for a 17 GB scan), so the file takes about twice the memory while they are on; Stop puts the
  setting back. Changing any 4D filter stops a PCA, NMF, SSB or Guess that is running, as it
  was working on the patterns before the change. Pixels the file
  marks as bad (pyxem's mask: the Merlin's cross and hot pixels) are always left out of every
  detector and of PCA, NMF and SSB.

### Opening and moving between folders

- **Open:** the Open folder button at the top left, File > Open folder (Ctrl+O), File > Open file,
  or drop a file or folder on the window. With nothing open, the image area shows the logo, the name and
  Open folder in its middle, and the folders opened lately below them. The window's title is the selected file's name.
- **Back, Forward, Up:** the buttons at the top of the left panel, Alt+Left, Alt+Right, Alt+Up,
  Backspace (except while typing) and the mouse's back and forward buttons. Back and Forward
  return to the file you had selected and the same scroll position. Up can go all the way to the
  top of the drive.
- **Path:** click part of the path to go there. Click the empty part or press Ctrl+L to type or
  paste a path, then press Enter.
- **Subfolders** come first in the grid and list. Click one and press Enter, or double-click it,
  to open it. Left and Right step through images only.
- A folder that is missing or can't be read shows a message saying so.
- **Filter by metadata:** the button beside the filter box (All when off) lists Pixel size, Size,
  Frames, Channel, Voltage (to the nearest kV) and Detector, each with the values found in the
  folder so far and how many files have each. Picking one lists only those files. Pixel sizes
  within 0.5 % of each other count as one, whatever unit the file uses. A file whose thumbnail
  hasn't been made yet stays listed until it has; Voltage and Detector come with the finished
  thumbnail. The choice lasts for the session.
- **Lengths** (pixel size, field of view, the pointer's position) are shown in pm, nm, µm or mm,
  whichever suits their size, whatever unit the file uses: 0.003 µm reads as 3.000 nm.

### Settings

**File > Settings** has the theme (Dark or Light), the two options below and the Noise2Void
add-on (see Noise2Void).

### What it saves on your computer

Nothing, unless you turn it on in **File > Settings**, except Noise2Void's step times (below).
Thumbnails are kept in memory until the viewer closes. Both options are off to start with:

- **Remember my folders and settings** keeps the last folder, view options and up to 10 recent
  folders, adds File > Open recent, and reopens the last folder at start-up if it still exists,
  with the image you had selected. The filters on the image on screen when you closed go back on
  that image, as a list or a graph with the boxes where they were, but only in the same build of
  the viewer (a rebuilt or updated program starts with none), and only if every one of them still
  fits what its filter takes; otherwise there are no filters at all. A second file in the graph
  that is no longer there keeps its box, which says "File not found". Whether the Filters are on List or Graph is kept too; the canvas in its own window is not. Slow filters such as Patch-PCA start by themselves when they come back. Each
  folder (up to the last 100) also keeps the image's look: colour map, black and white, gamma and
  log scale, which come back when you open it again; a folder opened for the first time keeps the
  look you had.
- **Save thumbnails to disk** makes folders you've seen before quicker to show. **Empty saved
  thumbnails** deletes them.

Noise2Void's **Save preset…** writes `n2v_presets.json` beside the settings file, and only then.
The one file kept without asking: after a training run of 20 steps or more, how long a step took
on this computer goes in `n2v_times.json` beside the settings file, whatever the options above,
for the estimate before Train (if that folder doesn't exist, nothing is written).
Its add-on, when you install it, is a folder of its own (see Noise2Void). If it isn't beside the
viewer, `n2v_addon.txt` beside the settings file says where it is; Remove deletes both.

Turning an option off asks first, then deletes what it saved. Where the files are is listed here,
not in the window:

| | Windows | Mac | Linux |
|---|---|---|---|
| Settings | `%LOCALAPPDATA%\Fast STEM Browser\settings.json` | `~/Library/Application Support/Fast STEM Browser/settings.json` | `~/.config/fast-stem-browser/settings.json` (or under `$XDG_CONFIG_HOME`) |
| Thumbnails | `%LOCALAPPDATA%\Fast STEM Browser\thumbs\` | `~/Library/Caches/Fast STEM Browser/thumbs/` | `~/.cache/fast-stem-browser/thumbs/` (or under `$XDG_CACHE_HOME`) |

**Folder** in Settings (with either option on) shows where they are. **Change** picks another
folder: the settings file goes in it as `settings.json` and the thumbnails in a `thumbs` folder
inside it. The files already saved are moved there and deleted from the old place.
**Default** moves them back. The chosen folder is recorded in a one-line file, `location.txt`,
in the usual settings folder (`%LOCALAPPDATA%\Fast STEM Browser\` on Windows), the only thing
left there. If the chosen folder has gone, the viewer goes back to the usual places. Turning both
options off deletes everything, wherever it is, and `location.txt` too, except Noise2Void's
files (`n2v_presets.json`, `n2v_times.json`, `n2v_addon.txt`), which stay.

`--cache <folder>`, a test switch of the dev build, saves thumbnails in that folder. Test and
benchmark runs (`--screenshot`, `--bench` and similar) ignore saved settings.

### What tools add

There is no separate window for a tool. Its comparisons are the views in the top bar (Before,
After, Residual for what it removed, Split image, Split FFT), in the main area. What else it has
is in the settings bar under the main view, or drawn on the FFT, while the filter is selected.

- **FFT peak mask (Bragg):** while it is selected, the main area holds the FFT of its input on
  the left (always Before) and the image on the right: After, or Before or Residual from the view
  bar. Drag the line between them to give either more room (each keeps at least a fifth);
  double-click it for equal halves. With Split image, Before and After share the right side, with
  the cursor echo between them. Split FFT stays as it is. The filter starts with nothing placed and
  leaves the image unchanged.
  - **Placing**, on the FFT on the left. The settings bar chooses what a click places:
    **+ Spot** (the usual), **+ Hexagon**, **+ Rectangle**, **+ Box** or **+ Polygon**. A click snaps to the spot under
    it, to a fraction of a pixel. A hexagon is fitted to the FFT from that one spot, taking in
    the other five at 60°; a rectangle takes two clicks on any two of its spots not in one line (01 and 11 do as
    well as 01 and 10): the shortest basis they make is used, and "Second spot" shows under the
    list until the second click. If the fit
    fails, a perfect hexagon (or the two spots as they are) goes down instead and the reason is
    shown under the list. With **+ Box**, drag on the FFT to draw a box, at any place and of any
    size; its mirror image goes with it. With **+ Polygon**, click its points (up to 64); a click
    on the first point, or a double-click, closes it; a right-click gives it up. The edge of a box
    or polygon fades over Softness x Aperture. After placing, the tool goes back to + Spot.
  - **Moving**: drag an aperture to move it. Dragging any aperture of a lattice turns and
    stretches the whole lattice so that spot follows the pointer. Dragging an aperture's rim sets
    that spot's or lattice's own radius; the others keep theirs. Set aside: the rim setting the
    shared radius for everything without one of its own, as with two lattices placed it resized
    both. A box moves by the
    cross at its centre and changes size by its edges and corners; a polygon moves by the cross at
    its centre. Inside either, clicks still place spots.
  - **Right-click** an aperture of a lattice to leave that spot (and its mirror) out of the
    lattice, for example to keep the 110 spots of a hexagon but not the 200 ones; the lattice
    stays, and the spot stays out after Fit, after + and when the filter moves to the next image.
    The lattice's row then says how many of its spots are left, mirrors counted ("8 of 12
    spots"); Ctrl+Z puts a spot back. Right-click a single spot, a box or a polygon to delete it.
  - **The list** in the settings bar has a row for each spot, lattice, box and polygon: its
    switch, its colour, shape (lattices numbered: Hex 1, Rect 2, ...), spacing and direction (a
    box's are of its centre), its aperture size (○, in FFT pixels: changing it gives that row its
    own size; ↺ goes back to the shared Aperture; a box shows its width and height instead, a
    polygon its number of points), the order for a lattice (− and +; + also refits it out to the
    new order), how many of a lattice's spots are left when some are left out, **Fit** for a
    lattice (refits it to the FFT from where it is now, up to its order) and × to delete it (a
    lattice with all its spots). Under them, **The rest** with its switch: everything outside
    every aperture, the background and defects. **Save CSV…** saves the list (each spot or
    lattice: its spacings, in nm or px as the heading says, directions, order, on or off, and a
    lattice's spots left out as h k). **Duplicate** adds a second copy of the filter just above
    with every switch flipped, the rest's too, so two lattices, or the lattices and the rest, can
    be split into two images. **Clear** removes everything.
  - **The switches**: the result is what is switched on: the apertures switched on (with the
    image's mean) and, with The rest on, everything outside every aperture. Everything on gives
    the image unchanged, nothing on its mean alone. Where an aperture switched on overlaps one
    switched off, the one on wins. An aperture switched off is drawn crossed through. Mirror
    spots always go with their spot. Something new placed comes on, unless The rest is on with
    other things placed, when it comes off (to be taken out).
  - **Shortcuts** above the list set the switches, nothing more: **All**, **Apertures only**
    (the usual Bragg filter), **Rest only**, and, with more than one thing placed, **Lattice 1
    only**, **Lattice 2 only**, ... for each lattice. The one matching the switches is lit.
  - Set aside: Keep and Remove for each row and an **Output** choice in the settings bar
    (Keep/Remove, Lattice 1 to 4, The rest), as they were hard to follow and offered lattices
    not placed. In the record of filters in a file saved with them, they mean the switches that
    give the same image: what was on Keep on and The rest off, or, with everything on Remove,
    only The rest on; Output Lattice k, that lattice alone on; Output The rest, The rest alone
    on.
  - **Outputs** on the view bar shows the result, each lattice alone (whatever its switch) and
    the rest, side by side, at up to 512 px. On a large image with a fine lattice it shows the
    middle of the image at full detail ("Outputs, centre"), as shrinking the whole image would
    lose the lattice.
    Save, Export TIFF and Export PNG can write every output at once (Each output, below).
  - **Moving to the next image** with Keep filters on: the filter's lattices come along, at the
    same spacing in 1/nm and with the same aperture size when both images are calibrated in a
    unit of length (otherwise at the same cycles per pixel), the
    filter switched off, and Fit shows in the accent colour. Fit (or **Fit all**, with several
    lattices) snaps them onto the new image's spots and switches the filter on. Spots placed one
    by one stay with their image. Going back to an image finds its spots and lattices as they were,
    until the viewer closes.
  - **Aperture** (radius, in FFT pixels of the image) and **Softness** (how far past the radius
    the edge fades, as a share of the radius) are the filter's main settings, in its row. The
    outer ring of each aperture marks where it has faded to nothing.
  - **Colours**: each spot or lattice has its own colour, chosen together with the others to
    stand out from the FFT's colour map and from each other, with a thin black or white outline.
  - Set aside, as the moiré needs a rethink: the moiré of the first two lattices marked with small
    crosses in one more colour; a line under the list with the twist between the first two
    lattices, the difference in spacing, and their moiré period and direction; and **+ Moiré**,
    which added the moiré as a lattice of its own.
  - Pointing at an aperture, or at a spot a click would snap to, shows its spacing and direction.
  - **Find lattices** (an automatic search) is set aside: on real images it missed clear lattices
    whose FFTs have streaks from scan noise.
- **Strain (GPA):** while it is selected, the main area holds the FFT of its input on the left and
  the image on the right, as for the FFT peak mask; its two spots are picked on that FFT (Strain
  (GPA), below).
- **Patch-PCA:** after a run, the component bar at the top (see Choosing components below), then
  the settings, six example patches as measured and as rebuilt, and how many peaks the settings
  find. The peaks themselves are in the Peaks view.
- **Mains noise:** each harmonic with its size and whether it is corrected, and plots of the wobble
  against time and its size along the scan. A harmonic that isn't corrected says why.
- **Scan-line correction:** the largest and typical change, and plots of the shift and the
  brightness removed from each line.
- **Wiener / ABSF:** the FFT by spatial frequency, the noise level measured from its background,
  and the level the filter takes off at the current strength and method.
- **FFT filter:** on the FFT, the parts it removes are darkened and rings mark the cut-offs. They
  follow the band. **Show on FFT** in its row hides them.

### Videos with filters

When a video has filters switched on, the whole video is processed in the background (not with
a crop, bin or rotate on: then each frame is worked out as it is shown). This holds for a graph
too: the run is of the box on screen, with as many frames as that box has, so a Frames box in the
line gives a shorter run.
- **Order.** It starts at the frame on screen and works outward, favouring the frames ahead.
- **Watching.** Scrolling and playback run through finished frames. They wait at the edge of what
  is ready, so the picture never switches between processed and original frames.
- **Jumping** to an unfinished frame puts it first in the queue. Until it is ready, the last
  processed frame stays on screen and a label at the top right says which frame is coming. If
  nothing has been processed yet, the label says the original is showing.
- **Comparing.** With a comparison on screen (Before, Residual, Split image, Split FFT, or After
  on a filter below the top one), the work also keeps what it compares for each frame: the
  selected filter's input and output when they aren't the original or the final image, and with
  Residual their difference. A frame counts as finished once all of these are; scrolling and
  playback wait for them as for the final image. Changing the view or the selected filter keeps
  what is still compared and works out the rest.
- **Progress** is the thin line under the frame slider: blue frames are finished. Hover over the
  slider for the count. The Filters section also shows it.
- **Changing a filter.** While a filter's slider is dragged, the current frame stays live and the
  background work stops. It restarts from the current frame when the drag ends. Changing the
  file, the channel or the stack cancels it.
- **Keeping the window smooth.** The work runs on at most half the cores, at the lowest priority on
  Windows.
- **Memory.** Finished frames use at most 4 GB or a quarter of the RAM, whichever is smaller,
  counting the versions a comparison keeps and the frames read ahead from the file's other channels. If the whole video doesn't fit, the frames around the
  current position are kept, and the frame counter and Filters section say how many.

### Saving

**File › Save** writes a `.hspy` file, which opens with plain `hs.load`. **File › Export TIFF** and
**Export PNG** write those formats. Right-click the image or the FFT to copy the panels, or the FFT
alone, to the clipboard.

- **What is saved** is what the picture shows: the selected box's result, or with nothing selected
  the end of the line on screen. The dialog names it (for example "Gaussian blur") and offers the
  others: with one box selected, its Removed (saved when Residual is on screen); with several, the
  result of each; with two compared (Ctrl+click), each of the two and their Difference (saved when
  Difference is on screen). Copying always uses the final image.
- **From a 4D scan or a spectrum image.** A detector's image, a Centre of mass map, a PCA map or an
  energy window's image is saved as shown, at the scan's step as its pixel size. If the picture is
  still the rough one, Save waits for the finished result and then opens. A scan or a spectrum
  image itself cannot be wired into a Save box. A 4D file saves with the facts the window has and
  no metadata copied from the file.
- **Save boxes.** A Save box (Add menu, group Output) wired to any output has a Format (HyperSpy,
  TIFF, PNG) and a name ending, `_` and the name of the output by default. Open the box (the arrow
  on its title) to change both. File › Save writes each wired Save box's file beside the file chosen, as `name_ending`; a
  name taken is kept and the new file gets another.
- **With filters or Original.** With filters saves the result and stores in the file how it was
  made: the filter stack, or, when more than a line of filters is behind it (a Mix, say), the part
  of the graph behind it. Original saves the data as recorded, in its own pixel type. Original can include
  all the file's channels.
- **This output or Each output**, with filters and an FFT peak mask (Bragg) that has a lattice, or Strain:
  Each output writes one file per output, one after another: the result of the switches in the
  file chosen, then each lattice alone, `name_lattice1`, `name_lattice2`, ..., and the rest,
  `name_rest`, beside it. If several Bragg filters
  are on, it is the top one's outputs. With Strain, Each output writes its eight maps, `name_spot1`,
  `name_spot2`, `name_exx`, `name_eyy`, `name_exy`, `name_rotation`, `name_hydrostatic` and
  `name_max_shear`.
- **Kept in the file:** calibration, the source file's metadata and, for videos, all frames.
  Voltage, dwell time, magnification and the date and time acquired also go where HyperSpy
  keeps them (`Acquisition_instrument.TEM`, `General.date` and `General.time`), and the detector
  beside them (`Acquisition_instrument.TEM.detector`), so Info shows them for the saved file.
- **Which program made it:** every saved file records the program's name, version and build
  (a TIFF's and a PNG's Software field, an `.hspy` file's `software` attribute).
- **Batch** (File › Batch…, with files ticked in the browser; to batch every file of one pixel
  size, pick it in the browser's metadata filter, then Image › Tick all shown or Ctrl+A): the filters on the image on
  screen run on every ticked file, carried as Keep filters carries them (lengths in nm, Auto
  settings worked out again), on each file's image of the same name as the one on screen (HAADF,
  say; a file without one uses its first). A graph runs the same way: a second file box stays on
  its own file. Each Save box in the graph writes its file in the folder chosen, named after the
  ticked file with the box's ending; with no Save box, what the picture shows is saved as
  `name_filtered.hspy` (or `.tif`, `.png`; the ending can be changed). Original saves the files as
  they are. An existing file is never replaced: a new one is saved beside it. A file the graph
  can't run on, or can't be read, is passed over and listed at the end with the reason (a file
  whose picture is its 4D scan is listed as "4D file"). A graph that starts from a scan or a
  spectrum image, a detector or an energy window and a Save box, writes each file's image the same way. Cancel stops after the
  file being saved.
- **4D-STEM images** (a detector image, CoM, DPC, iDPC, SSB, a component) are saved as they are on
  screen, under their name (for example `iDPC`), with the scan's pixel size. The 4D file isn't
  read again. Original is the image before any filters.
- **What is saved is fixed when you choose Save:** the image, frame, channel, filters and options.
  Selecting something else while a dialog is open changes nothing.
- **Videos with filters.** Every frame in the file is saved, including any past the 2 GB the viewer
  holds. Frames not yet processed are processed as they are written, with progress.
- **If a filter fails** on any frame, the save stops, names the filter and frame, and writes nothing.
  A quick Patch-PCA preview is never saved: the full calculation runs instead.
- **TIFF** offers each type the image can be saved in, with what it loses and the file's size for
  the image chosen, for example `uint16 (0% information loss, 33.6 MB)`. The first is the data's
  own type (a 16-bit image stays 16-bit; a filtered image is 32-bit float; 64-bit data and 8-bit
  signed data, which ImageJ can't read as they are, are 32-bit float). 32-bit float is
  offered for any data that isn't 32-bit float already; `uint16, scaled` (the data's range spread over 0 to 65535) for data
  that isn't 8- or 16-bit already. The loss is the rounding error (root mean square) as a share of
  the image's spread of values, estimated from a sample of the frame shown (scaled to 16 bits, a
  series uses the range of every frame, so it can lose more than shown). **PNG** and the clipboard use the colour map, contrast,
  gamma and scale (linear or log) on screen and the current frame; Strain's strains and rotation
  keep their own map, centred on zero. PNG can have a scale bar, drawn as on screen (below).
- **The window keeps working.** A bar at the bottom shows progress and has Cancel. A cancelled
  save leaves nothing behind. Each output keeps the files it has already written, and says how
  many ("Cancelled (3 of 8 saved)").
- **Closing the window during a save** asks whether to keep saving or stop and close. If the
  program ends anyway, it stops the save and removes the temporary file.
- **If a save can't run,** it says why and Save stays usable. An Original too large for the
  memory stops with a message giving the size needed and the memory available.
- **Files are never replaced silently.** The system's save dialog asks first. The file only
  appears once it is complete. The file being viewed is never written over: the name offered
  for it gets "_copy", and choosing it anyway says to pick another name.

**Videos.** **File › Export video…** (for a series) saves it as it looks on screen: as a looping
**GIF**, an **MP4**, or as **PNG frames**, one file a frame.

- **Frames:** from, to, and every n-th, numbered as on screen. How many that saves is shown
  below them.
- **Speed** in frames a second, for a GIF or an MP4. A GIF times frames in hundredths of a
  second, so some speeds are rounded (30 plays at 33.3), and it says so when saved. An MP4 plays
  at the speed given. 50 is the most.
- **CRF**, for an MP4: how much detail is kept. 18, to start with, keeps noise looking like noise;
  higher numbers make smaller files that smooth fine detail and noise more (each 6 about halves
  the file).
- **With filters** saves the filtered frames; those not processed yet are processed as they are
  saved. **Original** saves the frames as recorded.
- **Colour and contrast:** the image's colour map and gamma. Black and white are the Display
  section's percentiles, worked out on the first frame saved and kept for the whole video, so
  the brightness doesn't flicker.
- **Scale bar** as on screen, when the image has a pixel size.
- **Frame time** at the top left, such as `1.2 s`, from the file's frame times. A file without
  them uses the scan's line or pixel time, which leaves out any pause between frames, and says
  so. With neither there is no label.
- **A GIF** keeps the colour map's own colours exactly, with black and white for the scale bar
  and labels. A map with more than 254 other colours merges the closest neighbours.
- **An MP4** is H.264, made with x264, in the form most players, web browsers and slide shows
  take: 4:2:0 colour, main profile, and its index at the start, so a player can start at once. Its width and height must be even: an image with an odd side gets its last row or column
  repeated, and it says so. The colours are as close as video allows, not exact: fine coloured
  detail is softened (video keeps colour at half the resolution of brightness). For exact pixels
  use PNG frames. 200 frames of 1024 × 1024 noisy data took about 9 s at CRF 18 (120 MB, half the
  GIF's size) and 7 s at CRF 28 (53 MB), with 16 threads.
- **PNG frames:** the name chosen, `name.png`, starts each file's name: `name_0001.png`,
  `name_0002.png`, ... in that folder, numbered from 1 (`name_%04d.png` to ffmpeg). Each has its
  pixel size, as an exported PNG does. If any of those files is already there, nothing is saved:
  choose another name.
- **Progress and Cancel** are in the window, which can be closed while it saves. A GIF or an MP4
  appears only once it is complete; PNG frames of a save that is cancelled or fails are removed.

**Scale bars.** On screen, in saved PNGs and in pictures of the panes, the bar is black with a white
edge, at the bottom left (bottom right on an FFT on its own). Its label sits above it, lined up with
its outer end: white with a black edge over a dark part of the picture, black with a white edge
over a light one. An image without a pixel size shows **Unknown scale** there instead, in the
same colours; clicking it opens Set scale. In saved and copied pictures the text is drawn from the
window's own font (Segoe UI on Windows, San Francisco on a Mac, Noto Sans or DejaVu Sans on Linux,
egui's Ubuntu Light if none of those is there), with smooth edges, in proportion to the picture.
Set aside: a small bitmap font scaled up in blocks, which looked blocky on a large picture.

**Pictures of the panes.** Right-click the FFT for **Copy FFT** and **Export FFT PNG…**, the image
for **Copy image**, and the image or the FFT for **Copy all panels**.

- They show what the pane shows: its view, colour map, min, max, gamma, Normal or Log, Cartesian
  or log-polar, and a residual's diverging map, with spot marks, rulers and the FFT region if on.
- What the selected filter draws is in them too: the FFT peak mask's apertures (not those
  switched off, which are crossed through on screen), the FFT filter's darkened
  parts and rings unless hidden, and Strain (GPA)'s two spots and reference area. A log-polar FFT
  has none of these, as on screen.
- **An FFT on its own** is 1400 pixels along its longer side and has a scale bar in 1/nm (1/px if
  the image is uncalibrated). Log-polar has no single scale, so it has |g| and angle axes instead.
- **Copy image** copies the image in the main area alone, as on screen, with its scale bar: for a
  slide.
- **File › Export figure…** draws the image in the main area, as on screen, for a paper or a
  talk: **Width** in pixels; **Scale bar** Auto (a round length), a **Length** you type in the
  image's unit, or None, in the bottom **Corner** left or right; **Text** larger or smaller;
  **Colour bar** at the right edge, its ends labelled with the black and white values; a
  **Letter** (a, b...) at the top left. **Save…** writes a PNG or an 8-bit RGB TIFF; **Copy**
  puts it on the clipboard.
- **Copy all panels** puts the image on the left and the FFT on the right, or the two halves of a
  split, at one height: the image pixels on show, between 1000 and 2048. Panels in a comparison
  are labelled Before, After or Residual.
- The picture is drawn in the background. An FFT PNG is written as safely as a Save, and the system's save dialog asks before replacing a file.
- While the picture is still being worked out, it says so and copies nothing.

### Measuring

**Measure** on the tools bar offers six tools and Set scale. With one chosen, dragging on the image measures
instead of panning. Esc, choosing the tool again, or a right-click away from any measurement
gives panning back. A right-click on a measurement (its line, edge or an end) picks it and offers
**Colour** and **Delete**. Measurements stay with the line they were made on and the picture's
size: a crop, bin or rotate hides them, and they come back when the picture is that size again.

**Colours.** The first measurement on an image takes the first of a set of colours that stand out
from the image's colour map and from each other, the second the second, and so on; measurements on
the FFT, spot marks and their rulers go by the FFT's colour map. Every line has a thin black or
white outline, and its label is in the same colour. **Colour** offers Auto, then eight swatches
(white and black among them); the coloured number in the measurements list opens the same
swatches. A colour you choose stays whatever the colour map does; Auto follows the map. Changing a
measurement's colour is a step of Undo. Copied and exported pictures show the colours on screen.

**Set scale** (in the Measure menu, or a click on "Unknown scale") sets the pixel size by hand, at
the top of the measurements panel, four ways:
- **Spot:** click an FFT spot, type its known spacing (Si(111) 0.3135 nm, for example).
- **Line:** draw a Distance across something of known length (the chosen one, else the newest),
  type the length.
- **Pixel size:** type it.
- **Lattice:** with a lattice fitted in the FFT peak mask, type its finest spacing; the fit uses
  many spots, so this is the most exact.

With a lattice fitted, the measurements panel also shows its two spacings and the angle between
its spots.

**Set** applies it to this image, or with **All like it in this folder** ticked, to every image
in the folder of the same size recorded with the same pixel size (within 0.5 %), or with none.
**From file** goes back. It lasts until the viewer closes. Everything uses it: filters set in
nm, the FFT, measurements, the scale bar, and saved files, which carry it.

- **Distance:** drag a line. Its length (in pm, nm or µm, or pixels without a calibration) and
  direction (0 to 180 degrees, anticlockwise from the horizontal, as the rulers) are shown on it.
- **Angle:** drag the first arm from the corner, then click where the second arm goes.
- **Line profile:** drag a line. The values along it are plotted in the measurements panel, in
  the line's own colour, with axes: distance along the line in the image's unit, and value. The
  width (lines averaged across it, one pixel apart) is set in its row. Hovering over the plot
  marks the place on the image. The plot sits to the right of the list and takes most of the
  panel's width; drag the panel's top edge for more height. With several profiles, numbered
  buttons in their colours above the plot say which is plotted and switch between them;
  choosing a profile in the list plots it too, and choosing anything else leaves the plot as
  it is.
  - **Spans:** drag across the plot to measure between two places. Each span is lettered, with
    its length and the change in value under it. Drag an end to move that end, drag inside to
    move the whole span, right-click it to delete it; **Clear spans** removes them all. A
    profile can have any number. They are drawn on the profile's line in the image too: the
    stretch wide, a tick at each end, and the letter.
  **Copy values** copies distance and value pairs as text for a
  spreadsheet; **Save CSV…** saves them as a file. Above the plot, the **strongest repeat along the line**: the period of the
  profile's strongest wave (between two repeats and one every four samples), which over several
  columns is their spacing along the line.
- **Region statistics** (Rectangle region, Circle region, Polygon region): mean, standard
  deviation, lowest and highest value and the number of pixels inside the shape (a pixel counts if
  its centre is inside). Drag a rectangle from corner to corner, or a circle from its centre out to
  its rim. Click a polygon's corners one by one and close it by clicking the first corner again or
  double-clicking; Esc drops a polygon being drawn. Drag inside any region to move it; drag a
  rectangle's corner, the circle's rim handle or a polygon's corner to reshape it. Right-click
  inside a region for Delete. All region tools, the FFT region included, are drawn the same way,
  as are the FFT peak mask's apertures, boxes and polygons and Strain (GPA)'s reference area.

The ends of any measurement can be dragged afterwards, with or without a tool. Each is numbered
and coloured; the panel under the image lists them with × to remove one (or Delete for the
chosen one), **Clear all** to remove every one on this image and **Save CSV…** to save them as a
table (one row per quantity: number, tool, quantity, value and unit, such as a line's length and
direction), and opens whenever the image
has measurements or a tool is out. The plot takes exactly the panel's height, so dragging a
profile never makes the panel taller. They are drawn into
Copy all panels and the exported pictures as on screen. They belong to one image and channel, last for the
session in memory and are never saved. Profiles and statistics read the pixels of what the main
view shows: the original, or the filters' result, or Before in a comparison. In **Split image**
both halves are measured: the chosen profile is plotted for Before (in the line's colour) and
After (in the text colour) on one plot, and each half's box gives its own statistics.

**On the FFT.** With the FFT in the main area (Swap, or Split FFT), Distance and Angle measure on
the FFT instead. A distance reads as |g| (per nm, or per pixel without a calibration), the
spacing d = 1/|g| it belongs to, and its direction; measured from the centre to a spot, d is that
spot's lattice spacing. The FFT's measurements are a list of their own, kept apart from the
image's, and the panel shows whichever is in the main area. Line profile and Region statistics
work on the image only. Measuring happens in the main area only; the small pane shows the
image's measurements without picking any out.

### Patch-PCA

**Filters › Patch-PCA**, or the Denoise menu on the tools bar, adds it as a filter and starts at once, fully automatic.

- **Every number is a value or Auto:** patch size, peak distance, peak threshold and components.
  Patch size is a length, in nm on a calibrated image (pixels without a calibration), in the bar
  under the image with the pixels it comes to under its slider. Auto is 1 nm, or 0.8 nm where 1
  nm would be over 64 px. The run uses the nearest odd number of pixels, so 1 nm at 0.01 nm per
  pixel is 101 px, and Auto there is 81 px. With an FFT peak mask (Bragg) in the stack holding a fitted
  lattice, Auto Peak distance comes from the lattice's finest spacing rather than from the
  filter's own look at the FFT. On Auto, the control shows the value chosen. Move its
  slider to set your own; click Auto to go back.
- **Peaks and patches.** It finds the atom columns on what comes into it, and cuts the patches
  from the level chosen in **Patches from**: the original image unless you pick a filter below.
  It does no smoothing of its own: put a Gaussian blur below it to smooth the peak search, and
  the patches still come from the unblurred original.
- **Seeing the peaks while tuning.** While the filter is selected the bar above the image has three
  more views. **Peaks** shows what comes into the filter with every peak ringed, in a colour
  picked to stand out against the colour map (green on torch). The rings follow Peak distance and
  Peak threshold as you drag them, without waiting for a run; the label gives the number of peaks,
  the distance, the threshold and, on Auto, the FFT spacing the distance came from. Starting to drag either of them opens Peaks, whatever view
  was on screen, and it stays open after the drag. The run then uses exactly these peaks. On Auto, the peak
  settings show the values chosen at once, without waiting for a run. Pointing at a peak
  draws the square one patch covers round it, to judge Patch size against the columns. Zoomed
  out too far for rings, every peak is a small dot.
- **How the peaks are found.** The search runs on the image with its slowly varying background
  taken off (a blur as wide as the lattice spacing, subtracted). Every point that is the brightest
  within the peak distance is a candidate. Auto distance is 0.6 of the finest strong spacing in
  the image's FFT (spots at least a fifth as strong as the strongest, between 0.15 and 0.70 nm,
  plain second orders skipped). The threshold runs from 0 (every candidate) to 1 (about the
  brightest tenth), measured from the background to the bright peaks; Auto is 0.25. On crystal it
  changes little, as every column is bright; it removes peaks in vacuum and amorphous areas.
- **Before** is the image the patches are cut from (Patches from), so Before, Residual and the
  splits compare the result with what it was made from. Peaks shows the filter's own input.
- **Components** fills the main area with the variance plot, the first 24 components and six
  example patches, large; the small pane shows the result. Before a run it shows twelve patches
  cut at the current Patch size around peaks spread through the image (from the filter's input),
  to judge the size first. Click a component or the plot to keep
  that many. **Component maps** shows the image the patches are cut from, dimmed, with a dot on
  every patch coloured by how much of one component it has (the ends of the residual colour
  map: more and less than the average patch), as in the Python app. The arrows at its top left
  step through the first 24 components. Zoomed out, each patch is a small square, so all of
  them still show.
- **Leaving components out.** Right-click a component (in the Components view or the settings
  bar) to leave it out of the result; right-click again to put it back. It is crossed out, and
  the filter's row says how many are left out. **Centre spike fix** flattens the bright spot the
  peak search leaves at the centre of the mean patch and the first component, over the radius
  set (0 is off), as the Python app's "fix centre c1". Both rebuild from the same fit, without
  running it again. Components left out stay with their own image when the filters follow you to
  the next. When the filter fits again (other peak or patch settings), its components are
  numbered afresh: one left out stays out under its new number if a new component has the same
  pattern (cosine 0.9 or more), and is dropped from the list otherwise. Another patch size drops
  them all.
- **Noise scaling** (Auto, Poisson, None) and **Sub-pixel alignment** (Off, On), from the Python
  app's decompose step. Poisson suits counted electrons, None signed images such as iDPC; Auto is
  Poisson for one channel with no negative values. Sub-pixel alignment centres each patch on its
  column's intensity centroid (on the filter's input, over a third of the peak distance) before
  the decomposition. Both need a new run.
- **Patch shape** (Square, Round). Square is the Python app's. Round uses only the disc inside
  each square: the corners, which hold parts of the next columns, are left out of the fit, and
  each patch is pasted back through a round window that fades to nothing at the disc's edge.
  The sample patches show the disc, and pointing at a peak in Peaks draws a circle instead of
  the square. Needs a new run.
- **A second pass** is a second Patch-PCA on top, with its own settings. It finds its peaks on the
  first one's result and cuts its patches from the original, like the Python app's Refine step.
  **Add a second pass** in the settings bar puts one just above and opens its Peaks view.
- **Channels.** A file with several channels also offers All together, which denoises them with
  shared patch positions.
- **Running.** It works in the background with a progress bar and Stop, which keeps the latest
  result. On large images a quick result appears first. Only one heavy job works at a time: a
  Run pressed while another is working says **Waiting** where the progress would show, with
  **Stop** to take it out, and starts when the other ends. The file on screen goes first; a
  Batch, an export or Noise2Void's Each on its own gives way between two files. When the job
  working is on another file, the status line at the bottom says `Running: Patch-PCA, a.emd`
  with a small **Stop**. A video's frames are not filtered ahead while a heavy job works or
  waits.
- **Choosing components.** After a run, the top of the settings bar holds the component bar:
  - **The plot** shows each component's share of the variance as a bar on a log scale. A thin line marks the automatic choice, and a white handle with the
    count at the top right marks the number kept.
  - **Drag on the plot** to move the handle. The image is rebuilt as it moves, from the same fit.
  - **Click a bar** to open Component maps on that component, with its picture.
  - **The components** sit beside the plot in one row, each with its share. The row scrolls with
    the handle, so the line between the kept components (bright, outlined) and the rest (dimmed)
    stays in the middle as you drag. Click a component to keep up to it; right-click it to leave
    it out.

  The Components view has a larger plot.
- **Videos.** It runs on the current frame only. Moving to another frame shows a label saying it
  has not run there. **Run**, in its row, does the frame on screen, and **All N** beside it does
  the whole video in the background, with Pause and Resume in its place. Finished frames are
  kept when paused.

### Noise2Void

Trains a denoising network on the image itself: no clean images needed.

**The add-on.** Training needs PyTorch's libraries, which are too big to come with the viewer.
The first time the view opens it offers them, as an add-on downloaded once from pytorch.org:

| | Download | On disk |
|---|---|---|
| Windows, NVIDIA graphics card | 2.9 GB | 4.4 GB |
| Windows, processor only | 196 MB | 261 MB |
| Mac with Apple silicon (uses its graphics) | 72 MB | about 0.2 GB |
| Linux, NVIDIA graphics card | 3.9 GB | about 5.5 GB |
| Linux, processor only | 181 MB | about 0.3 GB |

- It says which graphics card it found and suggests the matching add-on. An NVIDIA card needs
  only its usual driver. Without one, training runs on the processor, much more slowly.
- It goes into a `Noise2Void add-on` folder beside the viewer, or one you choose when the
  viewer's folder can't be written to. Installing needs the download's size free as well, for
  a while. Only the libraries are kept; each is checked against the package's own checksums.
- **Settings › Noise2Void add-on** shows what is installed, its size and folder, and Remove.
- **A computer without internet:**
  1. On another computer, download libtorch 2.9.0 for the system from
     `https://download-r2.pytorch.org/libtorch/`: in `cu128/` the NVIDIA ones,
     `libtorch-win-shared-with-deps-2.9.0+cu128.zip` (Windows) and
     `libtorch-shared-with-deps-2.9.0+cu128.zip` (Linux); in `cpu/` the processor-only ones,
     `libtorch-win-shared-with-deps-2.9.0+cpu.zip` (Windows) and
     `libtorch-shared-with-deps-2.9.0+cpu.zip` (Linux), and the Mac's,
     `libtorch-macos-arm64-2.9.0.zip`.
  2. Copy the zip across, and click **Install from a file…**.

  Or copy a `Noise2Void add-on` folder from a computer with the same system beside the viewer.
- The trainer program, `n2v_train` (`n2v_train.exe` on Windows), comes with the viewer.

**Denoise › Noise2Void…** opens its view in the image area:

- The image is split down the middle: the original on the left and the network's result on the
  right, which updates about once a second while it trains. Drag the line to move the split.
  Drag elsewhere to pan (or two fingers on a trackpad), the wheel or a pinch to zoom, and
  double-click to fit. On images larger
  than 2048 × 2048 only the part on screen updates during training; the whole image follows at
  the end. An image wider or taller than the graphics card's largest picture (usually 8192 or
  16384 px) is shown at half size, or less, in this view; training uses every pixel. A part the result hasn't reached yet shows the original, dimmed. The settings bar and
  measurements under the image are hidden while the view is open.
- **Preset:** Quick (500 steps at a learning rate of 1e-3), Noise2Void (n2v_stem's: 1000 steps
  at 1e-4), structN2V 5, DecoNoising, and structN2V 5 + DecoNoising. Every setting can be
  changed; the preset then reads Custom. **Save preset…** keeps the settings under a name, in
  `n2v_presets.json` beside the viewer's settings file. **Remove preset** deletes one of yours.
- **Steps** is the most a run takes: Stop ends it sooner, keeping what it has learnt. Under Train,
  **About …** says how long it should take on this computer, from earlier runs (the nearest
  network size and batch, scaled, if not this one); the bar says how long is left while it runs.
  **Struct length** masks that many pixels along the scan line (structN2V), for noise that runs
  along it; 1 is plain Noise2Void. **DecoNoising** needs a pixel size; **Output** then gives
  the Denoised image (blurred back) or the Deconvolved one.
- **More:** learning rate, batch, crop (from 96 px, the smallest that holds a blind pixel with its
  margin), seed, the share of rows held out for the held-out loss,
  the DecoNoising widths and whether they are learnt, Average flips (the four flips of the
  image denoised and averaged), and how often the image updates.
- **Frames**, for a series or video: this frame, all of them, or a range. The view shows the
  frame you're on; while training on several frames, the result on the right follows you to any
  of them, starting again from the original, dimmed, until the next update.
- **Train** and **Use as filter** are the two large buttons at the foot of the panel, with the
  run's progress above them; the settings scroll above those. **Train** starts from scratch, or
  **Train from model** from a loaded model, and becomes **Stop** while it trains. **Continue**,
  beside it once a run has done a step, runs a further Steps from where the last run ended, with
  the learning rate starting again and new crops. Over a greyed-out Train, the pointer says why
  it can't run (the reason is also written under it).
- The progress bar gives the steps done and the time left. If the loss stops being a number, the
  run ends and keeps the weights from the step before. A run that fails before its first step
  keeps the weights from before it. If the trainer stops unexpectedly, the message gives the
  last thing it wrote. The loss plot shows the training loss
  (averaged over 10 steps) and the held-out loss (every 100 steps), measured on rows the
  training never sees. With DecoNoising the learnt widths are shown under it.
- **Save model…** writes a `.safetensors` file with the settings, the losses and the pixel size
  in its header. **Load model…** reads one and shows what it does to the image straight away;
  it warns when the image's pixel size is more than 10 % from the model's.
- **Use as filter** puts the model in the filter stack as a Noise2Void filter, with the view's
  Average flips and Output, and closes the view. It goes at the bottom of the stack, on the
  image as the model learnt it, or in the place of a Noise2Void filter already there (two would
  denoise the image twice). It works like any other filter: it runs on the frame on screen
  straight away, always at full size, and a series' frames are all done in the background, as
  for other filters. The first use starts the trainer and loads the model, which takes a few
  seconds. Its result saves like any other. The filter keeps its model for the session; nothing
  is written unless you press **Save model…** on the filter. With Remember on, a model saved to or
  loaded from a file comes back from that file, and any other comes back as **Model not saved**.
- The trainer is a separate program, so a crash on the graphics card can't take the viewer
  down, and Stop frees the card's memory.

**Many images.** Tick files in the browser (T, or Ctrl+click) first; the view then offers three
ways of working. Without ticks the panel says so.

1. **Train on one image, apply to many.** Train on the image shown, then **Apply to ticked (N)…**:
   the model goes into the filter stack (as Use as filter does) and File › Batch opens with the
   ticked files. Start runs the filter stack, the Noise2Void model included, on every one and
   saves each result as Batch does. The model is loaded once into the trainer that applies it,
   not once a file, and each frame of a series is denoised in turn. The same works by hand: Use
   as filter, then File › Batch.
2. **Train on each image by itself.** **Each on its own…** opens a window for the ticked files,
   or, with none ticked, the frames of the series shown (all of it must be held; each frame is
   then trained on alone). It uses the view's settings. It shows `About …` first, from this
   computer's earlier runs (`n2v_times.json`), then Start trains on the first file, denoises all
   its frames, saves the result, and goes on to the next. A series file is trained on up to 16 of
   its frames, spread through it, and all its frames are denoised. The bar shows the file, the
   step and the time left; **Cancel** stops the run in progress and saves nothing more. At the
   end it says how many were saved and lists any it couldn't do, with the reason. Results are
   saved as Batch saves them: the format, the folder, and `name_n2v` (the ending can be changed).
   One trainer does the whole queue; it isn't started again for each file.
3. **Train on a set, apply to it and to others.** **Train on: Ticked (N)** trains one model on
   the ticked files together: every ticked image, and up to 4 frames of each series, spread
   through it (at most 2 GB of frames in all). Images can differ in size; one too small for the
   crop is left out, and the view says which. The live image is of the image shown when it is one
   of them. Then **Apply to ticked (N)…** as in 1: the same files, or tick others first.

### Robustness

- Compressed EMDs (written by HyperSpy, or cropped elsewhere) are decompressed into memory when
  opened.
- A file that makes its reader fail shows as an "unreadable" tile; the viewer carries on.
- If the graphics card refuses something, the viewer carries on. The status line says so, and if
  the card runs out of memory for a long series, it keeps fewer frames.
- Every size a file declares is checked before memory is asked for, so a damaged file shows as
  unreadable or truncated, including while reading ahead. Empty images and big-endian EMD files
  are refused. A tile the file never wrote reads as 0.
- Tiles say what they are when they can't be shown as an image: spectrum, complex, truncated
  or unreadable.

### When something goes wrong

- **Help › Copy diagnostics** puts the version, the build, the system, the graphics card and the
  Noise2Void add-on's state on the clipboard, to paste into an email or a bug report.
- **Help › About** shows the version and the build, and Licences lists the licences of the colour
  maps, fonts and libraries the program uses.
- If the program stops because of an error, a message says what failed and where, and the same
  details go on the clipboard. Nothing is written to disk.

## Filters

Live filters on the image, like an editable history. The original data is never
changed.

**Using it** (Filters, on the right, under the FFT):
- The **tools bar** has a menu per filter group (Denoise, FFT, Background, Contrast, Channels,
  Combine and Size), folding into one Filters menu when the bar is narrow. The **Filters** menu in the
  menu bar lists them all, with Mix and Maths. A new filter goes at the end of the selected filter's
  line, or of the list on screen, and is selected. Mix and Maths, which have no main input, are
  wired from that end by their first input, and the file's filters are then a graph.
- The list reads from the top: the top filter is applied last.
- The **arrow** beside a row's eye opens its settings in place, or closes them. Any number of rows
  can be open; an open row is its box opened out in the Graph. Changing a setting in an open row changes that filter only: what is selected, and
  what the picture compares, stay as they are, and the picture follows the change.
- Click a row to select it: the picture's views (After, Before, Residual, Split) are of the
  selected filter. Selecting a row opens it too, and leaves the other open rows open. Set aside:
  one row open at a time, the selected one, as the settings of the filter feeding the one being
  looked at couldn't be changed without losing the view of it.
- A filter's row holds all its settings, unless the filter has a plot, measurements or tools of its
  own: Patch-PCA, Wiener / ABSF, FFT peak mask (Bragg), Strain (GPA), Scan-line correction and
  Mains noise. Those have their main settings in the row and the rest in the settings bar.
- **The settings bar.** While one of those filters is selected, the rest of its settings appear in
  a bar under the main view (under the image, or the FFT when they are swapped): its plot on the
  left, the other settings side by side on the right, and for a slow filter its progress and
  plots. Drag the bar's top edge to make it taller. It isn't there when nothing is selected, or
  for any other filter. Set aside: the bar for every filter with settings beyond its main ones,
  as for Median it held one choice and took the image's space. Ctrl-click or Shift-click selects
  several, without the settings bar. Esc, or a click on empty space in the panel, deselects; open
  rows stay open.
- The list always ends with an **Original** row: the image as it is in the file, which every filter
  starts from. It can't be switched off, moved or deleted. Click it to see the original; click it
  again or press Esc to go back.
- Slow filters such as Patch-PCA have Run or Stop, and their progress, in the row; a run waiting for another to end says Waiting.
- The **eye** switches a filter off and on.
- **Drag** a filter up or down to change the order. A line shows where it will land.
- Mask's Apply to, Blend's With and Patch-PCA's Patches from name a filter below (or the
  original), and keep reading that filter when filters are moved or switched off. The row names
  it after its summary, as in "50 % mixed in · Gaussian blur". Moved below the
  filter it reads, or with that filter deleted, it reads its own input instead.
- **×** deletes a filter.
- To compare a filter's input and output, select it and use the view bar (see Comparing).
- **List or Graph**, at the top of the section (Ctrl+E switches): the file's filters as a list or as boxes joined by wires. See "The graph".
- Each file has its own filters, kept while the app is open. Save stores them in the
  `.hspy` file; with Remember my folders and settings on, the filters on the last file come back at the next start. **Filters › Save filters…** writes the file's filters to a `.json` file and **Load filters…** puts them on the file on screen in the place of what it has (one Undo brings it back); it also takes a saved `.hspy`, and **Recent filters** lists the last eight files. A second file or model a filters file uses is looked for beside the filters file, then at its full path, then by name beside the image; a model with no file is written beside the filters file on saving, and **Find file…** on a box that cannot find its file chooses another.

**Keep filters when changing image** (Filters menu) is on by default. Switching it off lasts for
the session and writes nothing to disk. With it on, each file you move to gets a copy of the filters of the file you
were using, on every channel whose name it has, with their settings and on/off state. Moving to
another channel of the same file copies that channel's filters onto the new one.

- **A file with its own filters keeps them.** A copy you haven't changed or run is brought up to
  date when you come back with different filters. Once you change it or run it, it is that file's
  own.
- **Settings stay valid on the new image.** Lengths keep their size in nm between calibrated
  images, and their pixels if either image isn't calibrated. Every value is kept within the new
  image's limits. A setting left at its automatic value is worked out again for the new image.
- **Scan timing is never taken from another file.** The Mains filter uses what the new file
  recorded. A time you typed goes on only to files that record none.
- **Channel weights** go only to a file with the same channels, otherwise they reset. A filter the
  image can't run, such as Channel mix on a single channel, arrives switched off, with "off: can't
  run here" in its row. It comes back on at the next image that can run it.
- **Hand-picked FFT spots stay with their own image.** The peak mask's lattices, and Strain
  (GPA)'s two spots, come along with the filter switched off until Fit; the peak mask's spots
  placed one by one don't. Going back to an image shows the spots and lattices picked there.
- **Slow filters start once you stay.** Patch-PCA arrives without running, and its row says
  "waiting". It starts after the image has been on screen for a second. If you
  move away before it finishes, it stops, and starts again if you come back. A slow filter you
  added yourself never starts by itself.
- **Browsing stays fast.** Filters start once an image has been on screen for 70 ms, so a held key
  starts no work, and what was running for the last image is dropped. A video's run on all its
  frames waits until you have stayed on it for half a second.
- The line under the settings shows how long the last preview and full result took. During a
  long full-resolution result it becomes a progress bar with a **Stop** button, which keeps
  the preview on screen.

**Filters:**

| Group | Filter | Settings | What it does |
|---|---|---|---|
| Denoise | Gaussian blur | Sigma | Same result as scipy's `gaussian_filter` |
| | Median | Radius; square or circular window | Same result as scipy's `median_filter` |
| | Wiener (local) | Radius; Strength | Each pixel moves towards its window's mean as far as the window's variance is noise; the noise is Strength x the mean variance of all windows. As scipy's `signal.wiener`, with mirrored edges instead of zeros. Refuses NaN or infinite pixels |
| | Non-local means | Strength, patch, search; even or Gaussian patch; square or circular search | Averages similar patches; noise level measured from the image |
| | Despike | Threshold; radius; square or circular window | The Python app's despike at its default 3 × 3. On low-count images a limit based on counting noise stops it removing real counts |
| FFT | FFT filter | Low-pass, high-pass or band-pass; the band (cut-offs in nm and 1/nm); Sharpness | See below |
| | Wiener / ABSF | Strength; Method: Power (Wiener) or Amplitude (ABSF) | Measures the noise power at each spatial frequency, leaving bright spots out. Power scales each bin by (power - strength x noise) / power; Amplitude subtracts strength x the mean noise amplitude from each amplitude, keeping its phase. The same share of the noise comes off at any image size |
| | Strain (GPA) | Output: along spot 1 or 2, εxx, εyy, εxy, rotation, hydrostatic, max shear; Mask; Axes (for εxx, εyy, εxy); two spots picked on the FFT | Geometric phase analysis of two spots picked on the FFT of its input. Strains in %, rotation in degrees, against the image's typical lattice or a reference area. Max shear is a colour picture (lightness the size, hue the direction) with its key in the corner. See below |
| | FFT peak mask (Bragg) | Aperture, Softness; spots, lattices, boxes and polygons placed on the FFT, each switched on or off, and the rest's switch | Soft-edged apertures round the spots placed and their mirror spots: the result is the apertures switched on and, with its switch on, everything outside them. Save's Each output and the Outputs view give each lattice alone and the rest too. With nothing placed the image is unchanged |
| Background and scan | Background flatten | Fitted plane (as in the Python app), polynomial (order 2–5), large Gaussian, or rolling ball (radius in calibrated units) | Subtracts the background and keeps the mean |
| | Scan-line correction | Fast-scan rows or columns; brightness on/off; shift on/off (off by default); strength; show the result or what was removed | See below |
| | Mains noise | 50 or 60 Hz; harmonics; strength; sideways or sideways + vertical; show the result or what was removed; dwell, flyback, line sync | See below |
| Contrast and edges | CLAHE (local contrast) | Tile size, clip limit | Follows scikit-image's `equalize_adapthist`; the result is put back in the image's value range |
| | Sobel edges | None | Edge strength |
| | Local entropy | Window size; square, circular or Gaussian-weighted; 32–256 grey levels | Shannon entropy in the window |
| Channels | Channel mix (set aside: Mix does this) | A weight for each channel of the file | Weighted sum of the filter below and the file's other channels. No longer in the menus; a list that holds one still opens and gives the same picture |
| Combine | Mask | Apply to (the original or a filter below: the original by default); Threshold, in % of the range, or Auto; Softness (%); Keep: Bright or Dark; Strength | Keeps the level chosen where the filter below is bright (or dark) and takes the rest away, by Strength. The filter below decides, so a blurred copy can mask the original: Gaussian, then Mask applied to the original. Auto splits the values in two (Otsu) |
| | Blend | With (the original or a filter below: the original by default); Amount | Mixes the filter below with the image chosen: Amount 0 is the filter below, 1 that image. With the original, how much of a filter to keep |
| Size | Crop | Left, Top, Width, Height (pixels) | Keeps a rectangle of the image. A new crop keeps the whole image |
| | Bin | Factor (2 to 16) | Averages blocks of factor × factor pixels: the image smaller by the factor, its pixels larger. A part block at the right or bottom edge is left out |
| | Rotate | Angle (degrees, anticlockwise) | Turns the image and keeps the largest upright rectangle inside it, so no empty corners. Quarter turns move pixels exactly; other angles are interpolated (bicubic) |

**Crop, Bin and Rotate** change the image's size or pixel size, and every filter above them
works on the new image: its settings, limits and lengths are those of the smaller or turned
image.
- **What you see.** The image, its scale bar, the status line, the FFT and measuring are all in
  the result's own pixels. While a new result is on its way, its preview or "Working…" shows,
  never an image of the old size.
- **Selected,** Crop and Rotate open on Split image (Bin on After, as other filters): its input
  on the left, with the rectangle it keeps drawn on it, and the result on the right. With Crop selected, drag on its input
  to draw the rectangle; the right or middle button still pans. The right half follows the left: the
  same place of the image, zoomed so a binned pixel is shown larger. The crosshair marks the same
  place in both. Panning is done in the left half.
- **Residual** needs Before and After of one size, so it is empty across a crop, bin or rotate.
- **Measurements** belong to the line they were made on (a channel of the file, or a Mix and the
  boxes after it) and to the picture size they were made at. They are drawn on any box of that
  line whose picture is the same size, and hidden, not deleted, on a cropped, binned or rotated
  one: switching the Crop off shows them again. Measurements made on a Mix's line are not on the
  channel's. FFT marks are removed when the result changes size or pixel size, as they would no
  longer be in the right place. Measuring and rulers show only on views of the result's size.
- **Set scale** from an FFT spot or a line on a binned result sets the file's own pixel size.
- **Saving** with filters writes the result at its size and pixel size.
- **Videos.** A series with one of them on is worked out frame by frame as it is shown, not in the
  background; saving still covers every frame.
- **Lattices** fitted in an FFT peak mask (Bragg) reach Patch-PCA scaled and turned by any bin or
  rotate between them.
- **Not yet:** Noise2Void trains on the file's own frames whatever is below it.

Window shapes are offered where they change the result in a useful way. Median and despike have
no Gaussian-weighted window, because a weighted median would be many times slower. CLAHE's tiles
stay rectangular, because it blends between neighbouring tiles on a grid.

**Strain (GPA).**
- **Its two spots** are picked on the FFT of its input, on the left of the main area while the
  filter is selected (drag the line between the FFT and the image to give either more room). The
  settings bar chooses what a click places: **+ Spots** (the usual), two clicks, spot 1 then spot
  2, not in one line through the centre; **+ Hexagon**, one click, the hexagon fitted from that
  spot as in the FFT peak mask, its first two spots used; **+ Rectangle**, two clicks on any two
  spots of the lattice, the shortest basis they make used. A click snaps to the spot under it, to
  a fraction of a pixel; "Second spot" shows under the tools until the second click. Placing
  replaces both spots, and the tool goes back to + Spots.
- On the FFT each spot has a circle the size of the mask round it, numbered 1 and 2; the settings
  bar lists each with its spacing and direction. Drag a spot to move it: let go and it snaps to
  the spot under it. Pointing at a spot, or at one a click would snap to, shows its spacing and
  direction.
- **Fit** snaps both onto the image's spots: fitted as two spots of one lattice, using many of its
  spots, or failing that each to the spot nearest it.
- **Moving to the next image** with Keep filters on: the spots come along, at the same 1/nm when
  both images are calibrated in a unit of length (otherwise at the same cycles per pixel), the filter switched
  off, and Fit shows in the accent colour; Fit snaps them onto the new image's spots and switches
  the filter on. The reference area stays with its image.
- Without spots it shows "Pick two spots on the FFT".
- Saved files' records of filters from when Strain took its spots from an FFT peak mask come back
  with that mask's first lattice's first two spots as Strain's own. Remembered filters from an
  earlier build are not read.
- Set aside: taking the two spots from the first lattice fitted in an FFT peak mask (Bragg) in
  the same stack, as it was a hidden dependency on another filter: without one, Strain did
  nothing useful.
- **Mask** is the Gaussian round each spot, as a fraction of the nearer spot's distance from the
  centre: smaller is smoother and less noisy, larger shows finer detail. 0.1 by default. On a
  twisted bilayer, 0.08 to 0.1 shows the network of domain walls; 0.2 is swamped by noise where
  the fringes fade.
- **Axes** turns x and y (degrees, towards y) for εxx, εyy and εxy; the other maps don't depend
  on it.
- **Colours:** εxx, εyy, εxy and hydrostatic show in iceburn and rotation in watermelon, centred on
  zero, with the residual's limit and gamma in the Display section. The image's own colour map is
  left as it is, and comes back when the image is shown.
- **Reference**, in the settings bar: strain is against the typical lattice of the **Whole image**,
  or of an **Area**: choose Area, then drag a rectangle on the image (the drag after that pans
  again). The area is drawn on the image, labelled Reference, while the filter is selected;
  choose Area again to draw another, Whole image to go back.
- **Maps** on the view bar shows every map at once at up to 512 px (on a large image with a fine
  lattice, the middle of the image at full detail, "Maps, centre"): the strains and rotation in a
  diverging map from minus to plus the limit in each label (the 99th percentile of its size), and
  the shear in colour, with its key: the hue is the direction of greatest shear, once round every
  90 degrees (the two directions of greatest shear are 90 degrees apart), the lightness its size;
  black is none. In the key, the direction is the angle round the centre and the size the distance
  out.

**FFT filter.**
- Set aside: a sentence above the settings saying what they keep and remove, as the window has no
  explanatory text.
- Everything is in its row in the filters list, and it has no settings bar: the plot, Keep
  (Low-pass, High-pass, Band-pass), the band, Sharpness and Show on FFT.
- The plot shows the image's radial FFT in grey and the filter's response in blue, against
  spatial frequency in 1/nm. The part being removed is darkened.
- **The band** is one slider with two handles: the smallest and the largest feature kept, shown
  above it in nm. Drag a handle, or click the track to move the nearer one; the two never cross.
  Low-pass and High-pass have one cut-off, so they show one ordinary slider. The blue lines on the
  plot can be dragged too. Hover over the plot to read a frequency, its period and how much of it
  is kept.
- **Sharpness** (1 to 8, default 2) is the order of a Butterworth response: higher is a sharper
  cut-off, with more ringing. Set aside: the Gaussian shape and the choice between the two, as the
  choice wasn't wanted. A Gaussian has one fixed sharpness, while the Butterworth order is a
  sharpness setting in itself, so Butterworth was kept.
- A band typed the wrong way round (smallest above largest) is taken in order.
- The FFT filter, Wiener / ABSF, the peak mask and Strain (GPA) refuse an image with NaN or
  infinite pixels. So do Wiener (local), a Gaussian blur with a radius above 48 px, Background
  flatten by Large Gaussian or Rolling ball, Non-local means and Scan-line correction. The other
  filters keep the damage near the bad pixel.

**Mains noise** removes a sideways wobble locked to the mains, which changes along each line, so
the scan-line filter can't fix it.
- It reads the dwell time, flyback and line sync from the file (DigiScan tags in DM files;
  `DwellTime`, `LineTime` and `MainsLockOn` in Velox EMD files). Type them in if the file has none.
- The text under the settings gives, for each harmonic, the amplitude in pm, the frequency
  measured from the image and the amount left after correcting. A harmonic that is not clearly
  above the noise is left alone, and the text says why.
- Without line sync, each line meets the mains at a different phase. The filter measures the
  shift of 8 segments of every line against its neighbours, follows the mains phase through the
  frame and rebuilds the displacement at every pixel.
- With line sync on, all lines wobble alike and comparing lines shows nothing. The filter then
  measures the wobble against the lattice. This needs a lattice, and a line lasting at least one
  mains cycle; otherwise the filter says it can't be measured. A wobble that repeats in fewer than
  about 30 px along the line is too fast to measure this way and is left alone, with the reason.
- A vertical wobble is measured too, and corrected only if you choose Sideways + vertical and
  one is clearly present.
- Its first result takes a fraction of a second on a 4k image. After that, moving Strength
  reuses the measurement.

**Scan-line correction** works along the fast-scan direction and has two independent parts:
- **Brightness.** Compares each line's level (the mean of the middle half of its values) with a
  smoothed median of its neighbours. Sharp
  peaks in the 1-D spectrum of that series are regular atom rows and are kept; only the
  irregular part is removed.
- **Shift.** Cross-correlates each line with the two lines on each side, to a fraction of a
  pixel, and moves it back. Slow trends and regular patterns are kept, so a tilted lattice is
  not sheared straight. Lines that barely correlate with their neighbours, such as those
  between atom rows, are left alone. The second line from each end uses the one line on either
  side. The first and last lines have neighbours on one side only: their offset from the next
  line is measured and the usual step between lines at that end is taken off.
- **Shift is off by default.** On real HAADF images with known line errors added, it removed
  them on fewer than half and made some worse, especially at high magnification (15 Mx).

**How it stays live:**
- All filter work runs in the background, at lower priority, so the window stays smooth.
- A new setting cancels whatever was running.
- While a slider moves you see a preview:
  - zoomed in, the visible region at full resolution, for filters that only look at nearby
    pixels;
  - otherwise the whole image at reduced size (about 1,000 px across).
- The full-resolution result starts when the slider is released, or after it has rested for a
  moment, and replaces the preview when ready.
- Each filter's result is stored. Changing a filter recomputes only from that filter upward, and
  switching a filter off or on usually needs no computing at all.
- The FFT filter, Wiener / ABSF, Bragg, Despike, Wiener (local), Strain (GPA) and scan-line
  correction also keep the part of their work their sliders don't change (for Despike and Wiener
  (local), all but Radius and the window shape; for Strain, Output, Axes and Reference; for
  scan-line correction, each line's shift, so Strength), on images up to a little over
  4096 × 4096: moving one of those sliders again takes a half to a quarter as long.
- Stored results are limited to 4 GB, dropping the least recently used.

**Slow filters** (Patch-PCA) run in the background with Run, Stop and progress in their row; each step updates the view through the filters above, and Stop keeps the latest
result.

## The graph

A file's filters are first a line: a list of filters, each working on the one before. They become
a **graph**, boxes joined by wires, when the file needs more than a list can hold: a branch (two
filters off the same image), a box that joins images (Mix, Maths, Compare), or a second file. The
graph is what the Filters section draws on its **Graph** face; the list is its **List** face.

### The two faces

- **List or Graph**, at the top of the Filters section (Ctrl+E switches), shows the file's filters as a
  list or as boxes joined by wires. The switch is for the whole program, not for each file. A file
  whose filters are more than a line shows as Graph whatever the switch says, with List greyed, and
  its thumbnail in the browser carries a small graph mark. Undoing back past the step that made the
  graph gives the lines back.
- **View** in the menu bar sets the panels in one go. **Browse**: the file browser open, the right
  column at its usual width, the Filters as a list. **Graph**: the file browser folded, the right
  column half the window, the Filters on Graph, which then stands beside Info, the FFT and Display.
  They are starting points: afterwards every panel folds and resizes as before. The window
  remembers whether the Filters were on List or Graph. On a file whose filters are a graph, Browse
  leaves the Filters on Graph (List greyed) in the narrow column.
- The right column can be dragged wide. Wide enough (640 points), the canvas takes its whole
  height and Info, the FFT and Display stand beside it; narrower, they stay above it and the
  canvas has the list's place.
- On the canvas, drag the empty canvas to pan, turn the wheel to zoom, and double-click the empty
  canvas or press **Fit** to see everything. **Tidy** lays the boxes out in columns, each right of
  what feeds it. **Add** lists every box.

### Boxes and wires

The file's box has a dot for each channel. Every other box has its inputs down the left and its
outputs down the right, and each wire is coloured by what it carries. A series has a second ring on
its dot. A wire from an output the file no longer has is dashed. A box says **Not wired** where an
input it needs has no wire, and a box that could not run gives the reason in red. A box whose wire
comes from a channel the file lacks says, for example, **LAADF: not in this file**.

Click a box to select it, as its row would be: the picture shows it, with the comparison views for
it. Click an output's name to show that output. A click on the empty canvas leaves the selection
alone; Esc deselects. After a click on the canvas the arrow keys stay with it and do not change the
image; click the browser and they browse again.

The boxes are laid out for you until one is moved or added on the canvas. From then on wiring
leaves them where they are, and **Tidy** lays them out again. Drag a box to move it.

### Wiring

- Drag from an output's dot or name to an input to join them. Onto an input that has a wire, the
  new wire replaces it. Drag from an input that has no wire back to an output to make a wire the
  other way.
- While the wire is over an input it can't go into, it turns red and says why beside the pointer
  ("Would make a loop", "Takes an image, not a spectrum"). A wire let go on a box but not on an
  input does nothing, and Esc drops a wire in hand.
- Drag a wire off its input to move it to another input; let go on empty canvas to remove it. Click a
  wire and press Delete, or right-click it, to remove it; right-click an input to remove its
  wire, or an output to remove all its wires. Delete with boxes selected deletes them.
- An input that takes many wires (Mix) always shows one free dot below its wires: a wire let go
  on the box's input area goes there, and dragging a wire's dot up or down among the dots changes
  the order.
- Each change is one step of Undo and Redo.

### Adding boxes

- **Add** on the canvas's strip, or right-click empty canvas, lists every box under its group, with
  a search line: type `med` and press Enter for Median. From the strip the box goes at the end of
  the selected box's line, as the Filters menu's do; from a right-click it arrives where you
  clicked.
- Let go of a wire from an output on empty canvas for the menu of boxes that take what the wire
  carries; the one you choose arrives wired from it, with its first input where you let go, and
  the wire stays drawn while the menu is open.
- Drag a box that has no wires onto a wire and the wire lights up; let go and the box is put in
  it. A box with wires, or with no main input (Mix, Maths), does not light a wire.
- A box placed with nothing wired in takes its settings from the first image wired to it, if you
  have not changed them.

### Opened boxes

The arrow on a box's title steps it through its title only, its picture, and opened out (then back
to the title). Right-click a box for **Smaller** and **Larger**. An opened box holds what its row holds in the
list, and opening a row in the list opens its box.

- A slider on an opened box changes that box and what follows it; it does not select the box, move
  it or change what the picture shows.
- A filter that runs on Run has its Run on the box, greyed with **Select it to run** on a box that
  is not on the list on screen, where Auto reads **Auto**.
- Boxes under a box that opens move down to make room.
- The picture is a small copy of what the box makes, in the colours the main picture uses. A bar
  runs along the title while the box is being worked out, and the picture is dimmed while it is out
  of date. A filter that runs on Run and has not been run shows its input, dimmed, with **Not
  run**.
- The eye switches the box off; × deletes it.

**A filter's tool beside the picture.** A box (or list row) opened out whose filter has a tool or
a plot has a button that says what it opens: **Edit circles** (FFT peak mask), **Edit rectangle**
(Crop, Rotate), **Edit spots** (Strain) or **Plot** (Patch-PCA, Wiener / ABSF, Scan-line
correction, Mains noise). Press it and the filter's settings bar comes under the picture and its tool
beside it (the FFT of its input with the circles or spots, or its input with the rectangle), while the
picture stays on the selected box. Clicking any box or row ends it. A selected filter shows its tool as
before, without the button.

### Files and channels

- **The file's box** names each channel as the channel list does. Drag from any channel's dot to
  wire it: its filters are a branch of their own. Click a channel's name to pick that channel, as
  in the channel list, which still shows each channel's own branch.
- **A second file.** Right-click a file's tile or row in the browser and choose **Add to graph**,
  drag the tile onto the canvas (a mark shows where its box goes), or choose **Add file** in the
  Add menu to pick a file from anywhere. It arrives as a second file box with a small lock, named
  by its file, with an output for each channel. It stays on that file whatever the browser does,
  while the first file box follows the browser, so each file you browse to is mixed or compared
  with the same second file. Its channels wire like any others; a Mix says **sizes differ** where
  the images are not of one size. A tile let go anywhere but the canvas adds nothing. A file the
  program cannot show is refused with **Not an image file**. A second 4D file or spectrum image
  file gives its **4D scan** or spectrum images as outputs, and a detector wired to each lets you
  Ctrl+click the two images to compare them. The scans are read one at a time, each into half of
  the free memory; a scan that has to be binned says so in its box's title (**binned 4 × 4**), and one
  that cannot be held even binned says **Not enough memory**. The pattern pane shows the scan of the
  line the selected box is on, so it changes file with the selection. If the file is moved or deleted its box
  says **File not found** and every box that reads it says **Not wired: File not found**; the
  **×** on its title takes the box out.

### Plots

A box whose output is a curve (**Sum spectrum**, the spectra of PCA and NMF, **Pattern profile**'s
**Radial** and **Angular**) shows it as a plot in the picture area. The wheel zooms the axis about
the pointer, a double-click or **Fit** shows all of it, **Log** puts the values on a log scale, and
the pointer's place on the axis is written at the bottom right. Several curves are drawn in
different colours with their names. A right-click offers **Save CSV…**: a column for the axis and
one for each curve.

### Mix, Overlay, Maths, Compare, Frames and Save

These have no main input, and each is wired from the end of a line by its first input (Mix, Overlay, Maths)
or from wires you draw.

- **Mix** (group Combine) adds the images wired into it. Opened out it has a line for each image wired in,
  named by what it is ("HAADF", "After Gaussian blur"), with a **Weight** slider (0 at its left
  end, then 0.001 to 100 on a log scale; Left and Right on the slider step it), an **Invert** tick, and
  a small histogram of that image with two handles for the range it is brought to before mixing
  (Low and High, standing at its 0.5 and 99.5 per cent points while Auto; drag a handle to set that
  end, double-click it for Auto again; greyed while Normalise is off). **Normalise** (on by default)
  is a tick for the whole box: with it on each image is brought to its range and Invert turns it round; with it off the images are added as they are, and Invert means minus. The box grows
  by a line for each wire, and the boxes under it move down.
- **Overlay** (group Combine) lays the images wired into it over each other in colour: a grey
  HAADF with two to four element maps on top, say. Opened out it has the same line for each image as
  Mix (a **Weight** slider, the histogram with its Low and High handles) and a **Colour** for it:
  Red, Green, Blue, Cyan, Magenta, Yellow or White. The first image wired in starts White, the next
  Red, Green, Blue, and so on. **Normalise** (on by default) brings each image to its range, as in Mix;
  with it off each is divided by the largest value of any of them. Each image is tinted with its colour
  and multiplied by its weight, and the tints are added and held at full brightness. Its picture is in
  colour: Display's black, white, gamma, colour map and Log are greyed while it shows, the status line
  gives the three values (red, green, blue) under the pointer, and its FFT is of its brightness.
  Images of different sizes say **sizes differ**. File › Export PNG and Export TIFF write its
  colours as they are on screen (a TIFF with three 8-bit channels); File › Save, a HyperSpy file,
  is not offered for it.
- **Maths** (group Combine) has an **Operation**: Add, Subtract, Multiply or Divide.
- **Compare** (group Combine) takes **A** and **B**. Click it and the picture shows A and B as it
  shows two boxes Ctrl+clicked, opening on Split image. Its **Difference** output, A minus B, is an
  image like any other: wire it on, save it, look at it. With B not wired it says **Not wired**; two
  images of different sizes say **sizes differ**.
- **Frames** (group Series) has **First** and **Last** (counted from 1) and gives those frames as a
  shorter series; the same number gives that one frame as an image, which stays put while you
  step through the series. Last can't go below First: the one you didn't move follows. Two
  Frames boxes off one series give two frames, or two groups, to wire to different boxes. Wired from a
  single image it gives that image.
- **Save** (group Output) has a **Format** (HyperSpy, TIFF, PNG) and a **Name** for the ending of
  its file's name. File › Save writes each wired Save box (see Saving).

Each change on an opened box is one step of Undo, and a slider dragged is one. Dragging a weight does not select the box or
change the picture shown.

### Selecting several, comparing two, copying

- **Several boxes.** On the Graph, Shift+click adds a box to the ones selected (Shift+click a
  selected box to drop it), and Shift with a rectangle dragged on empty canvas selects every box
  it touches. The picture stays on the box clicked last, which has the strong outline; the others
  have a thinner one, and there is no settings bar. Drag any of them and all move together; Delete
  removes every one (each joins its neighbours as one box does; the file's box stays). Esc goes
  back to the one clicked last.
- **Two boxes.** Ctrl+click a second box (or its output's name, or a second row of the list, or
  the Original row) and the picture compares the two results, the first one clicked on the left.
  The bar offers the two boxes, Difference, Split image, Split FFT and **Divider**
  (see Comparing). Right-click a box and choose **Add Compare** to make a Compare box from the two.
- **Copying.** Ctrl+C copies the selected boxes with the wires between them, Ctrl+V pastes them at
  the pointer, and Ctrl+D copies and pastes them a little down and right. These work with the
  pointer over the canvas. A wire that came into a copied box from outside is made again on the
  copy if what it read is in the file: a copy of a box reads what the first one read, so
  duplicating a box on a line makes a branch ("try another setting": duplicate, change it,
  Ctrl+click the two). Pasting in another file's canvas wires a copy that read a channel to the
  channel of that name.
- Each of these is one step of Undo.

### What Undo, the arrow keys, Keep filters and Batch do with a graph

- **Undo and Redo** cover the whole graph (boxes, wires, settings, where boxes sit), the file's
  measurements and its pixel size, as one history. Moving boxes and Tidy are steps; opening a box
  or showing its picture is not. Undo never changes the file.
- **The arrow keys** browse the files as before. After a click on the canvas they stay with it.
- **Keep filters when changing image**, on: moving from a file that has filters to
  another file gives that file them, fitted to it (lengths in nm, settings left on Auto
  worked out again, boxes the file can't run switched off). A file with filters of its own keeps
  them. A second file box stays on its own file.
  What is carried goes by what you were looking at: images get the graph of the last file left
  looking at images; a file reached while looking at a 4D scan or a spectrum image opens on the
  same one if it has it, with the graph of the last file left looking at that. A file without it
  is looked at as its images. A drawn detector stays where it lies on the new patterns (binned or
  not) and is Sum where it does not, a preset goes on the new bright disc, an energy window stays
  in eV where the new spectrum image has those energies and is Auto where it does not, and SSB's
  beam energy, convergence and scan step go back to Auto. A graph none of whose wires from the
  file find an output of their kind on the new file is not put on it.
- **Batch** (File › Batch…) runs the graph on every ticked file, carried to each as Keep filters
  carries it. See Saving.

### The graph in its own window

Windows only; on the Mac and Linux the canvas stays in the panel. **View › Graph in its own
window**, or **Window** on the canvas's strip, moves the canvas to a window of its own, for a second screen.
The main window goes back to its ordinary shape and its Filters section shows the list: the line
that leads to the selected box, with the box the line starts at (a Mix) as its bottom row where
Original is for a line from the file, which opens to its settings. Click a box in the canvas window and
the picture in the main window shows it and the list follows. The arrow keys, Ctrl+Z and the other
shortcuts work from either window, and Quit closes the whole program. **Dock** on the canvas's
strip, or the window's close button, puts the canvas back in the panel, wide as in Graph; closing
it while a box, a wire or a setting is being dragged drops that drag. Closing the main window
quits and the canvas window goes with it. The window is not remembered: the next start has the
canvas in the panel. A file's tile dragged from the browser onto the canvas window adds a second file as
it does onto the panel; where the windows can't be told apart (one screen, one on top of the
other), **Add to graph** in the tile's right-click menu does the same.
