# Changes

What changes for the user in each version. The newest is at the top.

## Unreleased

- **SSB** refines its own **Defocus** and **A1** when they are on Auto: it starts from the parallax fit's, keeps the shared turn and mirroring, and finds the defocus and astigmatism its own signal is strongest with. Its note shows both, such as **Defocus −5.4 nm (shared −7.0)**. Centre of mass, DPC and Parallax keep the shared values, and anything typed in SSB's box is used as before. On the two WS2 scans SSB's phase now matches ptychography at 0.89 and 0.59, against 0.72 and 0.44 with the shared values; on simulations it is unchanged. Refining takes under a second on the binned patterns.
- **Virtual detector** and **Centre of mass** / **DPC** have **Upsample** (1, 2 or 4): the image on a grid 2 or 4 times finer than the scan, each detector pixel's image moved back by the parallax shifts Parallax finds and added, as Parallax does for the whole bright disc. A virtual detector offers it for BF, ABF and a drawn detector (on the bar too, once the detector is added as an image), not for Sum, ADF or HAADF, which hold nothing finer; pixels of the detector outside the bright disc are left out, and the note says what share of the counts that was when it is 2% or more. Centre of mass and DPC give X, Y, Size and the integrated image on the finer grid. Upsampled, these boxes run in the background as Parallax does. On simulations of a scan with 0.8 Å steps, the parts of the image finer than the scan can hold come back (correlation with the true image in that band 0.4 to 0.7, from none), and the same as py4DSTEM's upsampling (correlation 0.98 to 0.99); on WS2 scanned at twice its step, lattice spots finer than the scan can hold come back.
- **Parallax** has a second output, **Corrected**: the image with the contrast the defocus and astigmatism turned over turned back (as py4DSTEM's `aberration_correct`), so atoms come out bright on either side of focus. On the same simulations it matches the true image better than the plain one (correlation 0.75 to 0.85 at Upsample 4, against 0.65 to 0.71 without upsampling). Atoms come out dark when the turn is half a turn from the true one, as SSB's phase and iCoM do; typing the turn 180° on turns all three over.
- Where the parallax shifts don't fit (a thick crystal) or are too small (near focus), Parallax, Virtual detector, Centre of mass and DPC don't upsample: the image is the scan's own, enlarged, and the note says **not upsampled** and why. The parallax fit is also not taken when its shifts are as scattered as they are large, as on a scan too coarse for the lattice (1.2 Å steps on MoS2), where it gave a wrong defocus.
- Clicking or dragging on an upsampled image picks the right scan position.
- The turn is no longer sometimes half a turn out. The parallax shifts give the turn only up to half a turn (half a turn more with the opposite defocus gives the same shifts), and the fit often took the wrong one, so Corrected, iCoM and SSB's phase came out dark where the atoms are. Now the half is the one whose integrated centre of mass is bright where the dark-field share of each pattern is high, which holds for a thin specimen at any defocus. It was right on all of 14 simulations (both signs of defocus, several turns, mirrored and not, and 2000 electrons a pattern), where the fit had been wrong on 7; on the two WS2 scans it gives turns of 238° and 60°, as ptychography did. Where the test is not sure (a thick crystal), the turn is left as found and Parallax's note says it may be 180° out. Defocus is in the sign SSB uses: on these WS2 scans that is −21 and −6.4 nm, which the microscope recorded as +15 and +4.5 nm.
- Parallax's **Smoothing** is at least 1.25 scan pixels: on a coarse scan less smoothed nothing and the shifts locked onto the lattice (the two WS2 scans taken at twice their step read 12 and 3.5 nm where the full scans read 23 and 6.4; now 23 and 6.0).

- **Parallax** finds the shifts the standard way by default (**Method** **Standard**, as py4DSTEM: each part of the bright disc's image lined up with the mean, from coarse to fine, and the shifts fitted to the optics), with **Smoothing** (80 pm) of the lining-up so that a lattice does not lead it astray; **Sharpest** is the earlier way, the shifts that give the sharpest image. Its **Defocus**, **A1**, **A1 angle**, **Turn** and **Mirror** are those SSB uses, with the same signs: on Auto they show what was found; typed in, they are used instead.
- **Centre of mass**, **DPC**, **SSB** and **Parallax** use one turn, mirroring, defocus and astigmatism for a scan, and show the same on Auto: from the parallax fit when its shifts fit, else the turn from the centre of mass and the defocus and astigmatism from SSB's guess (Parallax's note then says so). SSB's **Defocus**, **A1** and **A1 angle** are on Auto when the box is added. A value typed in a box is used by that box alone. On two thin WS2 scans the parallax fit gives turns of 58° and 60° where the centre of mass gave 42° and 65° (59° by ptychography). **Guess** on SSB starts from that turn, with and without the parallax fit's defocus and astigmatism, and keeps the one SSB's signal is stronger with.
- Parallax's defocus is no longer read high: on simulations 5, 10 and 20 nm read 4.6, 9.2 and 20.5 (was 6.2, 9.5 and 21.2), as py4DSTEM, and the thin WS2 scans −21 and −6.4 nm (19.5 and 6 to 9 by ptychography, in the opposite sign).
- The PCA and NMF boxes of a 4D scan and of a spectrum image have a **Poisson** tick: ticked, they work on the counts scaled for Poisson noise (as HyperSpy's `normalize_poissonian_noise`), and the maps, patterns, spectra and Rebuilt output are in counts again. It is ticked for NMF and not for PCA when the box is added, and a box saved before reads the same way; spectrum-image PCA was Poisson-weighted before unless the data had values below zero. Poisson PCA is not centred, as in HyperSpy. NMF's misfit is that of the data as it worked on.
- The spectrum-image PCA and NMF boxes have a **Zero level** tick and a **Level**: each value has the level taken off and what is then below zero is taken as zero, so counts below the level count as the level; the Rebuilt spectrum image has the level added back. Ticked, the spectrum shows the level as a line across it (the level times the number of spectra the curve adds up), shades what is below it and gives the share of the spectrum image's values below it; drag the line up or down to set the level, one step of Undo. Without a zero level, Poisson and NMF take values below zero as zero, and the box's note says how many. On a 17 GB scan with the data already on the graphics card, NMF of 12 components takes 0.6 s (was 2.8 s), and PCA 0.5 s (was 1.1 s).
- A 4D file opens as its 4D scan: the pattern on the left and the sum of each pattern on the right, with nothing added to the Filters and no **Sum** in the channel list. A spectrum image picked in the channel list is shown by itself in the same way. Add a **Virtual detector** or an **Energy window** from the **4D** or **Spectrum** menu when you want one. Every step on a line is a row of the Filters list, a virtual detector as well as a filter; the list gives way to the graph only when the file has a branch or a second file. Click the scan's row at the bottom of the list to see the scan by itself again.
- 4D: drag inside the rectangle picked on the scan image to move it; the arrow keys move that rectangle, or the detector on the pattern, after a click on either. A 4D filter added goes in front of the virtual detector.
- While a 4D scan or a spectrum image is what is in hand (nothing selected, or its row at the bottom of the list), the top bar's menus are the **4D** or **Spectrum** ones (Virtual detector, SSB, PCA, NMF, Centre of mass, DPC and the rest); select a row that makes an image and the filter menus come back. After, Before and the other comparison views compare pictures only, never a scan or a spectrum image.
- On a 4D scan's or spectrum image's PCA or NMF box, each component in the strip has a tick: click a tick, or drag across several, to tick or untick them (the first one you press decides which). **Rebuild** on the box's bar makes the Rebuilt output from the ticked components (**Keep**), or the data with them taken away (**Remove**, for a component such as a scan instability); the bar says what is used, such as **Rebuild from 1–3, 5**. With Rebuild on, a change of ticks or of Keep and Remove gives the new Rebuilt output at once, from the components already found, with no Run; each change is one step of Undo. A box saved with Rebuild from the first N comes back with components 1 to N ticked. A change to Components, Region or anything else that changes the work still waits for Run.
- Strain's **Max shear** output is shown in the same colours as the Maps view (lightness the size of the shear, hue its direction) with their key in the corner of the picture, and Save and Copy image give that colour picture. File > Save's Each output, a Save box and Batch write Max shear as its size in %, a number for each pixel, as before.
- A new box, **Background** (Add › Spectrum), takes a power-law background off a spectrum image: the power law is fitted at every pixel to the window **From** to **To** and taken off from there upwards, with the channels below the window zero. Choose an **Element** and an **Edge** (onsets from exspy's table) and an Auto window ends 5 eV before the edge's onset. With the box selected, the spectrum shows the window and the edge's onset.
- Copy all panels draws an Overlay's picture in its colours, and the label over a picture that starts at an Overlay or a Mix names that box, not **Original**.
- A PNG saved from a box's **Removed** output is in the two-sided colour map set for the residual, with its limits set round zero, as on screen.
- Export figure with a scale-bar length you type labels it like the automatic bar (**5 nm**, not **5.000 nm**).
- Left and Right on a setting that is on Auto start from the value the slider shows.
- After a 4D PCA, NMF or SSB run, the Filters section no longer stays on **Full resolution** as if still waiting.
- A new box, **Element map** (group Spectrum), makes the map of one element from an EDS spectrum image: pick the **Element** and the **Line** (Auto is the element's strongest line inside the spectrum's energy range) and the image is the counts in a window round the line, which can go straight into **Overlay**. **Width** Auto is the window HyperSpy uses, twice the width of the peak at half its height (130 eV at Mn Ka, wider at higher energy); a number is the window's width in keV. The box is named by its line, such as **Fe Ka**. With the box selected, the spectrum shades its window, marks the chosen line with its name, and marks the element's other lines inside the spectrum's range fainter, so you can see whether a peak is really that element.
- Keep filters gives the next file the filters of the file you left on every channel whose name it has, not only the channel on screen, for plain lines of filters as for graphs; a slow filter that arrives waits and starts once the file has stayed on screen. Changing channel inside a file still copies that channel's filters onto the new channel.
- Undo and Redo work the same on every file: Ctrl+Z undoes the last change made to the file, on any of its channels (filters, boxes moved, Tidy, measurements), and a change on a channel that is not on screen says which in the status line. Each file keeps its own 200 steps; the first change to a file with no filters goes back to the file as it was opened.
- A filters file finds the second files and Noise2Void models its filters use on another machine: first beside the filters file (the file's place from the filters file's folder is written in it), then at the full path, then a file of the same name beside the image on screen. **Filters › Save filters…** also writes beside the filters file any model that has no file yet, as `<filters name> model 1.safetensors` (boxes holding the same model share one file; the status line adds **and 1 model**); a model that has a file is only named. On a second file's box that says **File not found**, or a Noise2Void box that says **Model file not found**, right-click **Find file…** and choose another; one Undo brings the old one back.
- Dragging a setting under Noise2Void filters no longer ends and restarts the Noise2Void trainer when a result is given up on: the trainer stops that image between passes, answers the next one and keeps its model. A trainer from an earlier version is refused with a message.
- **Train…** on a Noise2Void row or box trains on the image wired into it: after a Bin the binned image, after a Mix the mix, with that image's pixel size, and the view's left half shows what it trains on. A box wired straight to the file's channel trains on the file's own image as before. The large button there reads **Use model** and puts the new model on that filter, in one step of Undo.
- An opened Noise2Void row or box has **Load model…**, **Save model…** (greyed with no model) and **Train…**. Load model… puts a model file on that filter in one step of Undo, or says **Not a Noise2Void model**. Save model… writes that filter's own model where you choose and the line then names the file. Train… opens the Noise2Void view for that filter, whose large button reads **Use model** and puts the model on that filter. On the canvas, Add › Noise2Void adds the box where you asked, opened out, with **No model**. Its note **Trained at 0.020 nm/px** is in the warning colour.
- Nothing about a Noise2Void model is written unless you press Save model…: the `n2v_models` folder is no longer written to (an existing one is left where it is). With Remember on, a filter whose model came from or was saved to a file comes back with it; one whose model was never saved says **Model not saved**; one whose file has gone says **Model file not found**. A saved image's record names each Noise2Void filter's model (name, number, file).
- A Noise2Void filter that has no model says **No model**; a deconvolving model on an image with no pixel size says **No pixel size** and passes the image through. A model trained at a pixel size more than 10 % from the image's shows **Trained at 0.020 nm/px** (in the Noise2Void view and as the box's note).
- Ctrl+click a third and a fourth box (or row, or output) and the picture shows up to four side by side: three in a row when the area is wide, otherwise two above and one below; four two by two. Each picture carries its box's name, they pan and zoom together (through a Bin, at the same place), share one contrast, and a small cross marks the pointer's place in the others. The bar offers **Split image** and **Split FFT**. A fifth Ctrl+click replaces the fourth, and Ctrl+click on one already picked takes it out. File › Save offers each picture.
- **Filters › Load filters…** also takes an `.hspy` the program saved: the filters that made it go onto the file on screen (of an image saved with several channels, those of the channel of the same name, else the first). A Noise2Void filter in it comes back with **No model**. With Remember my folders and settings on, **Filters › Recent filters** lists the last eight filters files saved or loaded.
- **Filters › Save filters…** writes all of the file's filters (its lines, or its graph with the boxes' places) to a `.json` file of your choice, named `<image> filters.json` beside the image. **Filters › Load filters…** puts the filters of such a file on the file on screen in the place of what it has, fitted as browsing fits a graph: each wire finds the channel of the same name, then the one in the same place, and a length keeps its size in nm. One Undo brings back what was there. A file saved by a newer version says **Saved by a newer version**, one that is not a filters file says **Not a filters file**, one made on another kind of file says **Made for a 4D file** (or an image file, a spectrum file), and one with nothing in it says **No filters in this file**; the file on screen stays as it was.
- A new box, **Overlay** (group Combine), lays images over each other in colour, for a grey HAADF with two to four element maps on top. Each image wired in has a **Weight**, a **Colour** (Red, Green, Blue, Cyan, Magenta, Yellow, White) and the range handles Mix has; **Normalise** is one tick for the box. Its picture is in colour at Fit and 1:1 with the same pan and zoom, the small picture on its box is in colour, Display's black, white, gamma, colour map and Log are greyed while it shows, the status line gives the three values under the pointer, and the FFT is of its brightness. Export PNG and Export TIFF write its colours as they are (a TIFF with three 8-bit channels).
- A box whose output is a curve shows it in the picture area as a plot: click a **Sum spectrum** box for its summed spectrum. The wheel zooms the axis, a double-click or **Fit** shows all of it, **Log** puts the values on a log scale, and a right-click offers **Save CSV…**. The spectrum pane draws with the same plot.
- **Pattern profile** in the Add menu's 4D group, after Mean pattern: its **Radial** and **Angular** outputs are the pattern's mean in each ring about the bright disc and in each degree round it, shown as plots.
- A second 4D file can be put in the graph, by dragging its tile onto the canvas or from the Add menu: its scan is read after the first's, into half of the free memory, and a file box says **binned 4 × 4** (or 2 × 2, and so on) when its scan is held binned. A scan that cannot be held even binned says **Not enough memory**. A file with a spectrum image and no image is accepted as a second file too.
- PCA and NMF of a spectrum image show their components: the settings with **Run** and **Stop** under the picture, then a strip under the panes with the scree plot and each component's map. Click one for its map and its spectrum on the spectrum pane. Ticking **In the rectangle** or **In the energy window** takes the rectangle picked on the image or the Energy window's range.
- File › Save and Batch work with 4D and spectrum results. A detector's image, a Centre of mass map or an energy window's image is saved as the picture shows it, with the scan's step as its pixel size; if the picture is still the rough one, Save waits for the finished result. Batch runs a graph that starts from a scan or a spectrum image on every ticked file and lists a file whose picture is its 4D scan as "4D file". Saving from a 4D file no longer fails with "HDF5 signature not found".
- Keep filters carries a graph with 4D and spectrum boxes too. A file reached while you were looking at a 4D scan or a spectrum image opens on the same one if it has it, with the graph of the last file you left looking at that; looking at images, it gets the graph of the last image file as before. A drawn detector stays where it lies on the new patterns and is Sum where it does not; an energy window or PCA's energy range stays in eV where the new file has those energies and is Auto where it does not; SSB's beam energy, convergence and scan step go back to Auto. A graph that finds nothing of its own on the new file is not put on it.
- The spectrum view reads the file's graph, as the 4D view does. Pick **EELS core-loss**, **EELS low-loss** or **EDS** in the channel list: the spectrum on the left, each spectrum's total on the right, or the image of its **Energy window** once one is added. A drag on the spectrum sets that box's **From** and **To** (one step of Undo) and the image follows; **Sum** on the image sets both to Auto. Each spectrum image has its own window and picture, so both halves of a dual EELS file are in use at once, and Ctrl+click on the two Energy windows compares them. **Edit energy window** on the box brings its spectrum beside the picture of another box. A file with spectrum images no longer opens in the spectrum view by itself: it opens on the output you were on. The tools bar's spectrum list, **Images**, **Spectrum** and **Decompose** are gone; PCA and NMF are boxes in the Add menu's Spectrum group.
- A 4D file opens on its scan: the diffraction pattern on the left, and on the right the sum of each pattern, rough while **Reading patterns** shows and exact when the patterns are read. The right column stays open, and the tools bar's Detectors, Decompose, Phase and 4D filters menus are gone: a virtual detector's settings are under the picture (**Sum**, **BF**, **ABF**, **ADF**, **HAADF**, then **Disc**, **Ring**, **Rectangle**, **Polygon**), the other 4D boxes are in the Add menu's **4D** group, and image filters go on top of the detector like any box. The convergence angle is in the pattern's right-click menu.
- Dragging the detector on the pattern sets the box's settings, so the image follows through the same path as any setting; the whole drag is one step of Undo. A click or a rectangle dragged on the pattern while the detector is Sum or a rectangle makes that pixel or rectangle the detector. A second detector reading the same scan is drawn thin on the pattern, and a click on its rim selects its box. **Edit detector** on a detector's box brings its pattern beside the picture of another box.
- The 4D boxes are in the Add menu's **4D** group while the line of the selected box has a scan on it: **4D filters**, **Centre of mass**, **DPC**, **PCA**, **NMF** and **SSB**. A box that reads the scan the picture's line reads is a second branch, and the Filters show the graph. Centre of mass, DPC, PCA, NMF and SSB show their settings under the picture. **PCA** and **NMF** have **Components**, **Region** (**Whole pattern**, **Inside disc**, **Outside disc**, outlined on the pattern), **Rebuild from** with **First components**, and **Run** with **Stop**; after a run a strip of the components' maps under the panes, with the scree plot, shows one at a time, its map as the picture and its pattern on the left. **SSB**'s settings have units (kV, mrad, pm, nm, µm, °) and **Guess** writes what it finds into the settings as one step of Undo.
- A change to a box that is not a filter (a virtual detector, an energy window) is a step of Undo.
- With the Graph open, clicking another box shows its picture at once whether or not the small pictures on the boxes are finished, and the small pictures appear one by one; scrolling the canvas never starts the big picture again.
- `--threads N` holds the whole program to N of the processor's threads on Windows and Linux, the Noise2Void trainer included; `--verbose` says `Using N of M threads`. On a Mac each kind of background work is held to N.
- The channel list holds every output of the file: its images, then its **4D scan** and each spectrum image (**EELS low-loss**, **EELS core-loss**, **EDS**). Picking a scan or spectrum image gives it a first box if nothing reads it yet (a virtual detector, or an energy window), selects it and shows its picture; Undo does not take that box away. The bottom row of the list takes the scan's or spectrum image's name. The work going on is listed over the picture whichever view is on.

- Windows: the canvas can be in a window of its own, for a second screen. **View › Graph in its own window** or **Window** on the canvas's strip moves it; the main window keeps its ordinary shape and its Filters section shows the list, which for a line that starts at a Mix has the Mix as its bottom row, with its settings, where Original is for a line from the file. Clicking a box in either follows in the other; the arrow keys and shortcuts work from either window. **Dock** or the window's close button puts the canvas back in the panel; the window is not remembered between sessions.
- A Blend's With, Mask's Apply to and Patch-PCA's Patches from name a line's start by its Mix when the line starts at one, not Original.

- Graph: a second file. **Add to graph** in the right-click menu of a file's tile or row, dragging the tile onto the canvas, or **Add file** in the canvas's Add menu puts a second file box in the graph, with a lock and a channel output for each channel. It stays on its file while the first file box follows the browser, so each file you browse to can be mixed or compared with it. A file with no image is refused with **Not an image file**; a second file that has gone says **File not found** on its box and **Not wired: File not found** on the boxes that read it.
- Graph: Shift+click adds boxes to the selection, and Shift with a rectangle dragged on empty canvas selects the boxes it touches. The picture stays on the box clicked last. Drag one and all move together; Delete removes them all; Ctrl+C, Ctrl+V and Ctrl+D copy, paste (also in another file's graph) and duplicate them with the wires between them. Each is one step of Undo, and Esc goes back to the one clicked last.
- A box or row opened out whose filter has a tool or a plot has a button, **Edit circles**, **Edit rectangle**, **Edit spots** or **Plot**, that brings its settings bar and tool beside the picture of the box selected; the next click on a box or row ends it.

- Ctrl+click a second box on the Graph, or a second row of the list, and the picture compares the two results, the first one clicked on the left; the bar names them, with **Difference**, Split image, Split FFT and **Divider**. Ctrl+click a third to replace the second, or the second again to go back to one. Ctrl+click no longer adds rows to a larger selection (Shift+click still takes the rows between). Right-click a box with two compared and choose **Add Compare** to make a Compare box from them.
- Graph: a new box, **Compare** (under **Combine**), takes A and B; click it and the picture shows them as two boxes Ctrl+clicked. Its **Difference** output (A minus B) is an image like any other. File › Save with two compared offers each of the two and their Difference.
- **Divider** (one picture, Before left of a line you drag and After right of it) is another view on the bar, for a filter's Before and After as much as for two boxes.

- Keep filters (and a saved graph loaded onto another file) now carries the FFT peak mask's lattices and apertures and Strain's two spots by physical spacing: onto an image with another pixel size they sit at the same 1/nm, and the apertures keep their size in 1/nm. Between images without a calibration they still carry by pixels.
- Graph: on an opened Mix each image wired in has a small histogram with two handles for the range it is brought to before mixing. Auto puts them at the 0.5 and 99.5 per cent points; drag a handle to set that end, double-click it for Auto again. They are greyed while Normalise is off.
- Graph: a box opened out now holds the settings of a **Mix** (a line for each image wired in, named by what it is, with a Weight slider from 0 up to 100 on a log scale, an Invert tick, and a Normalise tick), of a **Maths** (Operation), of **Frames** (First and Last) and of a **Save** box (Format and a Name for its file's ending, which replace the small window that showed for a Save box selected alone). Dragging a weight is one step of Undo and does not select the box or change the picture. **Channel mix** is no longer in the menus (the Mix does what it did); a list that holds one still opens and gives the same picture.
- 4D files: the bar while a scan too large for memory is read says "Reading patterns, binned 2 × 2" (or 4 × 4, 8 × 8).
- Graph: a new box, **Frames** (under **Series** in the Add menu), gives the frames from First to Last of a series, counted from 1; the same number gives that one frame as an image that stays put while you step through the series. The background run of a video now works for any line of a graph, not only one that starts at the file's own channel: it covers as many frames as the box on screen has, and the frames it reads ahead from the file's other channels are counted in its memory.

- Graph: clicking a channel's name on the file's box picks that channel, as the channel list does, and a channel wired on the canvas has its own branch. A file whose channels differ in size (a spectrum file's images, some TIFFs) is worked on with each channel's own size and pixel size, and a Mix of channels reads nothing from disk twice that is already open.
- A **View** menu between Image and Filters: **Browse** (the file browser open, the right column at its usual width, the Filters as a list) and **Graph** (the file browser folded, the right column half the window, the Filters on Graph). Each only sets the starting arrangement; every panel still folds and resizes as before. The List or Graph choice is remembered with Remember my folders and settings.
- File › Save writes what the picture shows: the selected box's result, or with nothing selected the end of the line on screen, and the dialog names it and offers the others (a box's Removed, saved when Residual is on screen; the result of each of several selected boxes). A save of a Mix or any graph stores the part of the graph behind it in the file. A new **Save** box (group Output) writes what is wired into it in HyperSpy, TIFF or PNG, with a name ending you can type; File › Save writes each beside the file chosen.
- File › Batch runs a graph as well as a line: each ticked file gets the graph carried to it, a second file box stays on its own file, every Save box writes its file in the folder chosen, and with none, what the picture shows is saved. A file the graph can't run on is listed with the reason.
- Measurements belong to the line they were made on (a channel, or a Mix) and the picture size they were made at: they show on any box of that line with a picture of that size. A Crop, bin or rotate switched on hides them instead of deleting them, and switching it off shows them again. Undo covers measurements on every line.
- Undo and Redo cover where boxes sit on the Graph canvas: moving boxes and Tidy are steps (moves one after another are one), and opening a box is not. A file with a graph has one history for the graph, the file's measurements and its pixel size; Undo past the step that made the graph gives the lines back and Redo goes forward again. The status line names what was undone, such as "Undo: Gaussian blur, Sigma" or "Redo: added Median".
- Only one heavy job works at a time. A Run pressed while another is working says **Waiting**
  (in its row, its settings and on its box in the Graph) with **Stop**, and starts when the other
  ends; the file on screen goes first, and a Batch, Export video or Noise2Void's Each on its own
  gives way between files. The status line names a job working on another file, with a small
  **Stop**. A video's frames are not filtered ahead while a heavy job works or waits.
- Graph: right-click empty canvas for a menu of every box under its group, with a search line (type `med`, press Enter); the box arrives where you clicked. Let go of a wire from an output on empty canvas for the boxes that take what it carries; the one chosen arrives wired, with its first input where you let go. Drag a box with no wires onto a wire and let go to put it in the wire. Wiring, adding and deleting on the canvas now leave the boxes where they are; Tidy lays them out again.
- Filters: a new filter, or Mix or Maths, goes at the end of the selected box's line (the list on screen with nothing selected) in the list and on the canvas alike. Mix and Maths are wired from that end by their first input, which makes the filters a graph. A box placed on the canvas with nothing wired in takes its settings from the first image wired to it.
- Remember my folders and settings now keeps a file's graph as well as its list: the boxes come back where they were, and a second file that has gone keeps its box, which says "File not found".
- Measurements, spot marks and their rulers take colours that stand out from the colour map in use
  and from each other (measurements on the image by the image's map, those on the FFT, spot marks
  and rulers by the FFT's), and every line has a thin black or white outline. Right-click one for
  **Colour** (Auto or one of eight swatches) and **Delete**; the coloured number in the
  measurements list opens the same swatches. A chosen colour stays when the colour map changes,
  and changing a measurement's colour can be undone.
- File > Save's Each output is now offered for Strain: eight files, `name_spot1`, `name_spot2`, `name_exx`, `name_eyy`, `name_exy`, `name_rotation`, `name_hydrostatic` and `name_max_shear`.
- Filters: Nodes is now **Graph** (Ctrl+E switches between List and Graph): the file's box with
  a dot for each channel and each filter a box with inputs down the left and outputs down the
  right, joined by wires coloured by what they carry. Drag the empty canvas to pan, wheel to zoom,
  Fit and Tidy, an arrow on each box to show its title only or its picture, an eye and ×, and
  boxes can be dragged. Each box with its picture shows a small copy of its output, with a bar
  along its title while it is worked out. Click a box or an output's name and the picture shows it. After a click on
  the canvas the arrow keys do not change the image.
- Graph: the arrow on a box has a third step that opens the box out with its settings, the same
  as its open row in the list (opening one opens the other). Dragging a slider on a box changes
  that box and what follows, and does not select it, move it or change the picture. Right-click a
  box for Smaller and Larger. Boxes under one that opens move down.
- Graph: wires are made by dragging from an output to an input (a wire already there is
  replaced), moved by dragging off their input, and removed by clicking one and pressing Delete,
  right-clicking it or right-clicking an input or output. A wire that can't go in is red with the
  reason beside the pointer; Esc drops a wire in hand. A Mix always shows a free dot for its next
  wire, and dragging a wire among its dots changes the order. Delete removes the selected box.
  A box fed from a channel the file lacks says, for example, "LAADF: not in this file".
- Graph outputs are named as the manual names them: Background flatten's second output is
  Background; Scan-line correction and Mains noise have Corrected and Removed; Noise2Void with a
  deconvolving model has Denoised and Deconvolved; Mask has Masked and Mask (0 to 1), and its
  first input is Mask from. Blend, CLAHE and Mask have no Removed.
- A file whose filters are a branch or a box that joins shows as Graph with List greyed, and its
  thumbnail carries a small graph mark.
- The right column can be dragged as wide as the window allows. With Graph and 640 points of
  width, the canvas takes the column's height and Info, the FFT and Display stand beside it.
- With a box that joins channels on screen the channel picker no longer asks for a channel by
  itself, which left the image on no channel.
- Strain (GPA) picks its own two spots on the FFT (+ Spots, + Hexagon, + Rectangle), shown beside
  the image; it no longer needs an FFT peak mask below it. Old lists take that mask's lattice.
- FFT peak mask (Bragg): every lattice, spot and box has an on/off switch, and so has The rest
  (everything outside the circles), with shortcuts (All, Apertures only, Rest only, one lattice
  only) in place of Keep/Remove and Output; any number of lattices; dragging a circle's rim sizes
  that lattice only; right-click a lattice's spot to leave it out. The moiré marks are set aside.
- Comparing (Before, After, Residual, the splits) works while a video plays, and a comparison's
  parts move to a new frame together.
- Filters: each row has an arrow that opens or closes its settings, and several can be open; a
  slider in an open row changes that filter without changing what the picture shows. Filters
  whose settings are only sliders and choices have them all in their row, with no settings bar.
- Noise2Void, training on several frames: the live result follows the frame on screen.
- Text in saved and copied pictures (scale bars, labels, measurements) is drawn smoothly in the
  window's font, not in blocky pixel letters.
- The FFT's profile bands are marked on the FFT: circles for the |g| band, lines through the
  centre for the angle band.
- The histograms show the response curve (black to white, bent by gamma); right-click for
  Counts or Cumulative.
- Zoomed out, each screen pixel is the average of the image area it covers: a noisy residual at
  Fit no longer shows a checkerboard.
- A saved .hspy file keeps the dwell time, detector, magnification and date and time acquired
  where Info and HyperSpy read them; Info showed them missing before.
- Swap is a double arrow on the strip beside the FFT, in place of the Swap buttons in the panes'
  corners.
- Blend's, Mask's and Patch-PCA's rows name the filter they read.
- Image › Tick all shown (Ctrl+A) ticks every file the browser shows, so a metadata filter (one
  pixel size, say) and Batch apply the filters to all of them.
- 4D-STEM: BF and HAADF are the detectors placed when a file opens; the Detectors menu lists the
  ready-made ones first and the hand-drawn shapes under Custom.
- Display: Linear and Log buttons for images; Auto only sets black and white.
- The start screen: the logo, the name and Open folder in the middle of the window.
- Undo and Redo buttons at the right end of the menu bar.
- Selecting or adding a filter shows After (Crop and Rotate: Split image).
- Patch-PCA on a series: All N, beside Run in its row, runs it on every frame (it was only in the
  settings bar).
- A Noise2Void filter runs as soon as it is added, as other filters do, and on a series every
  frame is done in the background: no Run button.
- Info: the date is labelled Acquired.
- Spectrum images on screen: Velox EELS and EDS, and DM EELS spectrum images (dual EELS as its
  two files). The spectrum beside the image: point or drag on the image for a position's or a
  rectangle's spectrum, drag an energy window on the spectrum for its image, live. PCA and NMF,
  on the whole image or a rectangle and all energies or the energy window, with each component's
  map and spectrum (and PCA's scree plot), and the data rebuilt from a chosen number.
- Mask's Apply to, Blend's With and Patch-PCA's Patches from stay on the filter they name when
  filters are moved or switched off; they no longer slide to another level of the stack.
- Crop, Bin and Rotate filters (Filters › Size). Filters above them work on the smaller or turned
  image; the view, scale bar, FFT, measuring and saving use the result's own size and pixel size.
- 4D-STEM:
  - Ready-made BF, ABF, ADF and HAADF detectors on the bright disc, set by the convergence angle,
    with their ranges in mrad.
  - Radial and angle profiles of the pattern shown (Profiles, at the pattern's top right), in mrad
    once the convergence angle is known, with Save CSV.
  - The pattern is measured in pixels until the convergence angle is known (from the microscope's
    file, or typed in the Detectors or Phase menu).
- Tick files with T or Ctrl+click; a ✓ switch shows only the ticked files.
- File › Batch: the filters on every ticked file, each result saved in a folder. Each file's
  image is the one with the same name as the image shown (HAADF, say), else its first.
- Noise2Void over many images: Train on the ticked files together (one model from all of them);
  Apply to ticked, which puts the model in the filter stack and opens Batch; and Each on its own,
  which trains on each ticked file, or each frame of a series, by itself and saves each result,
  with the time it should take shown first, progress, Cancel and a summary.
- File › Export video: a series as an MP4 (H.264), a looping GIF or numbered PNG frames, as on
  screen, with filters or the original: a range of frames, every n-th, the speed, scale bar and
  frame time. An MP4 plays in any player, browser or slide show, has a CRF slider from more detail
  to a smaller file, and is about half the size of a GIF of noisy data.
- File › Export figure: the image at a chosen width, with a scale bar of a chosen length, a colour
  bar and a panel letter, as PNG or TIFF, or copied.
- Copy image (right-click the image): the image alone with its scale bar, for a slide.
- Copied and exported pictures draw the FFT region, rulers, spot marks and measurements as the
  screen does: the same words (0.277 nm · 32°, not 0.277 nm, 32 deg), a measurement's label in
  white, and a circle's centre marked.
- NumPy `.npy` files: images, videos and 4D-STEM scans, of every integer and float type, either
  byte order, C or Fortran order. A 3-D array is read as a video, a spectrum image (a series of
  energy slices for now) or a 4D-STEM scan from its shape; when more than one is likely, the
  channel list switches between them.
- Open file offers MIB and HDF5 files too.
- Display: an Auto button (0.1 % saturated at each end) that switches between linear and log.
- With Remember on, each folder keeps its colour map, contrast, gamma and log scale.
- The browser sorts by time (oldest first) by default, or by name, or newest first.
- Strain (GPA): strains and hydrostatic in iceburn, rotation in watermelon, centred on zero; the
  image's own colour map is left alone.
- Saved files record the program, version and build that made them.
- The program is called Fast STEM Browser (`fast_stem_browser`). Its settings and thumbnails move
  to a folder of that name the first time it runs; nothing is lost.
- An icon, in the taskbar, the window and on the Mac.
- Linux: a `.deb` package that installs for everyone, with a menu entry.
- Help › About: the version, the build it was made from, and the licences.
- Help › Copy diagnostics: details of the computer and the program, to paste into a bug report.
- If the program stops because of an error, a message says what failed, with the details on the
  clipboard.
- `--help` and `--version`. The test options are only in a build for developers.
- Fixed: a PNG, a video or a Batch picture saved while the display was on a log scale came out on
  a linear one, and Strain's strains and rotation in the image's colour map instead of their own.
- Fixed: the FFT peak mask's apertures, the FFT filter's mask and rings, and Strain (GPA)'s
  reference area were missing from copied and exported pictures.
- Fixed: Despike's picture updated only once the Threshold slider was let go, on most drags. It
  now follows the slider.
- Fixed: Patch-PCA's component map could keep its old colours when zoomed out after the colour map
  changed.
- Fixed: the folder chosen in Batch, or in Noise2Void's Each on its own, could appear only once
  the mouse moved.
