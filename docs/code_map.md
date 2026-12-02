# Where things are in the code

## The window (`app/src/`)

One folder per panel: `browse/` (the file browser and the Info section), `picture/` (the image
area, the FFT pane and the Display section), `filters/`, `tools/` (the tools bar and the tools used
with the mouse), `out/` (saving and exporting), `fourd/`, `spectrum/` and `n2v/`. The files at the
top are the window itself and what several panels share; `dev/` is the dev build's checks.

| To change... | Look in |
|---|---|
| **Where a panel goes, its size, or whether it can be resized or folded** | `layout.rs`: one line or block per panel |
| The order of work in each frame | `main.rs`, the `ui` function |
| What is taken from the background each frame: folder listings, thumbnails and their textures, the image to show, the timing of a switch | `main.rs`, `poll_background`: one line per step |
| The menu bar's contents | `main.rs`, `menu_bar`: one line per item |
| **A menu command or keyboard shortcut** | `commands.rs`: add it to `Command`, and the compiler asks for its label, when it can run and what it does. Shortcuts are in `SHORTCUTS` |
| The tools bar | `tools/mod.rs`, `tools_bar` |
| The status line and the main image area | `picture/main_view.rs`, `status_bar` and `main_area` |
| An image in its pane, step by step: what stands in for an image not read yet, this version's size with its pan and zoom, the pointer, which pixels to draw, the picture, the value under the pointer, the note about a frame not on screen yet, the right-click menu | `picture/main_view.rs`, `image_in`: one line per step |
| The 4D and spectrum views' frame in the main area: which one is on (`side_view`), the view's pane beside the image, each pane's buttons, the work going on, the components' strip (`side_by_side`) | `picture/side_view.rs`; each view's own panes and buttons in `fourd/` and `spectrum/mod.rs` |
| Components drawn the same way everywhere: the scree plot (Patch-PCA, spectra) and the strip of components to pick from (4D, spectra) | `components.rs` |
| The file browser (`Browser`): the folder open, which files are listed and in what order, the selection, scrolling, the thumbnails and which ones are asked for | `browse/mod.rs` |
| The browser's folder bar, grid and list | `browse/browser.rs`; going to folders, Back and Forward in `browse/nav.rs` |
| What the rest of the window does when the browser selects a file, opens a folder or has nothing selected | `main.rs`, `browser_events`: one line per event. The events are `Event` in `browse/mod.rs` |
| The browser's metadata filter | `browse/meta_filter.rs` |
| The 64 px tiles drawn while the browser is flung | `browse/atlas.rs` |
| The right column's sections, their headers, the FFT's drag handle, and the strips along the window's edges | `column.rs` |
| The Info section, and reading facts from files in the background (one opening of each file, `fsb_engine::metadata::about`) | `browse/info.rs` |
| The FFT pane, and the log-polar view | `picture/fft_pane.rs`, `picture/polar_view.rs` |
| The strip of radial and angle profiles under the FFT and under a 4D pattern (`strip_parts`, `strip_input`, `strip_draw`) | `picture/polar_view.rs` |
| The filters panel: its state (`LayerPanel`), the selection, what the picture shows of the list and the contrast it takes | `filters/mod.rs` and the rest of `filters/` |
| The filters panel once a frame: following the image on screen, sending changes to the engine, slow filters and a video's background run, taking in results (`layers_step`) | `filters/step.rs` |
| What the filters panel does with a result: a video's frames (`finished_frames`, `video_badge`), a comparison on a video from its background run (what the run keeps besides the final image, `pair_asks`; a frame's versions taken together, `update_pair`), the notes beside the frame counter and a comparison, a result handed over (`take`) | `filters/results.rs` |
| The Filters section of the right column, and adding filters (`layers_section`, `add_layer`, `use_model_filter`, `add_layer_above`, the Filters menu's `filter_list`) | `filters/section.rs` |
| What the filters panel keeps: one graph for each file (a `Recipe`: the file's box, and each channel's filters as a line of boxes from that channel's output). A channel's rows read from it box by box along the route back from the channel's end, each with where its "With" wire comes from (`rows`, `row`, `Row`), and as layers for undo, Keep filters and a saved list (`as_layers`); each change to a list made to the graph (`add_row`, `insert_row`, `remove_row`, `move_row`, `switch_row`, `set_params`, `set_param`, `clear_rows`, `replace_list`), and a "With" set by moving its wire (`with_choices`, `set_with`); a channel's number to its key in the graph (`channel_out`); the graph and output a save of a channel works on (`for_saving`); where along a channel's list its result and a comparison's two sides are asked for (`points`) | `filters/recipes.rs` |
| What the filters panel asks of the engine, and what it reads back. The request is the file's own graph, the file, and one picture: the end of the channel's list and, with a comparison, its two points and their difference (`Asking`, made again only when the recipe or the image changes; the graph is copied only when the recipe changes). The file as the engine reads it: the channel and frame on screen handed over, anything else read from the file (`on_screen`, through the engine's `OnDisk`). The engine's results read into what the panel takes (`arrived`, `Arrived`): the list's result with its size, the part it covers, its statistics, each row's error or note, and a comparison's versions. A row's input and output for its tools, and the radial FFT of its input for its plot (`layer_planes`, `profile_for`) | `filters/asking.rs` |
| Filters › Keep filters when changing image | `filters/follow.rs` |
| A selected filter's own views (Patch-PCA's Peaks, Components and Component maps; Bragg's Outputs; Strain's Maps) | `filters/layer_views.rs` |
| The window's own code for particular filters (Bragg's apertures and list, Strain's spots and reference area, the view Noise2Void is added from): one entry each, written in the filter's own file, with what it does on the FFT of its input (`fft_input`, `fft_marks`) | `filters/filter_ui.rs` |
| Placing spots on the FFT of a filter's input, shared by Bragg and Strain: the FFT for snapping (`SnapMap`), a click snapped to its spot, a hexagon from one spot and a lattice from two | `filters/fft_spots.rs` |
| Bragg apertures on the FFT, and their list in the settings bar | `filters/bragg_ui.rs` |
| Strain (GPA)'s two spots on the FFT, its tools and Fit in the settings bar, and its reference area, drawn on the image | `filters/gpa_ui.rs` |
| What a selected layer adds outside its settings: the mask on the FFT, what a tool measured in the settings bar | `filters/layer_tools.rs`, plots in `filters/tool_plots.rs` |
| The settings bar under the main view and which filters have it (`wants_bar`), the rows open in the list (`OpenRows`), and an open row's settings | `filters/rows.rs` (`settings_bar`, `open_row`); the settings themselves are drawn by `layer_controls` in `filters/settings.rs`, with a slow filter's Run, progress and scree plot (`slow_controls`) |
| The control for each kind of setting: a number (`num_control`), a number or Auto (`auto_control`), options (`choice_control`, `flags_control`), a typed number (`typed_control`), what a "With" reads (`level_control`), channel weights (`weights_control`), two lengths on one slider (`range_control`), a filter's plot (`response_plot`). Each is given the setting, its value and the image's facts, not the window, and returns what was done to it (`Touched`) | `filters/controls.rs`; what the window adds to them in `setting_control` and `slider_drawn` in `filters/settings.rs` |
| The stack as nodes (Filters panel, Nodes) | `filters/nodes.rs` (`layer_nodes`, `wires`) |
| The picture's own state: pan and zoom, colour, the panes and what each drew, the frame of a series and playing it, and what it shows (`Picture`, the `pic` field of `App`) | `picture/panel.rs` |
| What the picture shows: outputs of the file's graph with each one's size and pixel size, and points carried between them (`Shows`, which the Filters panel makes in `LayerPanel::shows` and hands the picture each frame) | `picture/compare.rs`; made from what is asked of the engine in `filters/asking.rs` |
| Comparison views (Before, After, Residual, splits): the two outputs compared (`Probe`, from the selection's levels in `probe_for_level` and `LayerPanel::wanted_probe`), each version taken from what the engine showed (`Came`, `Compare::take`) and shown with the others once all are on the GPU (`land_ready`), or on a video from its background run (`FramePair`); the frame they are all of (`shown_frame`) | `picture/compare.rs`; `Picture::cmp` |
| A new image pane | Ask `self.pic.slots.slot("its name")` for its GPU drawing place (`picture/pane.rs`); never pick a number |
| **A tool used with the mouse on the image or the FFT** | `tools/overlays.rs`: one line in each list it needs. A tool gives what it draws as a list of marks, which the list paints. Rulers and spot marks are in `tools/marks.rs`, the FFT region in `tools/region.rs` |
| Rectangles, circles and polygons for every region tool (measuring, the FFT region), Bragg's apertures, boxes and polygons, and Strain's reference area | `tools/overlays/shapes.rs` |
| What a tool draws over an image or an FFT, as a list of marks (`Mark`, `Marks`): one painter for the screen, `paint_on_screen`, and one for copied and exported pictures, `paint_on_canvas` in `out/pane_export.rs`. A tool gives its marks from a function (`bragg_marks`, `gpa_marks`, `fft_mask_marks`, `gpa_reference_marks`, `region_marks`, `ruler_marks`, `spot_marks`, `measure_marks`), which the picture's panel asks too. Each mark is kept, so it is in pictures, or for the screen only (handles, a shape being drawn). Measuring works its shapes out on screen from one another, so its marks are in screen points, and a picture asks for them as a pane of its own size (`shot_marks`) | `tools/overlays/scene.rs` |
| Measuring and its panel under the image, Set scale | `tools/measure_ui.rs` |
| Round numbers and their labels on a plot's axes (a tool's charts, the line profile, the 4D pattern's profiles) | `axis.rs` |
| Undo and Redo, each image its own history | `history.rs` |
| Tables saved as CSV | `out/csv_out.rs` |
| Arrow keys | `routing.rs`, which decides what each arrow does where |
| Colour, gamma and limits, and the Display section | `picture/display.rs`, colour map picker in `picture/cmap_picker.rs`; the limits and scale an image or an FFT is drawn with, for the screen, saving and export alike (`image_limits`, `fft_limits`), in `out/pane_export.rs` |
| The GPU image view and its shader | `picture/view.rs`; the shader and its numbers in `picture/view/shader.rs`, which `draw_speed` builds too |
| Colours, spacing and fonts | `style.rs` |
| Saving and exporting | `out/save_ui.rs` (and the formats an image is saved in, `Kind`, which Batch uses too), `out/pane_export.rs`; File › Export video in `out/video_out.rs`, File › Export figure in `out/figure.rs` |
| What the windows that work in the background share: the system's file dialogs (`ask`, `ask_then`) and the progress bar with Cancel (`progress_row`) | `jobs.rs` |
| Remembered settings and the Settings window | `prefs.rs` |
| The layers kept with the remembered settings | `filters/saved.rs` |
| Command-line options | `args.rs`; the dev build's test options in `dev/args.rs` |
| Help › About, Help › Copy diagnostics, and the message when the program stops on an error | `about.rs` |
| The program's name and the name of its settings folder | `identity.rs` |
| Scripted checks, benchmark and screenshots | `dev/`, with the checks that read a part's own state beside it: `filters/scripts.rs`, `tools/measure_ui/scripts.rs`, `out/save_ui/scripts.rs`, `fourd/bench.rs`. Built only with the `dev` feature (CONTRIBUTING.md, "The dev build"), and nothing there runs unless its option is given. The window reaches them through the hooks in `dev/mod.rs` (the `dev` field of `App`, `dev_frame_start` and `dev_frame_end` in `ui`); `dev/off.rs` stands in without the feature. The moments from a slider to the screen (T0 to T5) are noted by `dev/trace.rs`, from one line each in `filters/step.rs`, `filters/results.rs`, `picture/view.rs` and `picture/fft_pane.rs`; the places of controls by `dev/places.rs`, through `LayerPanel::note_rect` |

**Rules:**
- A panel's drawing function draws into the space it is given. It never creates a panel:
  that is `layout.rs`'s job.
- Don't update program state only while something is being drawn, because panels can be hidden
  or moved. Per-frame resets are in `start_drawing_images` in `main.rs`.
- The browser reads nothing of the window's. What it needs (the palette, the egui context, the
  dev build's hooks) is handed to its functions, and what it wants done elsewhere (show a file,
  drop the image) it returns as events, which `browser_events` in `main.rs` does in order. The
  window reads the selection through `sel_entry`.
- Tools have no shared frame. Each tool's own view is designed for that tool.
- Never check a filter's id in shared code. What differs between filters is a `Filter` method in
  the engine (the view a layer opens on, links between layers, carrying to another image), or
  window code in the filter's own file with an entry in `filters/filter_ui.rs`.
- Don't copy a frame of a series on the window's thread: hand it on as `Plane::frame_of`.
- A value is turned into a colour by `fsb_engine::Look` (or the shader), never by sums written
  where the picture is made: then every picture matches the screen.
- Work the window waits for runs as a `Task` (`engine/src/task.rs`), and a file dialog through
  `jobs::ask`, so the window is woken when the answer comes. Threads that serve many requests
  (folder listing, remembered settings, the clipboard) keep their own.
- Keep a picture or result made from something under that thing's number (`fsb_engine::ResultId`,
  given when it is made) or, for a colour map, under which map it is: never under a memory
  address, which a new result can take over from a freed one. Comparing two things that are both
  still alive (`Arc::ptr_eq`), or with a `Weak` (which keeps its address from being reused), is fine.

## The engine (`crates/`)

| To change... | Look in |
|---|---|
| How filters work together and with the window: the view a layer opens on (`OpensOn`), lattices offered and settings taken from other layers (`Offer`, `Link`, `links_due`), a filter's outputs (`Outputs`: Bragg's lattices, saved one file each by `outputs_of`; the FFT filter's Low, Band and High, which are not saved) and the settings an older saved list may lack at the end (`Filter::added_settings`) | `engine/src/layers/mod.rs`, as `Filter` methods with defaults |
| A filter | `engine/src/layers/filters.rs` (Patch-PCA in `layers/pca_layer.rs`, the FFT peak mask in `layers/bragg.rs`, Strain (GPA) in `layers/gpa.rs`, Wiener / ABSF's maths in `layers/spectral.rs`, Wiener (local)'s in `layers/dsp.rs`; rolling ball, CLAHE and non-local means in `layers/restore.rs`), registered in `Registry::builtin` in `layers/mod.rs`. Mains is `layers/mains.rs`, scan lines `layers/scanline.rs`; what a filter hands its own view, `layers/tool_data.rs` |
| Work on a background thread that the window polls each frame, with Stop and progress (`Task`); used for the window's background work and file dialogs. What long work checks to know it is no longer wanted (`Stop`, also named in `layers`) | `engine/src/task.rs` |
| Fourier transforms: the plans, made once for each length and shared (`real_plan`, `complex_plan`), the 2-D transforms of a real image (`rfft2`, `rfft2_padded`, `irfft2`) and of a complex one (`fft2`, `fft2_by_columns`), and how many threads they use (at most 8, one pool for the window's work and one for background work: `FFT_THREADS`, `on_fft_threads`) | `engine/src/fft.rs` |
| Memory checks; thread priority | `engine/src/lib.rs` (`memory_room`, `background_priority`) |
| Running the filter stack in the background | The graph's work (`graph/eval/`, below): the window asks for outputs of the file's own graph (`app/src/filters/asking.rs`). The tests and `layers_bench` that run a list of layers on one image ask through `engine/tests/list_engine/mod.rs`, which makes the list a line of boxes (the image's file, then a box for each layer) and hands back one result with an optional comparison. Those tests also have `run_list` (a list on one image, worked out at once) and `video_job`. The numbers a picture's contrast is set from (`display_stats`, `percentile`, `flat_top`) in `engine/src/contrast.rs`. Whole videos in `layers/video.rs`: a `VideoJob` is one output of a graph on each frame of the followed file, read through a `Files` that holds the frames the window has (`LayerPanel::video_job` in `asking.rs`); each frame is worked out on the video's own thread by `process_output`, which saving uses too. A run can keep other outputs of each frame besides (`Video::set_also`, read with `frame_with_also`): what a comparison shows, worked out with the frame's output. A run is known by `graph::output_content` of its output (`Asking::whole`) |
| A graph of boxes joined by wires. What a wire carries and what is known of it beforehand (`Data`, `Image`, `Shape`) | `engine/src/graph/data.rs` |
| What is asked of a graph and what comes back: the pictures on screen and what each shows (`Request`, `Picture`, `Asked`), and each thing ready to show or why it isn't there (`Results`, `Shown`, `Absent`, `BoxState`) | `engine/src/graph/ask.rs` |
| Working out a graph in the background (`graph::Engine`): the walk back from each thing asked for through the results kept (`Walk`), how a result is named (`Names`), the limit on results kept, a quick result first (a reduced copy, or the part on screen) then full size, boxes that run only on Run, a box that fails passing its input on, progress, and a newer request stopping older work. Frames: a box that picks frames is not run, its output is the frame it picks under that frame's name (`Frames::Picked`); a box that works on a whole series is given each image as its frames, each worked out when the box asks, from any thread (`Feeder`), and every frame it makes in one run is kept under one name, a frame of it being a part of that. One output worked out now on the caller's thread by the same walk, for saving and for a video's frames (`work_out`, `Kept`). Boxes that run in the background are not run yet, nor is a box that works on a whole series and runs on Run, in the background | `engine/src/graph/eval/`: the engine and `work_out` in `mod.rs`, a request and how results are named in `req.rs`, what is kept in `store.rs`, the walk in `walk.rs`, the background threads, quick and full results and runs on Run in `work.rs`; tests in `graph/eval_tests.rs` |
| What a box is: its inputs and outputs by name, its settings, how it is run (`BoxDef`, `Job`); every kind of box (`Boxes`); a filter as a box, with no change to the filter (`FilterBox`) | `engine/src/graph/def.rs` |
| The graph itself: adding boxes and wires, which are refused for a wrong kind, a loop, or a box that isn't there (`Graph::connect`, `Refused`); a list of layers as a line of boxes and back (`add_chain`, `route`), moving and inserting rows; sizes, how many frames, and points through it (`shapes`, `map_point`); a graph with what is looked at in it, its copy, fingerprint and fitting to the next file (`Recipe`), and the number every change to it replaces, so that what was read from it is known to stand (`Recipe::stamp`); the edits a canvas makes (`Graph::can_connect` and `Refused::reason`, `disconnect_from`, `put_on`, `readers`, `end_from`, `tidy`, `broken`; `Recipe::arrange` for places and sizes, which leaves the stamp alone, `settle_ends`, `is_graph`); how it learns of files (`Files`), and the keys of a file's channels from their names (`channel_keys`) | `engine/src/graph/graph.rs`; tests in `graph/tests.rs` |
| A Filters list in a graph: its line of boxes as a list of layers, each "With" as the level its wire comes from (`Graph::list`; `Graph::add_chain` makes boxes of such a list), a graph of one file and a list (`Graph::of_list`), a filter's second input (`second_in`) and its wire to a level named by number (`wire_level`), and a row leaving by the output its settings choose (`leave_by_choice`, `set_row`), shared by the Filters panel and Save | `engine/src/graph/list.rs` |
| Boxes that are not filters, which join or compare what is wired into them: Maths (A and B, with Add, Subtract, Multiply or Divide) and Mix (any number of images, each with a weight, Invert and a Low and High, brought to a range or added as they are; the old Channel mix filter is `channel_mix`, and `mix` still reads as its name in saved lists and file records, `OLD_NAMES`) | `engine/src/graph/boxes.rs`; registered after the filters in `Boxes::builtin`; tests in the file and in `graph/eval_tests.rs` |
| Files read from disk by their paths (`OnDisk`): what the caller holds handed over (the frame on screen, a save's frames, an image made in the viewer), a file's outputs as the caller says they are, a pixel size set by hand, frames read ahead in batches for a save; channel keys for a file (`keys_for`) | `engine/src/graph/disk.rs` |
| The image a filter works on (`Plane`): its pixels (`PlaneData`) are a buffer of their own or one frame of a series where it lies, never copied on the window's thread. A cache keyed on an image keeps `PlaneData::downgrade`, which tells frames of one series apart | `engine/src/layers/mod.rs` |
| Filters that change the size (Crop, Bin, Rotate) | `engine/src/layers/geometry.rs` (`Filter::output_info`, `Filter::map_point`); every output's size and pixel size from the graph (`Graph::shapes`) and points carried between two outputs (`Graph::map_point`) in `engine/src/graph/graph.rs`; an image's own size and pixel size on `graph::Image::info`, which the window reads into `Arrived::info` (`app/src/filters/asking.rs`); tests in `engine/tests/sizes.rs`. In the window: each pane's size and pixel size (`frame_info`) and a split's right half following the left (`split_view`) in `app/src/picture/panel.rs` and `Shows` in `picture/compare.rs`, what a crop keeps drawn on its input (`kept_outline`) in `app/src/filters/mod.rs`; Crop's rectangle drawn with the mouse in `filters/crop_ui.rs` |
| The FFT shown beside the image | `engine/src/layers/fft_view.rs` |
| Patch-PCA's peak search and automatic peak distance | `engine/src/columns.rs` |
| **A new file format** | `engine/src/formats.rs`: one entry in `FORMATS` (its extensions, how to open it, its metadata reader, 4D or spectrum images, what a save carries); see CONTRIBUTING.md, "Adding a file format" |
| Reading files | `engine/src/reader.rs` (EMD via hdf5-pure in streaming mode, DM3/DM4 via openreadout-em, series, compressed files, the cache-bypass test switch); HyperSpy in `reader/hspy.rs`; NumPy `.npy` in `reader/npy.rs` (how a 3-D array is read, guessed from its shape: `readings`); TIFF in `reader/tif.rs` (the `tiff` crate decodes, except pixels of 1 to 15 bits, which are unpacked there; Velox's XML is read with roxmltree) |
| Velox metadata (EMD and TIFF): reading its JSON, the display labels, the "number or text" helper, and the fields every reader takes from it (`Velox`) | `engine/src/reader/velox.rs` |
| Thumbnails and their cache; the thumbnail queue | `engine/src/thumb.rs`; `sched.rs` |
| Full images, read-ahead, shrunk copies | `engine/src/loader.rs` |
| Listing folders, online-only files, folder watching | `engine/src/listing.rs` |
| Spectrum images: opening a file (`velox.rs`, Velox EELS; `eds.rs`, Velox EDS streams; `dm.rs`, DM), where a cube's numbers are (`store.rs`: in the file, in memory, as X-ray events, as components), sums and energy windows (`access.rs`), PCA and rebuilt cubes (`decompose.rs`), NMF through the 4D view's (`nmf.rs`) | `engine/src/spectrum/` |
| Measuring, lattice fitting, metadata | `engine/src/measure.rs`, `lattice.rs`, `metadata.rs` |
| 4D-STEM: reading MIB and HDF5 (file handles, a memory map for repeated passes), held data, virtual detectors, the summed patterns of a scan rectangle | `engine/src/fourd.rs` |
| 4D-STEM: centre of mass and DPC; the 4D filters; PCA and NMF; SSB; a pattern's radial and angle profiles | `engine/src/fourd/com.rs`; `prep.rs`; `reduce.rs`; `ssb.rs`; `profile.rs` |
| 4D-STEM at full size beside a binned copy: frames packed in memory (bit planes, zstd), read a frame at a time by every 4D tool; the binning that leaves them room | `engine/src/fourd/packed.rs`; `full.rs` (`Held::full`, `bin_with_full`) and `Cube::hold_keeping` in `fourd.rs`; PCA and NMF over them in `reduce.rs` (`mod frames`) |
| Large matrix products on the graphics card (4D PCA and NMF) | `gpu/` |
| 4D-STEM in the window: the image shown and what it follows (`fourd_step` in `fourd/mod.rs`); detector shapes, the ready-made BF, ABF, ADF and HAADF (`Preset`) and what a press grabs (`detectors.rs`); the pattern pane, its menu and its profiles (`pattern.rs`, `fourd_profiles`); picks on the scan image (`scan.rs`); the 4D menus (`menus.rs`); the work going on, the components' pictures, the panes' buttons (`bar.rs`); results made again at full size once still (`full.rs`, `full_result`) | `app/src/fourd/` |
| 4D-STEM's data apart from the window: reading the file, the held data in its versions (as read, after the 4D filters, rebuilt, full size), hot pixels, centring and binning, PCA, NMF, SSB and the probe guess, and which results go stale when the data changes. The window calls `Session::step` each frame; tested without a window | `engine/src/fourd/session.rs` |
| Noise2Void: the view (training, live image, presets, models, the buttons at its foot; Train on the ticked files, Apply to ticked) | `app/src/n2v/n2v_ui.rs` |
| Noise2Void: Each on its own, the window that trains on each ticked file (or each frame of a series) in turn and saves each result | `app/src/n2v/n2v_each.rs`; the work itself in `engine/src/n2v/queue.rs` |
| Spectrum images in the window: the image shown (`spectrum_step`), the spectrum pane and its energy window (`spectrum_plot`), picks on the image, the components' pictures, the panes' buttons and the menus | `app/src/spectrum/mod.rs` |
| Spectrum images' data apart from the window: the file's list, the cube read and the one rebuilt from components, summed spectra, the energy table, the energy window's image, PCA and NMF, and which results go stale. The window calls `Session::step` each frame; tested without a window | `engine/src/spectrum/session.rs` |
| Noise2Void: the add-on in the window (download, install, remove) | `app/src/n2v/n2v_addon_ui.rs` |
| Noise2Void: settings and presets, the client that runs the trainer (and checks its protocol), the filter, the queue over many files and the frames read from a ticked set (`queue.rs`), the add-on's download | `engine/src/n2v/` (`mod.rs`, `client.rs`, `filter.rs`, `queue.rs`, `addon.rs`); a stand-in trainer for tests in `stand_in.rs`, used by `engine/tests/n2v.rs` and the app's tests; the add-on in `engine/tests/n2v_addon.rs` |
| File › Batch: the filters on every ticked file, each given a graph of its own with the shown channel's filters carried to it (`carried_to`, `line_on`); its per-file save of a graph's output, which Noise2Void's Each on its own uses too (`save_file`) | `app/src/out/batch.rs` |
| Noise2Void: the trainer program (libtorch), outside the workspace | `crates/n2v_train/` |
| PCA; how many cores a product of a given size gets (`par_for`, `thin_q`, `tsqr`, used by the 4D PCA and NMF too) | `pca/`; `pca/src/par.rs` |
| Apple's Accelerate for the big matrix products on a Mac (Patch-PCA, spectrum-image PCA, 4D PCA and NMF on the processor); faer elsewhere | `pca/src/decomp.rs` (`use_accel`, `mod accelerate`, used by `engine/src/fourd/reduce.rs` too) |
| Saving files | `save/`, and `engine/src/export.rs`: a save is of one output of a graph (`Capture`, `Request`: the graph, the output, the files and the file followed; the original is the file's channel itself), worked out frame by frame through `process_output`, its size from `Graph::shapes`; the files it reads (`held_files`); one save per Bragg output, each with the row's hidden Output set to it (`each_output`); the record of filters written into the file, from the list ending at the output (`recipe_of`), and read back as layers, with settings stored by an earlier version made into what they mean now (`layers_of_recipe`, `Filter::upgrade`; Bragg's in `bragg::upgrade`; Strain's spots from a lattice in the list, `gpa::spots_from_old_lattice`, also used for the list remembered between sessions in `app/src/filters/saved.rs`) |
| A scale bar's round length and its label, for the screen and every picture | `save/src/render.rs` (`round_length`, `length_label`); `nice_scalebar` in `engine/src/lib.rs` gives both |
| Text in pictures (scale bars, labels, measurements), smooth, from the window's font | `save/src/text.rs` (`draw`, `measure`); the old bitmap font, set aside, is `save/src/font.rs` |
| A series as a video: the frames drawn as on screen and handed to a `Sink` per format (GIF, MP4, PNG frames), the GIF writer and its palette | `engine/src/export/series.rs`, `save/src/video.rs`; tests in `engine/tests/video_export.rs` |
| MP4 (the `mp4` feature): RGB to YUV, x264 through a small C file, and the MP4 itself with its index first; finding and linking x264 | `save/src/mp4.rs`, `save/src/x264_shim.c`, `save/build.rs`; tests in `save/tests/mp4.rs` |
| Colour maps: one table that the screen, PNG files and the clipboard all read, written by `scripts/make_colormaps.py` from the installed `cmasher` and `matplotlib`. A map's position is its permanent number, so new maps only go at the end | `colormaps/` |
| How a value becomes a colour (`Look`: the map, the limits, gamma, and plain, log or about zero): on the graphics card for the image views, and the same sums on the processor for saved PNGs, videos, the clipboard and every picture the window makes itself (the 4D pattern, Noise2Void's live picture, component maps and pictures, Strain's maps) | The shader in `app/src/picture/view/shader.rs` and `colormaps/src/look.rs`, which must change together; `colormaps/tests/old_copies.rs` compares `Look` with the separate copies it replaced |
| Programs that check or time the engine on real files, with no window (each file's first lines say how to run it; `cargo run --release -p fsb_devtools --bin <name>`) | `devtools/src/bin/`: reading `info`, `all_tags`, `meta_scan`, `dm_stack_cal`, `read_speed_check`, `big_image_check` (a large image's open, read and thumbnails); filters `layers_bench`, `layers_dump`, `fft_edges`, `fft_speed`, `mains_eval`, `scanline_eval`; lattices `columns_check`, `lattice_check`, `lattice_search_check`, `gpa_check`; 4D `fourd_check`, `fourd_reduce_check`, `fourd_ui_costs`, `ssb_check`, `fourd_full_check`, `packed_check`; saving `export_check`; spectra `spectrum_check` (and `verify/engine/spectrum_check.py`, which compares its output with HyperSpy), `spectrum_files_check` (EDS and DM; `verify/engine/spectrum_files_check.py` compares with RosettaSciIO and HyperSpy); PCA `pca_tool`; saving `roundtrip`; the graphics card's products `gpu_speed` |
| Timing the window's drawing on the graphics card, and a filter on the card against the processor | `devtools/src/bin/`: `draw_speed`, `gpu_compare` |
| Tests | Each crate's `tests/`; checks against the Python app, HyperSpy and other readers in `verify/` at the top of the project (one line each in its README) and `n2v_train/check/` |

## Scripts (`scripts/`)

| Script | What it does |
|---|---|
| `build_share.ps1`, `build_mac.sh`, `build_linux.sh` | Builds to give to other people, with this computer's folder paths removed (see the build notes) |
| `make_deb.sh` | Makes the Linux package (`.deb`) from a Linux build |
| `make_icon.py` | Draws the icon in `assets/icon/` at every size, with the Windows and Mac icon files |
| `third_party.py` | Writes `THIRD_PARTY_NOTICES.md` with every Rust library's licence added |
| `make_colormaps.py` | Writes the colour map tables in `crates/colormaps/` |
| `make_test_files.py` | Writes synthetic Velox EMD files: very large images, multi-frame series |

The checks against the Python app, HyperSpy and other Python libraries are in `verify/`, with a
README saying what each compares and how to run it.
