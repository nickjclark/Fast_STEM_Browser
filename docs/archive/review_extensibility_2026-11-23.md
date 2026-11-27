# Code review: making the viewer simple to extend

Snapshot reviewed: commit `9f544f9`. Read-only: nothing in the project was changed.

**Progress (2026-11-24, agreed by Nick):** steps 2 to 6, 8 and 9 of section 8 are done, each
checked with the tests, the scripted window checks and a screenshot compared before and after.
Step 6 was already in place. Step 1 (`crates/engine/tests/filter_check.rs`) found that non-local
means and local entropy declared a reach while measuring the whole input (noise level, grey-level
range), so a region worked out alone came out different; both now declare none. Where things now
live: `docs/code_map.md`. Step 7: image panes get their GPU drawing place by name (`PaneSlots` in
`app/src/pane.rs`), and the log-polar view is told its split side. Steps 10 and 11: every menu
command and shortcut is in `app/src/commands.rs`; menus, keys and the shortcuts window read it,
and a command that can't run is greyed out. Section 8 is done up to the redesign. Line numbers below are from the snapshot and
no longer match.

## 1. The short version

The foundations are good. The image-processing code knows nothing about the window, a simple filter
is already cheap to add, and saving is cleanly separate. The cost sits in the window code (`app/`):

- **Nothing has one home.** A menu command lives in up to five places, an on-image tool in eight, and
  a new optional panel in seven.
- **Most expensive mistakes are silent.** The compiler doesn't catch them. A forgotten line gives a
  wrong preview, a stale FFT, a button that does nothing, or a setting that isn't remembered.
- **Drawing and logic are mixed.** Some program state is only updated while a particular panel is
  being drawn, so moving or hiding that panel can break something unrelated. This matters most for
  tomorrow's redesign.
- **Two tools are hard-wired into shared code.** Bragg and Patch-PCA are special cases inside the
  shared tool window and layer controls. That window is also the one shared frame Nick rejected.

### The five changes that would help most

| # | Change | When |
|---|---|---|
| 1 | **One layout file.** Every panel's position is one line in one function, and panels stop owning program state | **Before the redesign** |
| 2 | **One list of commands.** Menus, keys, toolbar and right-click all use it, with enable and disable rules in one place | **Before the redesign** |
| 3 | **Move test and benchmark code (958 lines) and the browser out of `main.rs` and `layers_ui.rs`**, changing no behaviour | **Before the redesign**, done first |
| 4 | **One place where on-image mouse tools plug in** | **Before the redesign**, and before any measuring tool is built |
| 5 | **Each tool's view is its own file and owns its screen**, with no shared frame, and the Bragg and PCA special cases move out of shared code | After the redesign, before the first specialised view |

### Three things that need attention now

1. **Crop, bin and rotate can't be ordinary layers today** (item 8 of the overnight plan). The layer
   code assumes every layer's output is the same size as its input. See section 5.4.
2. **Measuring (overnight item 6) is about to add the third on-image tool.** Change 4 is cheapest if
   done first. Otherwise each new tool adds to the hand-written chain inside the image drawing code.
3. **Change 1 touches the panel code**, and the overnight plan says to leave the arrangement of the
   panels alone. It moves no panel, but Nick should agree to it first.

### Limits of this review

Every claim was traced by reading the code. I built and ran nothing, so "what silently breaks" means
what the code would do, not something I watched happen. The sizes and counts were measured on the
snapshot. How anything looks is for Nick to judge.

## 2. What is already good, and should stay

| Strength | Where |
|---|---|
| The engine has no dependency on the window toolkit | `crates/engine/Cargo.toml` |
| Filters declare their settings and the controls are built from that | `crates/engine/src/layers/mod.rs:185`, `app/src/layers_ui.rs:1026` |
| One line registers a filter | `crates/engine/src/layers/mod.rs:382` |
| New filters are picked up by the menus and the scripted slider test | `app/src/tools.rs:107`, `app/src/layers_ui.rs:1304` |
| Plain, tested logic kept apart from drawing | `app/src/routing.rs`, `compare::layout` at `app/src/compare.rs:82` |
| Saved stacks store settings by name, not position | `crates/engine/src/layers/mod.rs:198` |
| `save_core` and `pca_core` are clean, separate libraries | `crates/save`, `crates/pca` |
| 168 test functions (counted, not run) | Across the workspace |

## 3. The real cost of each change today

"Places" means separate spots someone must edit. "After" assumes the changes in section 7.

| # | Task | Today | After | Worst silent failure today |
|---|---|---|---|---|
| 1 | Simple filter, two sliders | 2 places, 2 files | 1 new file, 2 lines | Preview differs from the final result |
| 2 | Filter with own plot and view | 8 to 12 places, 3 to 7 files | 2 new files, 4 lines | Forced into the shared window |
| 3 | Mouse tool on the image | 8 places, 3 files (11 in 5 with the FFT) | 1 new file, 5 lines | Image pans during the tool's drag |
| 4a | New FFT window type | 1 file | 1 file | None: this is already good |
| 4b | New FFT display option | 5 places, 3 files | 3 places, 2 files | Ignored in log-polar |
| 4c | New FFT calculation option | 6 places, 2 files | 3 places, 2 files | **Old FFT shown as if new** |
| 5a | Comparison view from existing pictures | 5 places, 1 file | 1 table row | Unreachable if left out of `ALL` |
| 5b | Comparison with a new kind of picture | 19 places, 6 files | About 7 places, 4 files | No label, wrong colouring |
| 6 | Menu command with key and enable rule | 4 to 5 places, 2 to 3 files | 4 lines, 1 file, plus placing it | Enabled button that does nothing |
| 7a | Move Layers | 1 visible edit, 4 hidden dependencies | 1 line | **Results can stop updating** |
| 7b | New optional panel | 7 places, 3 files | 1 function, 3 lines | Visibility not remembered |
| 8 | New file format | 4 places, 3 files | 1 new file, 1 line | Opens, then fails on save |
| 9a | New saved setting | 2 to 4 places, 2 files | 1 line | Not remembered, with no error |
| 9b | New export type | 11 places, 3 to 4 files | 3 to 4 places | Wrong options offered |
| 10 | Background job with progress and cancel | About 9 places, 2 to 3 files | 3 to 4 lines | Result waits for a mouse move |

## 4. The ten traces

### 4.1 A simple filter with two sliders

**Edit:** add a struct and `impl Filter` in `crates/engine/src/layers/filters.rs` (the Gaussian at
lines 62-89 is the pattern), and one line in `Registry::builtin` (`layers/mod.rs:384-399`).

**Easy to forget, and nothing warns you:**

- **Dividing lengths by `cx.step`** (`filters.rs:87`). Without it, the reduced preview differs from
  the full result.
- **A correct `reach`** (`engine.rs:670-686`). If too small, the cropped preview is wrong near its edges.
- **`main_settings`.** Its default is empty (`mod.rs:314`), so an opened row shows no sliders.
- **`output_is_other_quantity`** (`mod.rs:319`, used at `layers_ui.rs:267`). Without it, Before and
  After share a contrast that doesn't suit them.
- **Settings are numbered by position.** 84 lines in `filters.rs` use forms like `v[0]`. Reordering
  the list changes their meaning, and asking for the wrong type returns 0 with no error (`mod.rs:134-139`).
- **A new group name** adds a whole new menu to the tools bar (`tools.rs:107`), and a long name needs
  a line in `short_group` (`tools.rs:14`).

### 4.2 A filter with its own plot and its own view

There is no entry point for a custom view. Bragg shows what it takes today:

| What | Where |
|---|---|
| Filter and registry | `filters.rs:372-435`, `mod.rs:391` |
| Hard-coded id check | `tool_window.rs:414` |
| Its state inside the shared window | `tool_window.rs:192-196` |
| Its background job | `tool_window.rs:438-443`, `548-584` |
| A flag passed through the canvas | `tool_window.rs:448`, `723` |
| Its drawing and clicks, inside the shared canvas | `tool_window.rs:775-849` |
| Its list in the shared settings column | `tool_window.rs:462`, `870-896` |

A new kind of plot also needs `tool_data.rs` and `tool_plots.rs`. The only built-in interactive plot
is a frequency response (`layers_ui.rs:943`). Marks on the main image need `main_view.rs:172-174`.

**The result is still inside one fixed frame:** six tabs and a 280-point settings column
(`tool_window.rs:53`, `:23`). `docs/interface_design.md:10` and `:77` rule that out.

**Patch-PCA assumptions would hit Noise2Void:**

- A click on a scree plot or tile writes to **setting number 4 of whichever filter is open**
  (`layers_ui.rs:1262`, `tool_window.rs:713`).
- `SlowReport` is PCA-shaped: scree, components, peaks (`mod.rs:241-252`).
- The peaks overlay and status badge only look at the **first** slow layer (`layers_ui.rs:491`, `:542`).
- A test requires the list of slow filters to be exactly `["patch_pca"]` (`crates/engine/tests/layers.rs:585`).

### 4.3 A mouse tool on the image (an angle measurement)

| # | Edit | Where |
|---|---|---|
| 1 | Declare the module | `main.rs:14-31` |
| 2 | Add a field to `App` | `main.rs:223-339` |
| 3 | Initialise it (`App` has no default) | `main.rs:399-488` |
| 4 | Add to the hand-written mouse priority | `main_view.rs:104-106` |
| 5 | Draw it | `main_view.rs:175-176` |
| 6 | Add to the right-click menu | `main_view.rs:190-195` |
| 7 | Add a toolbar toggle | `tools.rs:40-45` |
| 8 | Make Esc cancel it | `main.rs:945-947` |
| 9-11 | If it also works on the FFT: both click handlers and the menu | `fft_pane.rs:387`, `polar_view.rs:227`, `fft_pane.rs:468` |

**Silent failures:** leave out step 4 and the image pans while the tool drags. Forget that the same
code draws the small pane and both halves of a split, and per-pane caches go wrong: rulers keep a
fixed two-entry cache for this (`marks.rs:44`).

### 4.4 A new FFT display option

- **A new window type is already cheap:** the `Window` enum in `fft_view.rs:34-45`, and the menu
  lists it by itself (`fft_pane.rs:476`).
- **A new look** needs `display.rs:43`, `:75`, `fft_pane.rs:423-433`, the **copy** of that colouring
  at `polar_view.rs:254-262`, and the menu at `fft_pane.rs:529`. Miss the copy and log-polar ignores it.
- **A new calculation option** needs a field (`fft_pane.rs:72`), start-up (`:104`), `Request`
  (`fft_view.rs:150`), the request (`fft_pane.rs:273`), the menu, and the **cache key at
  `fft_pane.rs:270`**. Forget the key and the viewer keeps showing the old FFT with no error.

### 4.5 A new comparison view

**From existing pictures:** five places in `compare.rs` (lines 17, 27, 30, 40, 88). The compiler
insists on the three `match` blocks but not on `ALL`, so a view left out is simply unreachable. The bar has a fixed
300-point width (`tools.rs:23`), so a sixth button may not fit.

**With a new kind of picture**, 14 more places:

- `compare.rs:59`, `:71`, `:206`, `:213`, `:249` (the last relies on array position)
- `engine.rs:80`, `:719-739`
- `layers_ui.rs:273`
- `main_view.rs:33-37` (has a catch-all, so the compiler won't flag a missing label), `:140`
- `fft_pane.rs:199-205`, `:276-285`, `:423`
- `tools.rs:144`

### 4.6 A new menu command with enable and disable

| Part | Where |
|---|---|
| The button and its action | Inside the 120-line `menu_bar`, `main.rs:1062-1181` |
| Shortcut shown in the label, typed by hand | `main.rs:1067`, `:1093`, `:1111` |
| The key itself | `main.rs:960-965` or `nav.rs:403-433` |
| The shortcuts window, typed by hand | `main.rs:1508-1523` |
| A toolbar copy, if any | `tools.rs:34-45` |

- **There is no enable logic.** `open_save` quietly returns when it can't run (`save_ui.rs:184-187`),
  so the menu item looks available and does nothing.
- **Copies have already drifted.** The Grid/List item in the menu (`main.rs:1123-1125`) doesn't
  scroll to the selection, but the same button in the browser does (`main.rs:1197-1200`). The two
  filter menus treat unavailable filters differently: one hides them (`tools.rs:125`), one greys them
  out (`layers_ui.rs:928`).

### 4.7 Moving a panel, or adding one

Moving Layers looks like one edit at `tools.rs:238-243`, since `layers_section` already takes any
`ui`. These hidden dependencies come with it:

1. **Layers must be drawn every frame.** The "slider is being dragged" flag is only cleared while
   drawing it (`layers_ui.rs:831`). If it is hidden while the tool window is dragging a slider
   (`tool_window.rs:486`), the flag stays on. Slow layers then never start (`layers_ui.rs:746`) and
   video runs stay stopped (`layers_ui.rs:762`). **This is the main trap for the redesign.**
2. **Its accent line is drawn 4 points outside its own area**, relying on the parent's margin
   (`layers_ui.rs:839`, `tools.rs:238`).
3. **The order of drawing matters.**
   - The first image drawn drives read-ahead and timing (`main_view.rs:151-153`, `view.rs:698`, `:733`).
   - The right column is drawn before the main area (`main.rs:1600-1601`).
   - The status bar shows the hover value from the previous frame, because the reset comes after it
     (`main.rs:1588`, `:1596`).
4. **Image panes are numbered by hand:** 0 and 1 in the main area, 2 in the small pane
   (`main_view.rs:27-32`, `fft_pane.rs:571`). Two panes sharing a number would overwrite each other's
   drawing values (`view.rs:745`). In log-polar, the number also doubles as the split side
   (`polar_view.rs:235`). Only two pan-and-zoom states exist, picked by a true/false argument
   (`main_view.rs:100`).

The browser has the same pattern: `visible` and `cols` are only updated while it is drawn
(`main.rs:1255`, `:1367`), but key handling and thumbnail scheduling read them (`main.rs:949`, `:866-884`).

**Adding an optional panel:** its panel code, a call in `ui()` (`main.rs:1587-1604`), a field
(`:300`), start-up (`:457`), a View menu entry (`:1130`), and saved-setting read and write
(`prefs.rs:229-231`, `:267-269`).

The layout itself is spread over `main.rs:1587-1604`, `tools.rs:228-245` and `main_view.rs:19-42`.

### 4.8 A new file format

Four places: `reader.rs:180-185`, `reader.rs:188-194`, `export.rs:183-190`, and the file dialog at
`nav.rs:470`.

- **`export.rs:189` treats anything that isn't DM as EMD**, so a new format opens and displays, then
  fails on save.
- A format with an unusual storage layout needs new arms in `reader.rs:525`, `:554`, `:611` and `:684`.
  Decoding into memory avoids this: the `mem` route already exists (`reader.rs:327-329`).
- The browser's short error labels depend on the wording of error messages (`main.rs:1049-1058`).

### 4.9 A new saved setting, and a new export type

**Saved setting:** a read at `prefs.rs:215-240` and a write at `prefs.rs:258-273`, using the same key
typed twice, plus the field and start-up value if it is new. Forget the write and it silently resets
at each start. Forget the read and it's saved but ignored.

**Export type, 11 places:**

- `save_ui.rs`: the `Kind` enum and its three lookups (`:30-58`), extension to kind (`:113-117`),
  kind to format (`:302-306`), and options by type (`:446-488`)
- `main.rs:1097-1104`: the menu
- `export.rs`: a second, parallel `Format` enum (`:22`), the "is a picture" rule (`:681`), and the
  writer (`:762`)

### 4.10 A new background job with progress and cancel

There is no shared way to do this. Each job hand-writes a thread, channel, repaint call and polling:

- Separate polling patterns at `tool_window.rs:494-509`, `:550-561`, `:592-617` and `save_ui.rs:347-358`, `:359-393`
- Three ways to cancel: `Stop` (`layers/mod.rs:98`), a bare flag (`export.rs:678`), and `Job` (`crates/save/src/job.rs:32`)
- Three ways to report progress: a number from 0 to 1000 (`layers/mod.rs:232`), a locked pair (`export.rs:144`), and a callback (`job.rs:34`)

A new job needs a field, start-up, the thread, a poll, a call in `ui()`, progress UI, a cancel
button, exit handling (`main.rs:1548`) and the scripted "settled" check (`main.rs:1666`). Forget the
repaint call and the result only appears when the mouse next moves.

## 5. The choke points

### 5.1 Size and responsibility

| Item | Measured | Problem |
|---|---|---|
| `App` | **88 fields** (`main.rs:223-339`) | Any feature can change any of them |
| `impl App` | **18 blocks in 13 files** | "Which code changes this field?" means searching everywhere |
| `LayerPanel` | **44 fields** (`layers_ui.rs:82-145`) | Selection, results, video, slow jobs and test state together |
| `self.layers.` | **349 uses in 10 files** | No boundary around the layers |
| `main.rs` | **2,121 lines** | Arguments, state, loading, playback, keys, menus, browser, screenshots, benchmark |
| `layers_ui.rs` | **1,944 lines** | Results, engine sync, video, controls, plots, three test scripts |
| `filters.rs` | **1,548 lines, 16 filters** | Any filter edit opens all of them |
| `Filter` trait | **21 methods** (6 required) | Five are about the tool window |

**Longest functions, not counting test scripts:** `layer_controls` 177 lines, `layers_step` 155,
`poll_background` 153, `tool_canvas` 145, `grid_view` 137, `image_in` 135, `layer_rows` 134,
`save_windows` 125, `menu_bar` 120.

### 5.2 Hard-coded ids and settings by index

| What | Where |
|---|---|
| `filter.id() == "bragg"` | `tool_window.rs:414` |
| `f.id() == "sobel"`, only to place a test marker | `tools.rs:112` |
| PCA's setting number used in shared code | `layers_ui.rs:1262`, `tool_window.rs:684`, `:713` |
| Bragg's setting numbers imported into the window | `tool_window.rs:11`, `:37-38` |
| Colour map as a bare number ("0 grey, 1 inferno, 2 viridis") | `export.rs:39`, `:776` |
| Sides by position | `compare.rs:216-218`, `:249` |

**Colour maps** currently exist three times: `crates/engine/src/lib.rs:13`, `crates/save/src/render.rs:13`,
and the new `crates/colormaps`, which nothing uses yet. Overnight item 1 is the moment to finish this.
Until it does, `export.rs:776` turns any map beyond the third into Viridis.

### 5.3 State kept in step by hand, and duplicated logic

**Kept in step by hand:**

- `dirty = true` is set by hand in **10 places** outside the test scripts. Miss one and the image doesn't update.
- Result state: `full`, `full_stats`, `pending`, `offered`, `preview`, `waiting_full` (`layers_ui.rs:100-105`, `:117`).
- Slow-layer state: `slow_want`, `slow_issued`, `slow_frame`, `whole` (`layers_ui.rs:134-139`).
- The source and its "stale" flag (`layers_ui.rs:98`, `:130`).

**Duplicated:**

| Logic | Copies |
|---|---|
| Building a result image | `layers_ui.rs:627-643`, `compare.rs:276-292` |
| Placing a preview over the image | `layers_ui.rs:362-377`, `compare.rs:179-194` |
| Reading a value and pixels from a result | `layers_ui.rs:387-421`, `compare.rs:150-174` |
| Building `ImageInfo` | `layers_ui.rs:654`, `:1798`, `save_ui.rs:212` |
| FFT colouring | `fft_pane.rs:423-433`, `polar_view.rs:254-262` |
| Pan and zoom | `pane.rs:58`, `fft_pane.rs:382-403`, `polar_view.rs`, `tool_window.rs:736-754` |
| Grid and list scroll and click handling | `main.rs:1264-1280` and `:1392-1408`, `:1366-1384` and `:1472-1490` |
| Filter menus | `tools.rs:105-135`, `layers_ui.rs:914-939` |
| Size text | `main.rs:1038`, `save_ui.rs:173` |

### 5.4 What crosses crate boundaries, and one blocked feature

- **Window ideas in the engine:** `has_window`, `opens_window`, `details_tab` and `fft_overlay`
  (`mod.rs:331-347`).
- **The window reaches into filter internals:** `tool_window.rs:11-13`, `layers_ui.rs:12`.
- **File-format parsing inside the export code:** `export.rs:181-355`.
- **Confusing name:** the folder is `crates/engine`, but the crate is `browse_core`.

**Blocked: layers that change the image size.** Crop, bin and non-square rotate can't work as filters:

- The engine forces each output to the input's size (`engine.rs:638`, `:812`, `video.rs:439`).
- `Plane::new` panics if the length differs (`mod.rs:35`), which ends that thread: the layer and video
  workers don't catch that.
- The display, comparison and save code take the size from the original image (`layers_ui.rs:389`,
  `:625`, `compare.rs:151`, `export.rs:495`).

**Recommendation:** treat these as a **geometry step applied to the image before the layer stack**,
not as filters. The stack, previews and comparisons then just see a differently sized image. Saving
must record it and adjust calibration. Nick should decide this before item 8 is built.

### 5.5 Test code tangled into the app

**958 of the 4,065 lines in `main.rs` and `layers_ui.rs` (24%)** are test and benchmark code:

- `main.rs:1630-1998`
- `layers_ui.rs:1275-1523`, `:1563-1584`, `:1599-1790`, `:1801-1926`

Hooks also run through normal code: `main.rs:1276`, `:1371`, `:1404`, `:1477`, `:1620`, and 15 places
that record control positions.

### 5.6 Finding where a thing lives

| You'd look in | What's really there |
|---|---|
| `tools.rs` | The tools bar, the Display menu, the **right column** and the swap logic |
| `main_view.rs` | The main area, the **status line**, video controls and info panels |
| `main.rs` | The **file browser's** grid and list |
| `view.rs` | GPU drawing, while `ViewMode`, `ViewHint`, `FftView` and `PolarView` are all something else |
| "tool" | Means the tools bar, the tool window, or a filter, depending on the file |

## 6. Target structure

The aim is that a person or agent can guess the file from the feature's name.

```
app/src/
  main.rs            start-up only
  app.rs             struct App and the order of work in each frame
  layout.rs          WHERE EVERYTHING GOES
  commands.rs        every action: name, key, when available, what it does
  job.rs             background job helper

  browser/           grid, list, navigation
  image/             the image pane and pan/zoom
  overlays/          mod.rs (the plug-in point), rulers, region, angle...
  fft/               FFT pane, log-polar
  layers/            panel state, rows, controls, plots
  compare.rs

  views/             mod.rs (names them), then ONE FILE PER TOOL VIEW
  widgets/           optional parts a view MAY use: chart, table, histogram

  save_ui.rs  prefs.rs  display.rs  style.rs  gpu.rs (now view.rs)
  dev/               benchmarks, scripted tests, screenshots

crates/engine/src/
  formats/           mod.rs (table), emd.rs, dm.rs
  layers/filters/    mod.rs (the registry), one file per filter
```

**Rules that keep it simple:**

1. **Panel contents never create their own panel.** They draw into the `ui` they are given.
2. **Drawing doesn't own program state.** Anything that must happen every frame happens in `app.rs`.
3. **Plain `match` tables rather than plug-in systems.** The compiler then lists what is missing.
4. **No plug-in system, docking framework, message bus or generic panel trait.** Nothing here needs one.
5. **Tools aren't given a frame.** A view gets the screen and can use shared widgets if it wants to.

`experiments/layout/DESIGN.md:147-166` proposes that every feature registers panels, view tools and
forms automatically. **I recommend keeping that idea for commands, filters and formats only.** A panel
or view registry would push tools towards the shared template Nick has ruled out.

## 7. The changes

Effort: **S** under an hour, **M** an afternoon, **L** a day or more.

### Before the redesign

#### C1. A check on every filter (S, no risk)

One test walks the registry and checks: unique ids, main settings in range, `show_if` pointing at a
real choice, defaults within limits, the output the right size, and `reach` honest on a small image.

- **Fixes:** the silent mistakes in 4.1.
- **Before:** a wrong declaration shows up as odd behaviour. **After:** `cargo test` names the filter.

#### C2. Move test code to `app/src/dev/` (S to M, low risk)

Move only. Leave the command-line options working, because `scripts/check_save.py` uses them. A
`dev-tools` build option can come later.

- **Fixes:** 958 lines of noise in the two files everyone edits.

#### C3. Move the browser out of `main.rs` (M, low risk)

Move `grid_view`, `list_view`, `side_bar` and their helpers to `browser/`, and argument parsing to
`args.rs`. Keep them as `impl App` for now. **Don't regroup the 88 fields yet.** That is a large
change with no benefit tomorrow, and fields are better grouped as each area is next worked on.

#### C4. One layout file (M, low to medium risk) — needs Nick's agreement

Panel contents stop creating panels, and `layout.rs` holds them all:

```rust
/// Where everything goes. To move something, move its line. egui places panels from the outside
/// in, so the central panel must come last.
pub(crate) fn layout(&mut self, ui: &mut egui::Ui) {
    egui::Panel::top("menu").show(ui, |ui| self.menu_contents(ui));
    egui::Panel::bottom("status").show(ui, |ui| self.status_contents(ui));
    egui::Panel::left("browser").resizable(true).show(ui, |ui| self.browser_contents(ui));
    egui::Panel::top("tools").show(ui, |ui| self.tools_contents(ui));
    egui::Panel::right("right").resizable(true).show(ui, |ui| {
        egui::Panel::top("small pane").resizable(true).show(ui, |ui| self.small_pane(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            self.layers_section(ui);
            self.info_panels(ui);
        });
    });
    egui::CentralPanel::default().show(ui, |ui| self.main_contents(ui));
}
```

(A sketch: the real one keeps today's sizes, frames and colours.)

Three small fixes go with it:

- **Clear the "dragging" flag with the other per-frame resets** at `main.rs:1596-1598`, instead of
  inside `layers_section`. **Not at the top of the frame:** `layers_step` at `main.rs:1583` needs last
  frame's value.
- **Hand out GPU pane numbers automatically** each frame, and stop using that number as the split side.
- **Make the accent line independent of the parent's margin.**

**Before:** moving Layers has four hidden dependencies. **After:** move one line.

**Check:** `cargo test`, then `--screenshot` before and after at the same window size, then Nick looks at it.

#### C5. One list of commands (M, low risk)

```rust
pub enum Command { OpenFolder, Save, ExportTiff, CopyImage, Fit, ActualPixels, ToggleRegion, SwapViews /* ... */ }

/// Every keyboard shortcut. The key handler and the shortcuts window both read this.
const SHORTCUTS: &[(Command, Modifiers, Key, &str)] = &[
    (Command::Save, Modifiers::COMMAND, Key::S, "Ctrl+S"),
];

impl Command {
    fn label(self) -> &'static str { /* one match */ }
}
impl App {
    fn can(&self, c: Command) -> bool { /* one match, no catch-all */ }
    fn run(&mut self, c: Command, ctx: &egui::Context) { /* one match */ }
    /// A menu item: its label, shortcut and greyed-out state all come from the command.
    fn item(&mut self, ui: &mut egui::Ui, c: Command) { /* ... */ }
}
```

The menus remain plain, hand-arranged code: `self.item(ui, Command::Save);`. Arrow keys stay in
`routing.rs`, since they depend on where you are.

- **Before:** 4 to 5 places, and enabled buttons that do nothing. **After:** 4 lines in one file, and the compiler asks for the missing ones.
- For the redesign, moving a button becomes moving one line, with its behaviour unchanged.

#### C6. One plug-in point for on-image tools (S, low risk)

No trait is needed, just one short file:

```rust
/// Which tool gets the mouse first. To add a tool, add it to each list.
fn overlay_input(&mut self, pane: &PaneCx) -> bool {
    self.drag_rulers(pane) || self.drag_region(pane)
}
fn overlay_draw(&mut self, ui: &egui::Ui, pane: &PaneCx) {
    self.draw_region(ui, pane);
    self.draw_rulers(ui, pane);
}
fn overlay_menu(&mut self, ui: &mut egui::Ui, pane: &PaneCx) { /* each tool's right-click entries */ }
fn overlay_cancel(&mut self) -> bool { /* Esc: true if a tool used it */ false }
```

`PaneCx` bundles what each call now passes separately: the response, pan and zoom, rectangle, image
size, calibration, and which pane or side this is.

- **Before:** 8 places in 3 files. **After:** one new file and one line in each list.
- **Do this before overnight item 6** (measuring) and item 7 (lattice fitting).

### After the redesign

#### C7. Tool views with no shared frame (M, medium risk)

**Do this before the first specialised view.**

```rust
pub enum ToolView {
    Bragg(bragg::BraggView),
    Pca(pca::PcaView),
}

impl ToolView {
    /// Which filters have their own view.
    pub fn for_filter(id: &str) -> Option<ToolView> { /* one match */ }

    /// The tool has the screen below the menu. Returns false when it wants to close.
    pub fn show(&mut self, app: &mut App, ui: &mut egui::Ui) -> bool {
        match self {
            ToolView::Bragg(v) => v.show(app, ui),
            ToolView::Pca(v) => v.show(app, ui),
        }
    }
}
```

In `layout()`, after the menu and status line:

```rust
if let Some(mut view) = self.tool_view.take() {
    if view.show(self, ui) { self.tool_view = Some(view); }
    return;
}
```

**This imposes nothing on the tool.** It doesn't set panes, tabs, sizes, where settings go, or how you
leave. If a tool should also replace the menu or status line, move those three lines up. Shared parts
such as charts live in `widgets/` and are optional.

Bragg and PCA move out of the shared window one at a time. The existing window stays, marked set
aside, until the last tool has left it.

- **Before:** 8 to 12 places, inside a fixed frame. **After:** one view file and two lines.
- A test checks that every id in `for_filter` exists in the registry.

#### C8. Slow layers no longer assume PCA (S to M, low risk) — before Noise2Void

Remove the fixed "setting 4" writes (`layers_ui.rs:1262`, `tool_window.rs:713`) by having the report
say which setting a click changes. Loop over all slow layers at `layers_ui.rs:491` and `:542`.

#### C9. A small background job helper (S to M, low risk) — before Noise2Void

```rust
let job = Job::start(ctx, "lattice fit", |cx| fit(&image, cx));   // cx: progress and stop
if let Some(result) = job.poll() { /* use it */ }
job.fraction();
job.cancel();                                                      // dropping it also cancels
```

About 50 lines, reusing `Stop` and `background_priority`. Move jobs over as they're next touched.
A full thread runtime (item D3 of the earlier review) is a separate performance question.

#### C10. Filters one per file, with named settings (M, low risk)

Move each filter to `layers/filters/<name>.rs`. Use named numbers, as Bragg and PCA already do:

```rust
const SIGMA: usize = 0;
```

Convert filters as they're next edited. Typed settings structs would add a lot of code for little gain.

#### C11. Shared FFT options (S, low risk)

One `FftOptions` struct that derives `Hash` and goes whole into the request and cache key, so **a new
option can't leave a stale FFT on screen**. One shared `fft_colouring` function for both FFT displays.

#### C12. A file format table (M, low to medium risk)

```rust
pub struct FileType {
    pub name: &'static str,
    pub extensions: &'static [&'static str],
    pub open: fn(&Path, usize) -> Result<Image, String>,
    pub source_info: fn(&Path, usize) -> Result<SourceInfo, String>,
}
pub const FILE_TYPES: &[FileType] = &[emd::TYPE, dm::TYPE];
```

The browser, dialog, reader and save code all read this table. This is D5 of the earlier review and
overnight item 5. Spectrum images (item 12) should get their own route rather than being forced into `Image`.

#### C13. One description per export type (S to M, low risk) — before overnight item 11

Join `save_ui::Kind` and `export::Format`, with one function giving title, extension, file-dialog
label and which options apply.

#### C14. Saved settings in one struct (S to M, low risk)

One `#[derive(Serialize, Deserialize)] #[serde(default)]` struct, so a new setting is one line. **It
must keep today's key names** (`side_bar`, `subfolders`, `image_details`, `speed_figures`), or people's
saved settings are lost. Add a test that saves and reloads it.

#### C15. Remaining tidying (S each, low risk)

- A comparison table, so a view from existing pictures is one row (`compare.rs`)
- One shared result type for `LayerPanel` and `Compare`
- `ImageInfo::from(&Loaded)` in one place
- A single helper for editing a layer that sets `dirty`
- Move format parsing out of `export.rs`
- Rename the crate `browse_core` to `engine`, last, as it touches many lines

### Deliberately not recommended

- Regrouping all 88 `App` fields in one go
- A plug-in system or scripting layer
- A docking library, unless Nick wants users to drag panels around
- A generic panel, tool or command trait
- Forms that generate whole tool views
- A shared frame, tab set or template of any kind for tool views

## 8. Migration, one commit at a time

Each step leaves the app working. **Move-only steps should wait until no other agent is editing the
same files**, because moved code conflicts badly with work in progress.

**Standard check (T):** `cargo test --workspace`, with `CARGO_TARGET_DIR` outside Dropbox.
**Window check (W):** T, plus `--bench-layers` and `--screenshot` on a test file.
**Save check:** `scripts/check_save.py`.

| Step | Commit | Check | When |
|---|---|---|---|
| 1 | C1: the filter check test | T | Before |
| 2 | C2: move screenshots and benchmark from `main.rs` to `dev/` | W | Before |
| 3 | C2: move the three scripted tests from `layers_ui.rs` to `dev/` | W, `--bench-video`, `--bench-pca` | Before |
| 4 | C3: move argument parsing to `args.rs` | T, start with options | Before |
| 5 | C3: move the browser to `browser/` | W | Before |
| 6 | C4: clear the dragging flag with the per-frame resets | W | Before |
| 7 | C4: automatic GPU pane numbers | W, split views by hand | Before |
| 8 | C4: `layout.rs`, panel contents separated | W, compare screenshots, **Nick looks** | Before |
| 9 | C6: `overlays/`, moving rulers and region | T, `--bench-layers`, drag both by hand | Before measuring |
| 10 | C5: `commands.rs` with File and Edit | W, save check | Before |
| 11 | C5: View, Image, the tools bar and right-click menus | W | Before, or straight after |
| | **Nick's panel redesign** | | |
| 12 | C11: FFT options and shared colouring | T, FFT by hand | After |
| 13 | C13: export description | Save check | Before item 11 |
| 14 | C7: `views/` entry point, with no tool moved yet | W | Before first view |
| 15 | C7: move Bragg's view | T (Bragg tests), Nick tries it | With its design |
| 16 | C8: remove PCA assumptions | T, `--bench-pca` | Before Noise2Void |
| 17 | C7: move PCA's view | `--bench-pca`, Nick tries it | With its design |
| 18 | C9: `Job`, first used by one tool-window job | T, by hand | Before Noise2Void |
| 19 | C12: file format table, EMD then DM | T, save check on both | Any time |
| 20 | C14: saved settings struct | T, plus the new reload test | Any time |
| 21 | C10: filters to their own files, a few per commit | T, `filter_numerics` | As touched |
| 22 | C15: remaining tidying | T | As touched |

**If time is short before the redesign:** steps 2, 3, 6 and 8 give most of the benefit. Step 6 alone
removes the most dangerous trap and is a few lines.

## 9. Draft: how to add a feature

*What the guide would say once the changes are in.*

### Find the right place

| I want to add... | Do this |
|---|---|
| **A filter** | Copy a small file in `crates/engine/src/layers/filters/`. Add its `mod` line and one line in `Registry::builtin`. Run `cargo test` |
| **A menu item, key or button** | Add it to `app/src/commands.rs`, then place it with `self.item(ui, Command::X)` |
| **A tool used on the image** | Add a file in `app/src/overlays/`, and one line in each list in `overlays/mod.rs` |
| **A tool's own view** | Add a file in `app/src/views/`, and its line in `views/mod.rs`. Design it with Nick first |
| **A panel, or move one** | Edit `app/src/layout.rs` |
| **A comparison view** | Add a row to the table in `app/src/compare.rs` |
| **An FFT option** | Add a field to `FftOptions` |
| **A file format** | Add a file in `crates/engine/src/formats/`, and one line in `FILE_TYPES` |
| **An export type** | Add a description and a writer in the export code |
| **A remembered setting** | Add one line to the saved-settings struct |
| **Slow work** | Use `Job::start`. Never block the window |

### Writing a filter

- Lengths in pixels must be divided by `cx.step`, or the preview won't match the result.
- `reach` is how far a pixel's result can depend on its neighbours. If unsure, return `None`.
- Name your settings: `const SIGMA: usize = 0;`.
- Renaming a setting's label changes its name in saved files.
- If the output is a different quantity (edges, entropy), say so in `output_is_other_quantity`.

### Rules

1. **Panel contents never create panels or decide where they go.**
2. **Don't update program state only while something is being drawn.** Panels can be hidden or moved.
3. **Tools have no shared frame.** A view decides everything about its own screen. `widgets/` is there
   to use if it helps, never required.
4. **Never check a filter's id in shared code.** Give the tool its own view or overlay.
5. **Every saved or exported result must match what the settings say.** Add a test when it's about numbers.
6. **Nothing is written to disk unless the user turned that on.**
7. **Only Nick can judge how it looks.** Ask him for a screenshot.
8. Update `docs/`. Mark options that were dropped as "set aside", with the reason.

## 10. Decisions for Nick

1. **May the panel code be restructured before the redesign** (step 8)? It moves nothing on screen,
   and the redesign becomes much cheaper. The overnight plan currently says to leave the panels alone.
2. **Should crop, bin and rotate be a geometry step before the layers,** as recommended, rather than
   layers in the stack?
3. **Should a tool's view keep the menu bar and status line,** or can some tools take the whole
   window? The sketch keeps them, and changing it is a three-line move.
