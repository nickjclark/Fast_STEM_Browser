# Review of the window code (`app/src/`), 28 Nov 2026

Read-only. Nothing in the project was changed, nothing was built or run. Done at commit `4b25e49`.

**Scope:** every file in `app/src/` except `fourd_ui.rs` and `n2v_ui.rs`. Those two were only read
where code in scope calls into them.

**Already reported, so not repeated here:** `docs/archive/audit_2026-11-26.md`,
`docs/archive/audit_2026-11-23_app.md` and `TODO.md`. Section C lists which of the 26 Nov usability
items are still open.

**How sure each finding is:**
- **Traced:** the path was followed through the code from what the user does to what goes wrong.
- **Read:** from reading the code, but not every step was followed.
- **Possible:** plausible, not shown.

**Severity:** bug, speed, usability or tidy.

---

## A. Findings, most important first

### 1. With no image pane on screen, nothing reaches the graphics card: the FFT freezes and the window redraws non-stop

bug · Traced

**Where:**
- `view.rs:782-783`: `copy_read_ahead` runs only inside the paint of the "primary" picture.
- `main_view.rs:288-290`: only `image_in` ever marks a picture as primary.
- `fft_pane.rs:418-429` and `:462-479`: a new FFT, or log-polar picture, becomes `shown` only once
  `gpu.on_gpu(..)` is true. Until then the code calls `ctx.request_repaint()` every frame.
- `layers_ui.rs:979-992` (the final filter result) and `compare.rs:439-449` (comparison results)
  also wait for `on_gpu`.
- `main.rs:1182`: `self.pending` is cleared only by a draw of the file's own image.

**What happens:**
- Nothing is drawn as an image pane in these cases:
  - Swap puts the FFT in the main area, and the right column, or its IMAGE section, is folded.
  - The view is Split FFT and the column is folded.
  - The Noise2Void view is open and you move to another image.
  - Patch-PCA's Components view is open with the column folded (Read).
- Then nothing ever runs the GPU copy queue. Newly computed FFTs, filter results and comparison
  results sit in it for good.
- The FFT in the main area stays on the image before, captioned "out of date", and ignores clicks.
- Split FFT's After side stays on "Working…".
- `pending`, `layers.pending` and the FFT's "not on the card yet" path each ask for a repaint every
  frame. The window redraws at full rate while idle until the column is opened again.

"Swap, then fold the right column for a big FFT, then flick" is a natural thing to do.

**Fix:** run the read-ahead copy once per frame whatever is drawn. Two ways:
- make the first `Paint` of the frame primary, whatever it shows;
- or call it from an egui-wgpu callback that is always added.

Also drop `pending` when no image was drawn this frame.

### 2. Copy all panels says "Still working" for good when the right column or its FFT section is folded

bug · Traced

**Where:** `pane_export.rs:851-866`. `panel_of` looks the small pane up in `self.drawn`, finds
nothing, and returns `STILL_WORKING`.

**What happens:**
- With the column or its FFT section folded, Copy all panels always fails.
- A 4D file is always hit, because its column starts folded (`fourd_ui.rs:471-472`).
- Copy image was removed, so with the column folded there is no way at all to copy the picture.

**Fix:** copy only the panes that were drawn. Or say "Open the FFT pane to include it".

### 3. 4D: the Swap button sits on top of the scan pane's 1:1 button

bug · Read (the geometry was worked out)

**Where:**
- `main_view.rs:129`: `swap_button(ui, rect)` is called last, at `rect.right()-50 .. -6`,
  `top+5 .. +25`.
- `fourd_ui.rs:1729`: the scan pane's Fit and 1:1 are laid out right to left from
  `b.right()-6`, with `b.right() == rect.right()`.

**What happens:**
- "1:1" lies wholly under Swap, and the right edge of "Fit" partly under it.
- Swap is added later, so egui gives it the click. Clicking 1:1 on a 4D scan image swaps in the
  FFT instead.
- The 4D tools bar hides its own Fit and 1:1 (`tools.rs:39`), so those corner buttons are the only
  ones.

**Fix:** leave the Swap button out in the 4D layout, or move it.

### 4. Info and Display show the previous file while the next one loads, or when it can't be shown

bug · Traced

**Where:**
- `info.rs:205-213`: uses `self.shown` with no check that it is the selected file.
- `display.rs:361-364`: the same.
- The status line does check (`main_view.rs:397`).

**What happens:**
- Select an unreadable or online-only file, or one that is slow to read. Info goes on showing the
  last image's pixel size, image size and field of view, and its "Contents" with "(shown)". This
  lasts indefinitely for an unreadable file.
- The histogram in Display stays the old image's and can still be dragged.

**Fix:** filter `shown` by `sel_entry().key` and the channel. Otherwise show the tile's
`ThumbMeta`, or "Reading…".

### 5. Filters › Noise2Void, in the menu bar, adds a filter with no model instead of opening its view

bug · Traced

**Where:**
- `main.rs:1057-1064` and `layers_ui.rs:1092-1114`: `filter_list` calls `add_layer` for every
  filter.
- `tools.rs:205-213`: only the tools-bar group menus treat `noise2void` specially, as
  "Noise2Void…", which opens the view.

**What happens:**
- The menu bar, and the folded "Filters" menu on a narrow tools bar, add a bare Noise2Void row.
- It is slow, so it is started at once, and fails with "No model: train one or load one in the
  Noise2Void view".
- The manual says "Denoise › Noise2Void… opens its view".

**Fix:** handle `noise2void` in `filter_list` the way `filter_group` does.

### 6. A possible crash in `update_wanted` when the browser is folded

bug · Traced; unlikely

**Where:** `main.rs:871-872`: `rest.push(self.entry_at(b).unwrap().clone())`, with no check that
`b < n`.

**What happens:**
- `self.visible` is refreshed only while the browser is drawn.
- With the metadata filter on, a thumbnail that arrives and doesn't match calls
  `reorder_keeping_selection` (`main.rs:744`, `:757`). That shrinks `order`.
- If the browser is folded and was scrolled near the end, `visible.start - 1` can then be `>= n`,
  and the unwrap panics.

**Fix:** add `if b < n`, or reset `visible` in `reorder()`.

### 7. With the log-polar FFT in the main area, Fit and 1:1 act on the hidden image

bug · Traced

**Where:** `tools.rs:37-61` and `:136-151`; `measure_ui.rs:298-300`. `measure_on_fft()` is false
when the log-polar display is on.

**What happens:**
- With the log-polar FFT swapped into the main area, or in Split FFT, the tools bar's Fit and 1:1,
  and Image › Fit and Actual pixels, change `self.im`.
- But the image is in the small pane, which uses `im_small`. Nothing visible happens.
- Reset and Region also disappear from the tools bar.

**Fix:** send Fit and Reset to `fft.polar.reset_view()` there, or hide the buttons.

### 8. In Bragg's view, measuring can't be used on the image

usability · Traced

**Where:** `measure_ui.rs:298-300` and `:435-438`. In Bragg's layout the first part is
`Fft(Before)`.

**What happens:**
- With Bragg selected, `measure_on_fft()` is true:
  - the tools bar's Fit and 1:1 zoom the FFT;
  - Reset and Region show;
  - `measure_input` returns false for the image on the right.
- So Distance and Angle measure only on the FFT, where Bragg already takes the clicks first
  (`fft_pane.rs:510`).
- Line profile and the region tools do nothing on either pane.

**Fix:** check whether this is intended. If not, measure the image pane in Bragg's layout.

### 9. The colour-map list can stay "open" with nothing on screen, and then swallows the keys

bug · Read

**Where:**
- `column.rs:183`: `picker.end_frame` is called only inside `right_column`.
- `cmap_picker.rs:99-113`: `take_keys` removes ←→↑↓, PgUp, PgDn, Home, End, Enter and Esc while
  `open` is set.

**What happens:**
- If the right column folds without a click, `right_column` stops running and `end_frame` never
  closes the list. This happens:
  - when it is folded by dragging its edge;
  - when a 4D file arrives from the folder watcher, which sets `col.open = false`.
- Every arrow key, Esc and Enter is then eaten until the column is opened again.
- `disp.preview` also stays set, so the image keeps the map being tried, while saving uses the map
  actually chosen.

**Fix:** call `end_frame` once per frame in `ui()`, after the layout.

### 10. A filter's full-resolution result waits behind read-ahead copies

speed · Read

**Where:**
- `layers_ui.rs:990`: the result is queued with `self.gpu.offer(&l)`, at the back of the queue.
- Comparison results (`compare.rs:446`) and FFTs (`fft_pane.rs:320`) use `offer_first`.

**What happens:**
- The result isn't drawn until it is on the card, so it never takes the "someone is waiting" path.
- It is copied at read-ahead pace, 16 MB or 2 ms per frame, behind up to three neighbours' copies.
- At 4k that can delay the settled result after a slider is let go, or on arriving at an image, by
  some hundreds of ms.

**Fix:** use `offer_first`, and give it the larger budget of the image on screen.

### 11. The FFT is worked out for every image even when no pane shows it

speed · Traced

**Where:** `fft_pane.rs:279-286`. `fft_sources` wants the small pane's FFT whether or not the
column or its FFT section is open.

**What happens:**
- With the right column folded, each image change still runs the windowed, padded FFT on up to 8
  cores, and copies it to the card.
- This is the default state for 4D files, so every detector image gets an FFT that is never shown.
- Log-polar is the same, through `polar_step`.

**Fix:** ask only for the FFTs of panes that are drawn.

### 12. GPU textures stay held for drawing places that are no longer used

speed / memory · Read

**Where:**
- `view.rs:516-520`: `Resources.current[slot]` and `preview[slot]` are only replaced when that
  slot paints again.
- `pane.rs:127-134`: frees a slot's name but not its textures.

**What happens:**
- After a split, Bragg's three panes, or a 4D file, the "main right" and "main third" slots keep
  their result textures (64 MB each at 4k, 256 MB at 8k) and their preview textures (up to a full
  frame).
- They stay until another pane happens to reuse that slot. On an integrated or 2 GB card this adds
  to the out-of-memory pressure the viewer already works around.

**Fix:** pass the freed slot numbers to the GPU side, which drops `current[i]` and `preview[i]`.

### 13. Up to 1,200 full-size thumbnail textures are kept

speed / memory · Read

**Where:** `main.rs:67`, `:770-781`, `:878-885`.

**What happens:**
- Each one is RGBA at 256 × 256, so 256 KB. That is about 300 MB of graphics memory after
  scrolling through a large folder, besides the 64 MB atlas.
- This is a lot next to a 2 GB series on a weak card.

**Fix:** keep the grey copies, but drop the textures of tiles far off screen (well below 1,200).

### 14. A held arrow key starts full-resolution work, or a Patch-PCA run, on every repeat

speed · Read

**Where:**
- `layers_ui.rs:1593`: `nudge_setting` reports "released" for each press.
- `layers_ui.rs:893-906`: each release submits a settled request.
- `layers_ui.rs:926-933`: a slow layer runs again when its content key changes.

**What happens:**
- Holding ←/→ on a filter's main setting submits full-resolution work about 30 times a second.
- On Patch-PCA it restarts the run about 30 times a second. Dragging the slider avoids this, because
  `dragging_slider` holds back the settled work.
- The FFT also stops updating while any arrow key is down (`fft_pane.rs:360`).

**Fix:** treat a held key like a drag: previews while it is down, settled work when it is let go.

### 15. Peaks and Component maps redraw up to 200,000 dots every frame

speed · Read

**Where:** `layer_views.rs:22` (`MOST_DOTS`), `:134-147`, `:195-207`.

**What happens:**
- Zoomed out on a large image, each peak is two filled rectangles, re-tessellated every frame.
  That is up to 400,000 shapes.
- Panning and zooming will lag on big images, and the per-frame `inside` Vec is rebuilt each time.

**Fix:** a lower cap (about 20,000), or draw the dots into a texture once per change.

### 16. Pinch and Ctrl+wheel don't zoom the image or the FFT

usability · Traced

**Where:**
- `pane.rs:66-74`, `fft_pane.rs:523-531`, `polar_view.rs:191`: these read only
  `smooth_scroll_delta.y`.
- egui turns Ctrl/Cmd + wheel, and trackpad pinch, into `zoom_delta`
  (`egui-0.37.0/src/input_state/mod.rs:462`). Only the Noise2Void view reads it
  (`n2v_ui.rs:344`).

**What happens:**
- Pinch and Ctrl+wheel do nothing on the image, the FFT or the log-polar view.
- A two-finger horizontal swipe doesn't pan.
- egui's default `zoom_with_keyboard` makes Ctrl/Cmd + / − / 0 scale the whole interface. That is
  undocumented, and it also changes what 1:1 means.

On a Mac trackpad this will feel wrong.

**Fix:**
- Read `zoom_delta()` in `PanZoom::input`, the FFT and log-polar.
- Pan with `smooth_scroll_delta.x` on a trackpad, or Nick picks a convention.
- Decide about `zoom_with_keyboard`.

### 17. The window redraws continuously while any full-resolution filter computes

speed · Read

**Where:** `layers_ui.rs:532-534`. `needs_repaint` is true while `engine.progress()` is `Some`, which
is all through a full-resolution computation.

**What happens:** the work is off the window's thread, but the window redraws at the screen's full
rate only to move the Full resolution progress bar.

**Fix:** `request_repaint_after(100 ms)` while the bar is showing.

### 18. Removing the Noise2Void add-on freezes the window

speed · Traced

**Where:** `n2v_addon_ui.rs:166-168`. `stop_trainers()` and `addon::remove` run on the window's
thread.

**What happens:** `addon::remove` does `remove_dir_all` of up to 4.4 GB of libraries.

**Fix:** delete on a thread, with a "Removing…" state.

### 19. Commands use the previous file while the next one loads

bug, minor · Read

**Where:** `commands.rs:244-259` (`can`), `main.rs:978-983`.

**What happens:**
- `can(NextChannel)`, `video_frames()` and `next_channel()` use `self.shown` without checking it is
  the selected file.
- While a new or unreadable file is selected, Image › Next channel is enabled from the old file's
  channel count. It sets `self.channel` on the new file, which can then fail with "Can't show".
- Space and , . step the old series, unseen.

**Fix:** use the same key filter as `transport()`.

### 20. The copy of a frame past the card's limit is kept after leaving the video

tidy / memory · Traced

**Where:** `main_view.rs:364-366`.

**What happens:** `past_frame` (64 MB at 4k, 256 MB at 8k) is only ever replaced, never cleared.

**Fix:** clear it when the image changes.

### 21. Info's full view is blank for a file that records nothing

usability · Traced

**Where:** `info.rs:285-286`, an empty `else if tags.is_empty() {}` branch.

**What happens:** a TIFF with no metadata shows nothing under the facts: no search box and no line.
Rule 9 asks for one line.

**Fix:** a line such as "Nothing else recorded".

### 22. The manual no longer matches the code in two places

tidy · Read

- **The Filters section's timing line:**
  - `docs/viewer.md:546` says "The line under the settings shows how long the last preview and
    full result took".
  - The timing text has been removed; only the progress bar and Stop remain
    (`layers_ui.rs:1044-1052`).
- **A file that changes on disk:**
  - `docs/viewer.md:144` says "If the selected file changes on disk, it is read again. Its filters
    are not carried over."
  - The changed file gets a new key, and with Keep filters on (the default), `follow.arrive`
    copies the old key's layers to it (`layers_ui.rs:774`).
  - Its measurements and spot marks, which are kept by key, are lost.

### 23. The view bar can overlap the filter menus on a narrow window

usability · Possible

**Where:** `tools.rs:98-104`.

**What happens:** the views are centred in the space between the left and right groups, with
nothing that stops them running past it. On a narrow window, such as a laptop with both side panels
open, they can overlap the right-hand menus.

### 24. Wording that disagrees with itself

tidy · Traced

- **The FFT filter's mask switch:** "Show on FFT" in the row (`layers_ui.rs:1470`), but "Show the
  filter on the FFT" in the bar (`layer_tools.rs:235`).
- **Waiting text:** "Working…" (`fft_pane.rs:493`, `polar_view.rs:163`) against "Working out…"
  (`main_view.rs:292`).
- **Multiplication sign:**
  - "512 x 512 px" in `region.rs:213`, `fft_pane.rs:580`, `polar_view.rs:305` and
    `pane_export.rs:566`;
  - "2048 × 2048 px" on the status line, in Info and in the list.
- **Status line spacing:** a space before the comma, as in "0.120 nm , 0.340 nm"
  (`main_view.rs:405`).
- **Jargon:** "GPU refused part of the image" (`main_view.rs:414`) uses jargon and offers no
  action. A plainer version would be "The graphics card couldn't hold all of this image".
- **Leftover text:** "prototype" in a comment (`style.rs:6`), besides the window title, which is
  already known.

### 25. Platform notes

Possible

- **Linux, Wayland:** `arboard = "3"` has no `wayland-data-control` feature (`app/Cargo.toml`).
  Copy FFT and Copy all panels then depend on XWayland. Check on the Ubuntu PC under Wayland.
- **Laptops:** the graphics adapter is chosen with egui-wgpu's default `HighPerformance`
  preference. On hybrid-graphics laptops this wakes the separate graphics card for an image viewer.
  `--integrated` exists, but nothing in the window offers it.
- **Weak adapters:** egui-wgpu always requires a 2D texture limit of 8192
  (`egui-wgpu-0.37.0/src/setup.rs:272`). An adapter below that fails to start, and the release
  build exits silently (already known).

### 26. A note for when 26 Nov item 6 (Esc doing two things) is fixed

`measure_input` runs once for each main pane (`overlays.rs:43`). In Split image, a single Esc
would then drop a half-drawn polygon on the first half and put the tool away on the second.

Today this is hidden, because Esc also deselects the filter, which ends the split before the layout
runs.

### 27. Small per-frame costs, not listed before

speed, small · Read

- `layer_tools_step` runs every frame while a filter is selected (`layer_tools.rs:126-133` and
  `:201`). Each frame it:
  - clones the stack;
  - locks the engine's cache;
  - formats `format!("{:?}", o.vals)`, which includes every Bragg spot.
- `update_wanted` clones up to 3,000 `Arc`s into the scheduler on every frame in which the visible
  range changes, that is all through a fling (`main.rs:866-877`).
- `prefs_step` calls `build_stamp()`, a stat of the program file, every second while Remember is
  on (`saved.rs:17-21`, through `settings_json`).

---

## B. Checked and fine

- **GPU limits:**
  - The device asks for the adapter's real number of texture layers (`main.rs:1239-1246`).
  - Every texture is kept within the device's 8192 limit: overlays are filtered by `fits`
    (`main_view.rs:278`), processed frames are reduced (`layers_ui.rs:972`), FFT pictures are at
    most 2048, and the atlas is 4096.
  - An out-of-memory error goes through the error scope, with fewer frames kept
    (`view.rs:425-439`).
- **HiDPI:**
  - The uniforms work in physical pixels: `origin * ppp`, `pps = 1/(zoom*ppp)` (`pane.rs:94-95`).
  - 1:1 uses the current pixels-per-point.
  - The shader's footprint maths is consistent.
- **Mac shortcuts:** menu shortcuts use `Modifiers::COMMAND`, and `style::keys` writes them as a Mac
  does.
- **Text boxes:** text boxes keep their keys (`main.rs:907-914`, `commands.rs:320-324`). The path box
  is discarded on Esc, and Delete is ignored while typing.
- **Fast navigation:** the main image, the status line, the FFT sources, saving, the transport and
  the channel menu all check that `shown` is the selected file and channel. Info and Display, and
  the commands in finding 19, don't.
- **Arrival:** a new image clears `full`, `preview`, `pending` and the comparison before anything is
  drawn (`layers_ui.rs:795-804`). The filtered result of one image is never drawn on another.
- **Background work:** listing, info reads, saving, the clipboard and the dialogs are all off the
  window's thread. The only blocking calls are at exit (`save_ui.rs:154`, `prefs.rs:442-444`) and
  in finding 18.
- **Test switches:** the scripted and timing steps do nothing unless their option is given.

---

## C. The 26 Nov usability items (`docs/archive/audit_2026-11-26.md`, section 4), as they are now

**Main seven:**

| # | Item | Now |
|---|---|---|
| 1 | No undo | Still open: no undo anywhere |
| 2 | Right-click means different things | Still open |
| 3 | Changing image drops the selected filter and the view | Still open (`layers_ui.rs:799`) |
| 4 | The image changes size when a bottom panel opens or closes | Still open (`layout.rs:74`, `measure_ui.rs:392`) |
| 5 | Settings can't be typed or reset | Still open: sliders are `show_value(false)`, no reset (`layers_ui.rs:1279`, `:1323`) |
| 6 | Esc does two things at once | Still open (`main.rs:925`, `measure_ui.rs:460`); see also finding 26 |
| 7 | Double-click to close a polygon also fits the view | Still open (`pane.rs:63`) |

**Also found:**

| Item | Now |
|---|---|
| Timing figures in the Filters panel | **Fixed** (the manual still mentions them: finding 22) |
| Open File's list leaves out mib, hdf5, h5 | Open (`nav.rs:452`) |
| Backspace is Back, which is the Mac's delete key | Open (`commands.rs:153`) |
| Help has only Keyboard shortcuts | Open (`main.rs:1065`) |
| A click on the FFT both activates it and marks a spot | Open (`fft_pane.rs:518`); Nick's call |
| No message when the graphics card can't start | Open (`main.rs:1267-1283`) |
| Black and white shown in three styles | Open (`display.rs:383`, `:350`; `fft_pane.rs:762`) |
| Swap labelled three ways | Open ("Swap", "Swap with the FFT", "Swap with the main area") |
| A filter's error clipped, with no hover | Open (`rows.rs:98-103`) |
| Measurements: only profiles copy, nothing follows to the next image | Open |
| Colour map two clicks deep | Open; Nick's choice |
| Filters menu greys out, tools bar hides | Open (`layers_ui.rs:1103` against `tools.rs:200`); see also finding 5 |
| Blank main area with no folder | Open (`nav.rs:626`) |
| Grid/List button shows the other state | Open (`browser.rs:39`) |
| Metadata filter button says "All" | Open (`browser.rs:82`) |
| Save options has no Enter or Esc | Open |
| "STEM viewer prototype" in the window title | Open (`main.rs:1069`, `:1234`) |

**Second pass:**

| # | Item | Now |
|---|---|---|
| 1 | 4D results can't be saved | **Fixed** (27 Nov) |
| 2 | Leaving a 4D file throws its work away | Open per TODO |
| 3, 4, 5, 9, 13 | The 4D items | In `fourd_ui.rs`; not checked |
| 6 | The save dialog always opens in the image's folder | Open (`save_ui.rs:342`) |
| 7 | Save options doesn't hold the keyboard | Open. The Settings, Keyboard shortcuts and Close-while-saving windows don't either |
| 8 | Info values can't be copied | Open |
| 10 | Few keys; the shortcuts window leaves out Delete | Open (`commands.rs:162-171`) |
| 11 | Home, End and Page keys ignore where the arrows are; Space is used up with no video | Open (`main.rs:938-967`, `commands.rs:325`) |
| 12 | Remembered filters start at launch; Esc doesn't close Settings | Open |
| 14 | Info reads one file at a time | Open (`info.rs:70`) |
| 15 | No progress while reading; a long "Can't show" runs off the left edge | Open (`main_view.rs:197-207`) |
