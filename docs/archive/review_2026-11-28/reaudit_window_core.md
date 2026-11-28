# Second audit, 28 Nov 2026: the window core (app/src)

main, main_view, pane, pane_export, view, nav, browser, compare, column, layout, routing, commands, prefs,
style, args, info, display, marks, region, overlays, tools, save_ui, cmap_picker, atlas, meta_filter, dev.
Read-only, by one reviewer; nothing in the first review is repeated. Traced / Read / Possible as in the first
review. Line numbers as of commit 9c3d9ea.

## Bugs

1. **The window redraws at full speed with nothing happening, in several common layouts.** `pending` is set
   in `select` (`main.rs:514-518`), cleared only at `main.rs:820-841` when the first pane drawn uploads a
   picture named with the selected file's key, and asks for a redraw every frame (`main.rs:1189`). Never
   cleared when: the same file is selected again (a click on the selected tile, `browser.rs:264-266`; the
   watcher's "follow the newest", `main.rs:704`) while the first pane shows a filter result, a comparison side
   or a 4D detector image (`gpu_id` mixes in the version); or no image pane is drawn (FFT in the main area
   with the column folded, the Noise2Void view, the tiles view with the column folded). Fix: store the file's
   own (key, channel) in `Uploaded`; drop `pending` when no main image was drawn and the shown image is the
   selected one; no timing in `select()` for the same file. ~10 lines. Traced. (`window.md` #1's second half.)
2. **One failed folder check by the watcher empties the browser, loses the place and stops watching**
   (`nav.rs:104-112` → `main.rs:692-695` → `on_failed` `nav.rs:365-383`): a network blip, a drive spinning up,
   a Mac waking. Fix: a failed poll keeps the listing and watch, shows a warning, retries. ~20 lines. Traced
   (trigger Possible).
3. **The settings worker scans the whole thumbnail folder after every settings save, and closing waits for
   the queue** (`prefs.rs:240-241`, `:421-434`, `:437-445`): with Remember on, a write about once a second
   while flicking, each followed by a `stat` per saved thumbnail. Fix: count only after thumbnail jobs;
   coalesce writes. ~8 lines. Traced (cost Possible).
4. **Wheel zoom fights the fit zoom on tiny and huge images** (`pane.rs:66-73` clamps to 0.02..64,
   `apply_fit` doesn't; also `n2v_ui.rs`, the 4D pattern). Fix: clamp to include the fit zoom. Traced.
5. **The scale bar's label colour is chosen wrongly with inverted contrast and on residuals**
   (`main_view.rs:508-534`, a fourth copy of the colour mapping). Use `pane_export::Colours::index`. Traced.
6. **An image the card can't hold one frame of is kept as a broken texture and bound every frame**
   (`view.rs:425-439`, `:469-479`, `:504-509`); the preview texture (`:768-770`) has no out-of-memory scope;
   a lowered `max_bytes` (`:437-438`) is never raised. Possible.

## The rest

7. **Colouring as two types and five hand-written copies** (`pane.rs:78-87`, `pane_export.rs:46-74`; FFT
   colouring `fft_pane.rs:558-570`, `polar_view.rs:271-282`, `pane_export.rs:777-790`; image colouring
   `main_view.rs:266-275`, `pane_export.rs:828-835`). One `Colours` with `image_colours`/`fft_colours`.
8. **Every overlay drawn twice, on screen and for pictures**: rulers (`pane_export.rs:581-632` /
   `marks.rs:265-330`), FFT region (`pane_export.rs:542-573` / `region.rs:190-221`), measurements
   (`pane_export.rs:478-539` / `measure_draw`), marks list (`:683-710` / `marks.rs:187-218`), scale bar
   (`:277-294` / `main_view.rs:547-565`); texts already differ. A small `Pen` trait. -120 to -150 lines.
9. **`App` has 103 fields (88 on 23 Nov)**; browser (~38 fields), timing (~15), playback groups; browser and
   playback code in `main.rs`; `poll_background` 159 lines (`main.rs:684-842`), `image_in` 173 lines
   (`main_view.rs:187-359`).
10. **`Stats` four ways, with copies of up to 1 MB** (`compare.rs:424-425`, `layers_ui.rs:727-728`,
    `:114-116`, `:372-376`); result images built by hand twice (`compare.rs:409-430`, `layers_ui.rs:712-733`).
11. **A frame past what the card holds is copied whole on the window's thread** (`main_view.rs:370-372`:
    64 MB at 4k, 256 MB at 8k per frame).
12. **A note on a dark box drawn by hand in 13 places** with four darknesses, three paddings, three radii.
13. **The file browser repeats itself**: scroll set-up (`browser.rs:137-165` = `:283-311`), after-rows
    bookkeeping (`:251-273` = `:375-397`), `row_h()` not the real pitch, name cutting twice, "wait for the
    system dialog on a thread" four times.
14. **Image facts and units**: `ImageInfo` from `Loaded` four times; `nm_of` builds a whole `ImageInfo` per
    pane per frame; the unit table five times; `nice_scalebar` (`lib.rs:32`) misses Greek "μm".
15. **Five byte formatters, three copies of 1-2-5 rounding**; `n2v_addon_ui.rs:77` reads 1.0-1.07 GB as
    "1000-1074 MB".
16. **Dead or stale code**: `last_switch`, `list_ms` never read; `switches` grows all session; `Bench::frame`
    empty but called each frame; `copies_need_drawing` an identity; `Pal.ok` unused; stale comments;
    `dev::save_png` hand-encodes PNG.
17. **Per-frame waste**: `meta_menu` builds a key set every frame (`browser.rs:84`); tile hover text
    formatted every frame (`:245`); Info lowercases every tag every frame (`info.rs:150-156`, `:295`).
18. **The two "add a filter" menus are duplicates** (`tools.rs:196-217`, `layers_ui.rs:1094-1125`), both
    checking `"noise2void"` by id.
19. **State read back from screen words**: tile labels by searching error text (`browser.rs:9-19`);
    "stopped" searched in a label (`main_view.rs:298`).
20. **Save and pane-picture start repeat each other** (`save_ui.rs:280-337`).
21. **Things in the wrong file; code_map out of step**: `pane_outline`, `swap_button` in `fft_pane.rs`; the
    small pane drawn from `tools.rs:220`; `contrast_colour` in `layer_views.rs`; code_map omits
    `n2v_addon_ui.rs`; per-frame resets not all in `start_drawing_images`.
22. **GPU names written by hand** (`compare.rs:371`, `:442`, `layers_ui.rs:402`, `:980`); `Gpu::offer` and
    `offer_first` differ by one word.
23. **`FftLook`/`PatternLook` identical `limits`; "Slot" means two things.**
24. **Small hardening**: `main_view.rs:314` indexes every frame even when unused; `advance_play` can run
    100,000+ steps after a stall; zero-length marks not skipped on screen.

## Overall

Careful and well commented; no panic reachable from file contents found here. What isn't bombproof is state
and timing: a flag that can only be cleared one way, a failed poll taken as the folder gone, a full folder
scan per settings save, out-of-memory fallbacks that keep a broken texture. Duplication listed on 23 Nov has
grown; the new large duplication is the screen/picture pair of every overlay.
