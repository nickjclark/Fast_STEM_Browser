# Second audit, 28 Nov 2026: the tool views (app/src)

layers_ui and its files, measure_ui, fft_pane, polar_view, n2v_ui, n2v_addon_ui, fourd_ui. Read-only, by
one reviewer; nothing in the first review is repeated. Traced = followed through the code; Read = from
reading; Possible = plausible, not shown. Line numbers as of commit 9c3d9ea (n2v_ui mid-edit).

## Bugs

1. **A long line profile slows the whole window.** `measure_ui.rs:888-892` calls `strongest_repeat`
   (`:956-989`) every frame the measurements panel shows a profile: a hand-written DFT, n/4 frequencies x n
   samples with a sin and cos each, on the window's thread, never cached. About 80 ms a frame for a line
   across 4k, 0.3 s at 8k, over 1 s on a 16k diagonal. Fix: work it out once in `Item::update` with the
   engine's FFT and move it to `browse_core::measure`. ~15 lines. Traced.
2. **4D: the pattern pane keeps the previous PCA/NMF run's component pattern.** The texture key is
   `Arc::as_ptr(&held) + 1 + shown_comp` (`fourd_ui.rs:1168`); new components (`:631-637`) don't clear
   `tex_for`. PCA then NMF on the same data shows the old pattern under "NMF 1" (and a stale histogram)
   until the pointer crosses the scan. Fix: clear `tex_for` when components arrive; better, key on a run
   counter. `:821` has the same address-as-identity fragility. Traced.
3. **Bragg: an FFT that can't be made is retried every frame.** `bragg_ui.rs:264-306`: `FftMap::from_image`
   refuses images under 16 px or with no finite pixels; the thread sends None, `map` and `job` stay None, and
   the next frame starts another thread; each thread's repaint drives the next frame. Clicks waiting for the
   FFT are dropped. Fix: remember the failure against the input and show the reason. The same retry follows
   a panic in the 4D totals, image and CoM jobs (`fourd_ui.rs:661-683`, `:762-798`, `:863-900`): Possible.
   Traced for Bragg.
4. **4D: an old SSB phase stays as current after Hot pixels or Cross change, and SSB stops re-running.**
   `fourd_ui.rs:561-569` and `:1656-1662` set `ssb_key = None` but keep `ssb` and `source = Ssb`; the re-run
   at `:735` needs `ssb_key` Some. Later kV/defocus/turn edits silently stop re-running SSB. The rebuild
   branch (`:837-843`) does it right. ~4 lines. Traced.
5. **The Noise2Void view wasn't tied to the selected file; Add as filter could lose the model.**
   Fixed in `1ad5459`.
6. **4D detection is by name** (`fourd_ui.rs:456-459`): any mib/hdf5/h5/hspy file whose only channel is
   "Sum" is taken as 4D. Fix: the reader marks 4D files. Possible.

## The rest, most valuable first

7. **Background-job plumbing in fourd_ui**: eight near-identical `try_recv` blocks (`:532-554`, `:576-593`,
   `:629-645`, `:661-671`, `:687-705`, `:713-731`, `:762-776`, `:863-882`), six job shapes, five stop blocks
   in `fourd_forget` (`:1070-1084`) plus `stop_data_jobs`; the same again in `layer_tools.rs:150-175`,
   `bragg_ui.rs:264-306`, n2v_ui `take_done`, `n2v_addon_ui.rs:90-139`. One `Bg<T>` helper (spawn, poll,
   stop) saves ~100 lines and makes "stop everything on new data" one loop. Medium risk. Read.
8. **SSB input preparation written twice, in the UI**: `fourd_ssb` (`:939-964`) and `fourd_guess`
   (`:1009-1025`). Move to `ssb::inputs(...)` plus an `Optics` constructor. ~20 lines. Read.
9. **`Show::All` is never used**: its Run/Stop block (`layers_ui.rs:1618-1636`), scree block
   (`:1662-1668`), the always-false return, the `name` parameter (`:1484`) and the variant
   (`:35-42`, `:1236`). ~30 lines. Traced.
10. **Measure work on the window's thread**: `Item::update` (`measure_ui.rs:232-269`) inside `measure_draw`
    recomputes region stats and profiles every frame a shape is dragged and every playback frame. Compute in
    the background keyed by (plane, points, width). Read; cost Possible.
11. **Shared code knows particular filters** (against code_map's rule): ids checked at `layers_ui.rs:1105`,
    `rows.rs:263`, `layer_tools.rs:120`, `:139`, `:229`, `follow.rs:134`, `tools.rs:188`, `:205`; `follow.rs:25-26`
    copies Mains' setting numbers 5-7 (also raw in `filters.rs:746`, `:756`); Patch-PCA's `COMPONENTS_PARAM`
    written from shared code (`tool_plots.rs:222`, `layers_ui.rs:1664`). Fix: `Filter` methods. Traced.
12. **Three versions of axis ticks**: `tool_plots.rs:60-79`, `measure_ui.rs:1018-1040`, `polar_view.rs:127-147`.
13. **FFT and pattern display code twice**: contrast control `fft_pane.rs:727-764` / `fourd_ui.rs:1393-1428`;
    colouring `fft_pane.rs:560-570` / `polar_view.rs:273-282`; caption `fft_pane.rs:585-589` / `polar_view.rs:307-311`.
14. **Scree bars and component tiles twice**: `layers_ui.rs:1699-1728` / `tool_plots.rs:344-363`; tiles
    `tool_plots.rs:257-270` / `:405-416`.
15. **"Components kept" three times**: `layer_tools.rs:276-277`, `:327-330`, `layer_views.rs:256-259`.
16. **Settings hashed three ways**: `follow.rs:53-78` re-implements `Value::hash_into` (`layers/mod.rs:147-158`);
    `DataKey` (`layer_tools.rs:194`) formats `{:?}` of the values every frame.
17. **Lengths formatted four ways**: `measure_ui.rs:158-172`, `browse_core::fmt_len` (`lib.rs:45`),
    `meta_filter.rs:84`, `show_len`. 0.5 nm reads "500.0 pm" in Measure, "0.500 nm" in Bragg. Your call
    (changes text shown).
18. **Label on a dark box drawn seven times**: `fft_pane.rs:586-589`, `polar_view.rs:308-311`, n2v_ui's `tag`,
    `main_view.rs:169-173`, `bragg_ui.rs:534-537`, `measure_ui.rs:757-760`, `layer_views.rs`.
19. **layers_ui.rs size**: `layer_controls` 285 lines (`:1210-1495`) with Num/Auto arms repeating
    (`:1270-1302` / `:1303-1347`); `overlay()` sets uniforms twice (`:450-462`, `:467-480`); `ImageInfo` from
    `Loaded` built four times; `LayerPanel` has 45 fields; `layers_step` 245 lines.
20. **Small repeats in fourd_ui**: detector removal twice (`:1323-1333`, `:1499-1508`); "PCA"/"NMF" four
    times; CoM and DPC button rows (`:1511-1527`).
21. **Value-to-colour pictures several times**: n2v_ui `picture_part`, fourd_ui `pattern_picture`
    (`:1865-1913`), layer_views; signed/unsigned scaling at `fourd_ui.rs:1879-1887`, `:1918-1925`,
    `tool_plots.rs:22-37`.
22. **Bragg small repeats**: aperture range copied (`bragg_ui.rs:421`, `:558` from `bragg.rs:125`); snap reach
    twice (`:455-458`, `:524-527`); `radius_freq_shared` duplicates `radii`; Clear writes
    `Value::Weights(vec![])` (`:639`).
23. **Per-frame costs**: `contrast_colours` (125-colour OKLab search) twice per frame with Bragg selected
    (`bragg_ui.rs:473`, `:545`); `open_layer()` ~6 times a frame; `response_plot` clones the stack twice
    (`layers_ui.rs:1132-1133`); `stats_for` copies a 2 MB sample per pane per frame while a side waits
    (`:368-379`).
24. **The Swap button's place hard-coded in two files**: `fft_pane.rs:642`, `fourd_ui.rs:1754`.
25. **Stale comments**: `layers_ui.rs:179`, `:1126-1127`; `layer_tools.rs:222-224`, `:308-309`, `:341`;
    `tool_plots.rs:207`; `fft_pane.rs:508-509`; `Show::All`'s doc.
26. **code_map.md** omits `n2v_addon_ui.rs` and `n2v/addon.rs`; line 23 puts Bragg spot picking in
    `layer_tools.rs` (it is in `bragg_ui.rs`).

## Overall

Careful, well commented; the geometry has tests. What isn't bombproof is small bookkeeping: an identity made
from an address (2), a failure retried for ever (3), a cleared key that switches off a re-run (4). The weight
is repetition: fourd_ui's job plumbing, and plotting and labelling helpers copied across five files. Some
engine work sits in the UI (`strongest_repeat`, SSB inputs, rasterising detectors).
