# Crop, bin and rotate: where the window assumes the original's size (28 Nov 2026)

Step 1 of the plan in `TODO.md` is done: the engine gives each layer its own input's size and
pixel size, and Crop, Bin and Rotate exist in `crates/engine/src/layers/geometry.rs`, not yet
offered in the window. This list, from reading the code (nothing run), is what step 2 onwards has
to change before they can be offered. Line numbers are as of commit `e8f0e02`.

Most of it comes from two places: the full result is wrapped with the original's `meta` (width,
height, pixel size), and the result's pixels are labelled with the original's `raw.meta.w/h`.

## Would crash (on the main thread unless said)

- `app/src/view.rs:420-457, 490-494`: the GPU copy is cut by the original's size; a smaller result
  reads past its end. `:785-790`: the overlay copy trusts `Overlay.w/h`.
- `app/src/main_view.rs:322-327`: the pixel under the pointer indexes the result with the
  original's width.
- `app/src/marks.rs:274` (rulers) and `app/src/measure_ui.rs:337` (profiles, regions): slices of
  `pixels.w * pixels.h` where the labels are the original's.
- `app/src/pane_export.rs:846` (copying panels, through `measure_ui`) and `:457` (the save thread).
- `app/src/layers_ui.rs:1030`: `reduced_for_gpu` with the original's size, then `box_down`.
- `app/src/layers_ui.rs:450-455`: a video frame's overlay labelled with the source's size.
- `crates/engine/src/layers/engine.rs:777-778`: Residual is made for every comparison by zipping
  Before and After; caught by the worker, so the view falls back to the original with "Filters
  crashed". Before and After of different sizes need no Residual, or one of the common part.
- `crates/engine/src/export.rs:708, 755-756`: saved frames cut with the original's width
  (caught: "it stopped unexpectedly").

## Wrong picture or numbers

- `app/src/layers_ui.rs:736-745` (`take()`) and `app/src/compare.rs:409-418`: the result is
  given the original's `meta`. `self.full`, `base_image()`, `pane::uniforms`, the GPU copy and the
  scale bar read it.
- `engine.rs:946, 955, 990`: `Published.rect` is the source's and `step` is the preview's
  reduction; the window places the result by them. `layers_ui.rs:472-488` and
  `compare.rs:375-388` place previews by them.
- `app/src/pane.rs:101-117`: `uniforms` takes size and tiling from the original's `meta`.
- `app/src/main_view.rs:227-236`: every pane is fitted to the original's size, and Split shares
  one view; `:231, 338` tools get the original's size; `:357` the scale bar's pixel size;
  `:422-429` the status bar's size, pixel size and position.
- `app/src/layers_ui.rs:504-516` (`final_pixels`), `compare.rs:236-244` (`Side::pixels`): the
  result's pixels labelled with the original's size and pixel size; the FFT, measurements and
  rulers follow from these. `:522-536`, `compare.rs:263-272`: the value under the pointer.
- `app/src/layers_ui.rs:594-616` (`finished_frames`) and `save_ui.rs:273, 287`: saving is handed
  result-sized frames with the original's info; `export.rs:790-847` writes the original's shape
  and pixel size; `:557-576` other channels come at the original's size.
- `app/src/layers_ui.rs:980-1001`: Bragg's spots copied into GPA and Patch-PCA are in Bragg's
  input pixels, wrong if a bin or rotate sits between them.
- `app/src/layers_ui.rs:838, 1119, 1137, 1162, 1223, 1251-1265, 1432` and `rows.rs:101, 205-206`:
  a layer's settings, units, defaults and plots use the original's info, not
  `layers::infos(..)[its level]`.
- `layer_tools.rs:209, 214`: tool data gets the layer's real input with the original's info.
- `bragg_ui.rs:141, 178, 243, 457, 487, 498, 665`: aperture sizes and spacings from the original's
  width and pixel size.
- `layer_views.rs:117, 123, 173`: Peaks and Maps marks in the input's pixels drawn with the
  original's placement.
- `fft_pane.rs:302-309, 377`: the FFT's input pixels and nm per pixel.
- `measure_ui.rs:458, 891`: lengths with the original's pixel size; measured points are stored
  in the original's pixels.
- `n2v_ui.rs:385-410, 840-864`: Noise2Void trains on the file's own frames whatever is below it.
- `video.rs:465`: `process_plane` returns only the data; `:110, 113, 339` frame memory sized by the
  original; `:506-509` a crashed frame is cached at the input's size.

## Already right

`infos`, `sized` and `apply_plane` in the engine; no region previews past a size change;
`profile_for` and `layer_planes` give the real planes; `bragg_step` uses the plane's own size;
`shrink4` in `take()`; histograms and contrast come from the real plane; preview textures are
sized from the plane (placed wrongly); `fft_view::difference` gives nothing on a size mismatch;
`light_under` checks its bounds.

## A way through

1. One `ImageMeta` for the result (size, pixel size, unit) made where the result is taken
   (`take()`, `compare.rs`), from `layers::infos(..).last()`; `Published` gains the result's
   size. Everything that labels pixels reads that, not `raw.meta`.
2. The main view shows the result in its own pixels: fit, pan and zoom, tools, the pointer, the
   scale bar and the status bar all in result pixels when the stack changes the size. Before and
   Split across a size change show each side at its own size, side by side, not overlaid;
   Residual only where the sizes match.
3. Each layer's `OpenLayer.info` is its own input's (`infos()[level]`), which fixes settings,
   Bragg, GPA and Patch-PCA for layers above a size change.
4. Saving: `process_plane` returns a `Plane`; `export.rs` writes the result's size and pixel size.
5. Measurements kept per image in the result's pixels; the ones made before a crop is added are
   dropped or mapped through it (a choice for Nick).
