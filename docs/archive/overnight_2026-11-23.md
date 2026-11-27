# Overnight work, 2026-11-23

Nick's brief: audit all the code, think about how the interface could be done, try some of the new
features, and pick up the paused items. Nick has the panel redesign next.

**State at the end:** everything is committed locally on `main` and installed in
`AppData\Local\stem-viewer\apps\stem_browser.exe`. 305 automated tests pass on three runs in a row,
the Mac version compiles (it was not run), and the HyperSpy save check passes 17 of 17. Nothing was
pushed, tagged or released.

## Decisions for Nick

**Nick's answers, 2026-11-24:** (1) yes, restructure, started: see `docs/code_map.md`. (2) Scan-line
Shift, (3) Wiener and ABSF, and (4) crop, bin and rotate: when the tools are gone through one by
one; (3) is a bug from the padding. (5) The looks differ only in colour and type, which isn't the
problem: dropped until after the panel redesign (`docs/archive/panel_redesign.md`). (6) My job to test
when spectrum images are on screen; the offset of 100 is in the files' own count conversion.
Also: Keep layers is now on by default.

1. **Restructure before the panel redesign?** Four changes make panels and tools much cheaper to
   edit, with nothing changing on screen: one layout file, one list of commands, test code and the
   browser moved out of the two biggest files, one way to add mouse tools. Details:
   `docs/archive/review_extensibility_2026-11-23.md`. Not started, because they need Nick's OK.
2. **Scan-line Shift is on by default and unreliable.** With known errors added to 14 real images,
   it removed them on 6, did nothing on 3, and left more error than was added on 5. Recommendation:
   off by default until it is reworked. Not changed.
3. **Wiener and ABSF remove too little noise, by an amount that depends on image size** (25% of the
   true noise level at 128 px, 88% at 2048 px). The FFT edge fix caused this. Not changed, because
   Nick is deciding what these filters should be.
4. **Crop, bin and rotate change the image size**, so they can't be ordinary layers. Recommendation:
   a separate geometry step before the layer stack. Not built.
5. **Which look?** Three styles to compare in `docs/screenshots/overnight/`, against the current
   look (`look_0_...`). Recommendation: A (Darkroom), perhaps with B's number styling.
6. **Spectrum PCA: raw values or counts?** Raw EELS values carry a detector offset of about 100,
   which Poisson weighting treats as counts. This may be why the automatic component count failed
   on all 17 cubes. Not tested.
7. **Which colour maps are remembered?** Only the image's map is kept between runs at the moment.
8. **`CLAUDE.md`'s code layout** doesn't list the new `crates/colormaps`. Left for Nick.

## What is new in the app

- **Colour maps:** 52 maps, torch by default, reverse, diverging maps for residuals, and a picker
  that previews live.
- **FFT:** right-click for Copy FFT and Export FFT PNG. Right-click the image or FFT for Copy all
  panels.
- **Process > Keep layers when changing image:** off by default (on by default since 2026-11-24,
  see `docs/viewer.md`). Bragg spots stay behind, and
  Patch-PCA arrives unrun.
- **Bugs fixed:** 20 of the 21 window findings and 1 in part, and all the serious engine findings
  except Wiener and ABSF. The most visible: videos past frame 256, the wrong channel in the FFT,
  wrong d-spacings from a stale FFT, black edge pixels from Patch-PCA, damaged files closing the
  program. Details in `docs/archive/fixes/step4_audit_app.md` and `docs/archive/fixes/step4_audit_engine.md`.

## Built, but with nothing on screen yet

These wait for the panel redesign and the restructure.

- **Measuring:** line profiles, distances, angles, statistics.
- **Lattice fitting:** hexagonal, rectangular and oblique, several lattices, twist angle. On
  `HAADF_0306.dm4` the twist reads 1.6 to 1.8 degrees, with fits rated only Fair. Automatic spot
  picking was unreliable on other images, so the tool should have the user choose the spots.
- **Metadata:** magnification, detector, dwell, voltage, date and more, in about 5-11 ms per file,
  for filter and sort.
- **Spectrum images:** Velox EELS opening, sums, energy-window images and PCA, matching
  `velox_emd.py` and HyperSpy on 9 files. See `docs/spectrum_engine.md`.

Also found: `velox_emd.py` in `HS_load` gets the pixel size wrong when a scan covers part of the
field (2.78 x 3.26 nm where the real pixel is 0.1845 nm, on `1408 SI HAADF 1.05 Mx`). It was not
changed.

## Not done

- The paused structural items (thread and memory limits, file format structure, clean-up), which
  should follow decision 1.
- Two-channel composite, and rotate, flip, crop and bin.
- Peak mask, radial filter, ABSF and Wiener, and the panel arrangement, as asked.

## Reports

| Report | File |
|---|---|
| Audit of the window code | `docs/archive/audit_2026-11-23_app.md` |
| Audit of the engine, PCA and saving | `docs/archive/audit_2026-11-23_engine.md` |
| How to make the code easier to extend | `docs/archive/review_extensibility_2026-11-23.md` |
| Look study | `docs/archive/look_study_2026-11-23.md` |
| New calculation libraries | `docs/engine_features.md`, `docs/spectrum_engine.md` |

The three looks are on the git branches `look-a`, `look-b` and `look-c`.
