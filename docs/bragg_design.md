# Bragg filter and lattice tools: design

The design of the FFT peak mask (Bragg). The hand tools are built; how to use them is in
`docs/viewer.md`, What tools add. Open questions are in `TODO.md`, Decisions for Nick. The
automatic lattice search is set aside (below).

## What it is for
- Keep chosen FFT spots and remove the rest (a Bragg-filtered image), or remove chosen spots and
  keep the rest.
- Split two lattices apart: a twisted bilayer, or two materials on top of each other. Each one
  becomes its own image.
- Suggest the moiré (supermoiré) of two lattices and mark where its spots fall.
- Find the lattices in an image by themselves: set aside, see "Set aside: Find lattices".

## Where it is in the code
- **Engine.** The spot finding and lattice fitting in `crates/engine/src/lattice.rs` are used
  for everything, so other tools share them:
  - a click snaps with `FftMap::snap`
  - lattices are listed with `lattice_spots`
  - the moiré comes from `moire`
  - hexagon and rectangle fits use `fit_lattice`

  The filter's model is in `crates/engine/src/layers/bragg.rs`. The mask is
  `spectral::bragg_mask`, with Keep and Remove.
- **Window:** `app/src/layers_ui/bragg_ui.rs` (the FFT beside the image, placing, dragging, the
  list in the settings bar).
- **Overlay colours:** `contrast_colours` in `app/src/layers_ui/layer_views.rs`, as described
  below.
- The window steps have tests that run without a window. The scripted window check has no steps
  for Bragg yet.

## Layout while the filter is selected

A sketch from the design. The viewer's bar differs in detail: Find lattices is set aside, and
+ Box and + Polygon were added.

```
┌──────────────────────────────────────┬────────────────────────────┐
│                                      │                            │
│   FFT of the filter's input          │   Image                    │
│   (always Before, the larger side)   │   After by default; the    │
│                                      │   view bar switches it to  │
│   apertures, lattice points,         │   Before, Residual, Split  │
│   moiré spots drawn here             │                            │
│                                      │                            │
├──────────────────────────────────────┴────────────────────────────┤
│ Lattice A ●  hex  0.316 nm  12.0°  orders [−][+]  Keep ▾   [Fit]  │
│ Lattice B ●  hex  0.316 nm  13.1°  orders [−][+]  Remove ▾ [Fit]  │
│ Spots ●      3 single                              Keep ▾         │
│ [Find lattices]  [+ Hexagon]  [+ Rectangle]  [+ Spot]   Aperture ○ 0.8 nm⁻¹  Soft ──●── │
└───────────────────────────────────────────────────────────────────┘
```

- The FFT and the image sit side by side and share the main area. The divider between them can be
  dragged.
- The bottom bar has one row per lattice, then the tools. A lattice's colour dot matches its marks
  on the FFT.
- The FFT is always of the input. The image side follows the view bar (After, Before, Residual,
  Split), After unless switched. Split image puts Before and After side by side to the right of
  the FFT; Split FFT shows as for any filter.

## The objects
- **Spot:** one aperture on one FFT spot, with its mirror spot always included.
- **Lattice:** two basis vectors in the FFT, a shape (hexagonal, rectangular or oblique) and an
  order. Order 1 is the basis spots; each [+] adds the next ring. Every spot of a lattice gets
  an aperture.
- **Aperture:** a circle with a radius and a soft edge. Softness is shared by every aperture; the
  radius is shared by default, and each spot or lattice can have its own.
- **Box** and **Polygon:** regions drawn on the FFT (+ Box: a drag draws one; + Polygon: clicks
  place the points), with a soft edge as the discs.
- Each lattice or group of spots is set to Keep or Remove.

## Working on the FFT
- Click near a spot: an aperture snaps onto the peak there, with sub-pixel accuracy.
- Drag an aperture to move it. Drag its rim to change the radius. Right-click it to delete.
- **+ Hexagon:** click one spot. The other five are found at 60°, each snapped to its peak, and
  the lattice is fitted to all six.
- **+ Rectangle:** click two spots along the two axes. The lattice is fitted to them and to the
  spots they predict.
- **[+] / [−] orders:** add or remove the next ring. Every new spot is snapped to its peak and the
  basis is refitted to all of them, so the higher orders correct the basis.
- Drag any lattice point to move the whole lattice. The other points follow, and **Fit** snaps it
  back onto the peaks.

## Moiré
With two lattices A and B, the moiré spots are the differences of their spots: gA − gB for
matching orders. They are drawn on the FFT in a third colour, with the moiré period and angle
shown as numbers. **+ Moiré**, beside the twist line, turns them into a lattice of their own, to
keep or remove like the others.

## Splitting two lattices
Lattice A on Keep and B on Remove gives A's image; the other way round gives B's. The Output
setting (Keep/Remove, Lattice 1 to 4, The rest) picks one, the Outputs view shows each side by
side, and Save's Each output saves them all. A Duplicate button adds a second Bragg filter with the
same lattices and Keep and Remove swapped, so both images exist side by side in the filter list.

## Shared with other tools
- The spot finder and lattice fit are in one engine module. They are used by:
  - Bragg
  - Patch-PCA's automatic distance: a fitted lattice sets Peak distance unless it was set by hand
  - measuring on the FFT; Measure › Set scale offers a fitted lattice
  - Strain (GPA), from a fitted lattice's first two spots
- The shape tools (rectangle, circle, polygon) Nick asked for under 5 draw the regions. Bragg's
  apertures are circles drawn with the same tool.

## Overlay colours (for this and every overlay)
Many overlays need several colours at once: lattices A and B, moiré, measurements. The rule
(built, `contrast_colours`):
- Choose N colours together. Each is as far as possible in OKLab from the colour map's colours
  and from the colours already chosen. A greedy search over a fine grid of the sRGB gamut, with
  lightness kept high enough to read.
- Every mark gets a thin outline in black or white, whichever is further from the mark's own
  colour. The outline carries contrast where the colour alone can't.
- Colours stay the same while the colour map stays the same, so a lattice doesn't change colour
  when another is added. New ones are only appended.

## Set aside: Find lattices

The automatic search (`lattice::find_lattices`) is kept in the engine with its test and a trial
program (`crates/engine/examples/lattice_search_check.rs`), but it is not in the window. Plain
automatic picking of every spot stays set aside too: on a real WS2 image it picked 106 spots.

How it works: it tries the strongest spots, alone as hexagons and in pairs, as the start of a
fit, and keeps the fit that explains most spots, weighted by strength. It then sets those spots
aside and looks again. For each lattice it reports spacing, angle and shape; with two, the twist
and the difference in spacing. The spot finder (the FFT's local maxima over its smooth
background) is the one Patch-PCA's automatic distance uses.

Why it is set aside: on made-up images it finds two twisted lattices in 5 ms. On 11 real images
(twisted WS2 with graphite from the TB-WS2 project, the WS2 4k image, a Kasia image) it was not
reliable enough:
- **At first** it reported false lattices on most images: oblique or rectangular ones using 4
  of 40 predicted spots, with cells such as 0.09 or 5.8 nm.
- **Tightened:** a lattice must use 5 spots and 45 % of those it predicts, an oblique one 10
  and 60 %. Then 6 images gave plausible results:
  - two twisted WS2 layers at 4.05° and 4.33°
  - WS2 with graphite (0.251 nm) at 10.0°
  - single WS2 lattices

  4 images gave nothing although their FFTs show clear lattices, among them 8MX_HAADF_0027
  and HAADF_0343. Their FFTs have strong vertical streaks from scan noise, and the spots of a
  distorted lattice fall just under the 45 % bar.
- One image gave a 0.72 nm hexagon besides the two WS2 layers, which may or may not be real.

Picking a spot by hand and letting the hexagon fit do the rest works on all of these. The search
could come back if the streaks were taken out of the FFT first (or the spots on them ignored).

## Decisions (Nick)
1. The image side follows the view bar (After, Before, Residual, Split), and the FFT side is
   always Before. Built.
2. One filter, with several outputs. Built as Output (Keep/Remove, Lattice 1 to 4, The rest),
   the Outputs view, and Save's Each output; Duplicate stays.
3. The moiré can be made a lattice of its own to filter with (**+ Moiré**). Built.
4. Rectangles and polygons too. Built as **+ Box** and **+ Polygon**.
5. A fitted lattice sets Patch-PCA's Peak distance, as an option and to set the default. Built:
   it does so unless set by hand, and Measure › Set scale offers it.
