# Compare and several channels: one design

Status: proposal for Nick. Not built yet; Compare is built after Nick has seen this.

Two requests share one need, more than one image on screen at once:
- **Compare:** two files side by side.
- **Channels:** a file's channels (HAADF, BF, DF segments, EDS maps) side by side, or overlaid in
  colour.

## Panes

The main area holds 1 to 4 panes: 1, 2 side by side, 2 above each other, or 2 x 2. Each pane shows
one source:
- a file and channel, with its own filter stack, as the main area shows one today;
- or an overlay: several channels of one file, mixed in colour.

The comparison views (After, Before, Residual, Split) stay inside a pane, for the filter selected
in it.

## Opening them

- **Compare:** right-click a file in the browser, Compare. The main area splits into two panes;
  the new file goes in the second.
- **The parts list under the browser** (Nick, 28 Nov) shows a file's channels, spectrum images and
  series, with thumbnails:
  - click a part: it alone;
  - Ctrl+click: added as another pane;
  - Overlay: mixes the parts ticked in the list.
- Closing a pane: its × button, or Esc with the pointer over it.

## What the panes share

- **Pan and zoom:** linked, matched in nm when both have a pixel size, else in pixels. The pointer
  shows as a small crosshair at the same place in every other pane, as Split image does now.
- **Contrast:** each pane its own by default; a Same contrast tick for panes of one kind of data.
- **Filters:** each pane its own stack. For channels, a Same filters tick puts one stack on every
  channel shown.
- **The FFT pane** follows the pane last clicked. So do the Display section, the settings bar and
  Save.
- **Copy all panels** copies every pane.

## Overlay

- Each channel gets a colour: picked to be far apart and readable, as the overlay colours are
  chosen now.
- Each channel has a strength slider and its own black and white.
- The colours are added in linear light, so two equal channels look equally strong.
- PNG and copies save it as on screen. TIFF and HyperSpy save data, so they save the channels, not
  the mix.

## Speed and memory

- Each pane has its own GPU texture and reads its own image. Two 4k images are small, but four
  16k float images are 4 GB, so the memory budget refuses a pane that doesn't fit.
- Linked pan and zoom is one shared transform, so moving costs no more with four panes than one.
- Filters run per pane, in the background, at the same priority as now.

## In the code

- Today the window holds one shown image, one stack per file and channel, and one set of GPU
  textures.
- Panes need one state per pane, holding its image, stack, view and GPU textures. That is D1 in
  `TODO.md` (one image view holding its image, view, stack and GPU state), already begun in
  `app/src/pane.rs`.
- Compare then needs the browser's Compare item and the pane layout. Channels add the parts list
  and overlay.

## Later: the node tree

In the node tree (`docs/node_tree_design.md`; a first part is built, panes as outputs are not):
- a pane is a node's output;
- an overlay is a mix node;
- a mask from one channel applied to another is a node between them.

Building panes first doesn't block it.

## Open choices (defaults in bold)

1. Layouts offered: **1, 1 x 2, 2 x 1, 2 x 2**, or any number in a grid.
2. Contrast: **each pane its own**, or shared by default.
3. With Keep filters on, moving to the next image in the browser: **only the pane last clicked
   changes**, or every pane steps to its next file.
4. Overlay colours: **picked by the program**, or chosen per channel.
