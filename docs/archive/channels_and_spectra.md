# Multi-channel images and spectrum images: where things stand

## What works now

**Several channels in one file** (Velox detectors, EDS element maps, DM files with several images):
- The browser marks the file "4 ch"; the tools bar has a channel list; Image › Next channel.
- Info's full view lists every channel and marks the one shown.
- Patch-PCA can denoise all channels together with shared patch positions (Channels: All together).
- Channel mix makes one image from weighted channels.
- Layers belong to one file and channel. Saving with layers saves one channel.

**Spectrum images** (Velox EELS):
- The browser marks a file holding them "EELS" (and "EDS"), after its channel count. A Velox
  spectrum-image file also stores its DF and element images, which the browser shows as channels.
- Info's full view lists each EELS cube in plain words, for example "EELS core-loss: 100 × 100 px,
  900 to 2149 eV, 2048 channels of 0.61 eV", and says when a file is incomplete.
- The calculation side is done and tested (`crates/engine/src/spectrum/`, notes in
  `docs/spectrum_engine.md`): a spectrum at a pixel, the summed spectrum of a rectangle, an
  energy-window image (instant while dragging, exact on release), and PCA with component spectra
  and maps. Nothing on screen calls it yet.

Not yet: EDS cubes are named but not read; DM spectrum images aren't read.

## What a spectrum-image view would do

It would be a tool view of its own, designed with Nick, using the pieces already built:
- The main area: the DF image, or an energy-window image.
- The settings bar under it: the spectrum, either at the pixel under the pointer or summed over a
  dragged rectangle, with an energy window to drag on it. Dragging the window updates the image
  live.
- PCA: the scree plot, component spectra and maps, and a component count chosen by hand. The
  automatic count is shown as a suggestion only, since it fails on real EELS.

## Ways to show several channels (to choose)

- **Side by side:** two to four channels in the main area with one pan and zoom, using the
  split-view code that already exists.
- **Overlay:** channels mixed in colour, one colour per channel. This suits EDS element maps.
- **Flick:** a key or button to step through channels, as for images. Next channel exists in the
  Image menu already.

## Decisions for Nick, one at a time

1. Several channels: side by side, overlay, or both?
2. Spectrum images: is the layout above right (image in the main area, spectrum in the bar)?
3. How much memory the energy table may use by default. At full resolution it is twice the size
   of a 16-bit cube, and it is what makes dragging the window instant.
4. PCA on raw EELS values or on counts. Velox stores zero counts at about 100 on the raw scale.
