# Filters as a node tree: an optional advanced mode

Status: design for Nick (28 Nov 2026). Nothing here is built. Nick: "branching filters, like a
node tree, as an advanced option could be interesting: processing different channels and
applying them as masks for others with mix sliders. A big rework, so OK for now."

## What it adds

Today each image has one stack: filters applied one after another, top of the list last. A node
tree lets the steps branch and join:
- a channel processed one way, used as a mask on another;
- two channels mixed with a slider after each is filtered on its own;
- Bragg's lattices as separate branches that each go on to other filters;
- crop, bin and rotate anywhere, with everything after them on the new size;
- several results on screen at once, which is Compare and the channels design
  (`docs/compare_channels_design.md`).

The simple list stays the usual way of working. A stack is a tree with no branches, so the two
are the same thing shown two ways, and switching between them loses nothing.

## The pieces

- **Sources:** a file's channel, another channel of it, another file.
- **Filters:** every filter there is now, one image in and one out.
- **Joins:** two or more images in, one out:
  - Mix (weights, as Channel mix);
  - Mask (one image's values, or a threshold of them, deciding how much of another passes);
  - Add, Subtract, Multiply, Divide.
- **Splits:** one image in, several out (Bragg: each lattice, the rest).
- **Outputs:** a pane on screen, or a save.

Each wire carries an image with its own size and pixel size, so size-changing steps need nothing
special.

## How it runs

- The engine already keeps each filter's result for its input and settings, and works out only
  what changed. A tree keeps one result per node, keyed in the same way, worked out in order from
  the sources.
- A change to a setting reworks only that node and what is downstream of it.
- Previews while dragging, a region at full resolution, and video frames work as now, node by
  node.
- Slow nodes (Patch-PCA, Noise2Void) run in the background as now; what depends on them waits.
- Memory: one result per node at most, under the budget the engine already has.

## On screen

- **Filters panel:** a "Tree" switch beside the list, off by default.
- **The tree:** drawn in the main area in place of the image while it is being edited, or in
  the bottom panel. Nodes are boxes with their main setting; a wire is dragged from one box's
  output to another's input.
- **Selecting a node:** shows its settings in the bar under the image, and its result on
  screen, with Before, After and Residual as for a filter now.
- **Outputs:** each output node is a pane; two outputs make two panes side by side.

## Building it, in steps

1. **The engine works on a tree inside.** The list becomes a tree with no branches; nothing on
   screen changes. Tests show the same results, as fast.
2. **Joins and splits in the list.** Mask and Mix take another channel or a branch as a second
   input, as Patch-PCA's "Patches from" already does; Bragg's Output becomes a split. Still in the
   list.
3. **The tree on screen,** as the advanced mode.
4. **Panes as outputs.** This needs the pane work in the Compare design first.

Steps 1 and 2 are useful on their own and carry little risk. Step 3 is the large one: a node
editor (egui has some, such as egui-snarl, to try first rather than writing one).

## Open choices for Nick

1. Where the tree is drawn while editing: in the main area, or the bottom panel.
2. Whether a saved file's recipe stores the tree (then only the viewer can read it back), or only
   the chain that made the saved image.
3. Which joins first: Mask and Mix are the ones asked for.
