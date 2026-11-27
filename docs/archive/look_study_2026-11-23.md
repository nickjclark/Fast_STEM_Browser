# Visual style study: STEM viewer

Three looks, each built in the real app on its own branch, with no panels or controls moved.
These are judged from screenshots at 100 % only. How they feel on your monitor is your call.

## Where everything is

- **Pictures:** `docs/screenshots/overnight/look_<0|a|b|c>_<1-5>_<state>.png` in the real project.
  `0` is the current look. States: `1_no_layer`, `2_layer_open`, `3_display_open`, `4_menu_open`,
  `5_fft_log_polar`.
- **Code:** branches `look-a` (b55e5cf), `look-b` (ac00370), `look-c` (9918b17). The temporary
  copy of the repository used then has been removed. Nothing pushed, no version changed.

## Why the current look is weak

Each starting observation was checked against the code or the pictures.

| Observation | Verdict | Evidence |
|---|---|---|
| Every control is the same plain text | **True** | Buttons have no fill or edge until hovered, so Fit, a menu and a toggle look identical |
| Text where icons would be clearer | **True** | Fit, List, Swap, Newest, and arrows drawn from text characters |
| Blue-tinted greys around the image | **True, but small** | Panels differ by up to 6 levels between blue and red. Slight, but it sits beside the data all the time |
| Bright blue accent competes | **True** | The active picture, selected tile and focus line are all blue outlines at once, next to a blue-purple colour map |
| Default-looking sliders | **True** | Thick 8-point rail with a large handle, heavier than the value it sets |
| Inconsistent sizes and spacing | **True** | Bars of 30, 32 and 26 points; text at 9.5, 10, 11, 11.5, 12, 12.5, 13 and 15 |
| Numbers jiggle in a proportional font | **False on Windows** | Segoe UI's digits all have the same width. Not checked on a Mac, where the system font may differ |
| Near-identical greys, regions don't separate | **Partly** | Panel against bar is only 1.15:1 contrast |
| Online-only tiles as heavy as real images | **True, and the worst offender** | A bright cloud emoji plus words on a dark block, on 7 of the 10 visible tiles in this folder |
| (Found) Faint text too low in contrast | **New** | Third-level text is 2.6:1 on the side panel; 4.5:1 is the usual minimum for small text |

## The three directions

All three use greys that are exactly neutral (red = green = blue), tabular digits, Phosphor icons,
restyled sliders, tick boxes, section headings, layer rows, histogram, tiles and picture captions.

### A. Darkroom (`look-a`)
No colour anywhere in the window. What is chosen is shown by brightness, so **any colour on screen
is your data**. Inter type, thin sliders with a ring handle, small corner marks on the active
picture, online-only tiles reduced to a faint outline.
Weakness: with no hue, the selected state relies on brightness alone and is the least emphatic.

### B. Instrument (`look-b`)
Reads like a measuring tool. Square corners, hairline rules, numbers in IBM Plex Mono, tick-mark
sliders, an outlined histogram with quarter ticks. One cool teal accent, chosen because the warm
default maps do not contain it (a cyan-bearing map such as Iceburn does).
Weakness: the densest and most technical; the crop marks on online-only tiles add some clutter.

### C. Studio (`look-c`)
Mid-grey panels and surround, the convention for judging prints. Larger type, rounded controls,
more space, system font. A warm yellow marks only the selected tile and histogram limits.
Weakness: the brightest surround, which may be tiring in a dim room, and it uses the most space.
It also changes how dark an image appears next to it, which is the point of the convention but
differs from what you are used to.

### Measurements

| | Current | A | B | C |
|---|---|---|---|---|
| Main text contrast | 10.7 | 13.3 | 12.6 | 8.7 |
| Second-level text | 5.0 | 8.0 | 7.7 | 6.9 |
| Third-level text | **2.6** | 4.6 | 4.8 | 4.7 |
| Panel against bar | 1.15 | 1.12 | 1.12 | 1.28 |
| Panel against image surround | 1.23 | 1.23 | 1.21 | 1.35 |
| Largest colour tint in the greys | 6 | 0 | 0 | 0 |
| Added to the program | | **189 kB** | **216 kB** | **54 kB** |
| Share of the 29.7 MB program | | 0.6 % | 0.7 % | 0.2 % |

Panel separation in A and B is no better than today (slightly lower against the bars). Only C
really widens those grey steps. A and B rely on control styling and hierarchy instead, so if
regions still run together for you, that is the first thing to adjust.

## Checks

- **Behaviour:** the app's scripted controls test (sliders on every filter, layer reorder, eye,
  delete, menus, Before button) gives the same 27 yes/no results on all three as on the current
  look. Three of those are "no" in the current look too (`drag_patch_pca`, `drag_flatten`,
  `drag_sobel` slider results), so they are not caused by this work. I did not investigate them.
- **Unit tests:** 52 of 52 pass on each branch.
- **Speed:** building the interface typically takes 0.13 to 0.15 ms per frame in all four, with no
  consistent difference over five runs each, with the Display control open and with a layer.
  Occasional slower runs (up to 0.21 ms) appeared in the current look and the new ones alike.
- **Tabular digits:** measured in the app's own text system, a six-digit number is the same width
  whichever digit it uses, in all three looks.
- **Committed branches:** each was rebuilt with the test hooks removed, and its no-layer screenshot
  matches the study picture pixel for pixel. The other four states need the temporary hooks to
  open things, so they were taken from the hooked build of the same look.

## What you should know before choosing

- **The branches will not merge cleanly yet.** The real project moved on during the study. Each
  branch conflicts in `fft_pane.rs`, `main_view.rs` and `polar_view.rs` against current `main`,
  and new code since then has not been styled. It is a modest job, best done after your panel
  redesign since that will touch the same code.
- **Small visual changes that go beyond colour:**
  - Online-only tiles lose the words "online only" (the cloud stays; the list view keeps the words).
  - The long line showing that the arrow keys are on the layers is gone; the selected row shows it.
  - Sliders are 16 to 18 points tall instead of 22, so a slightly smaller target to grab.
  - Bar heights differ by look, so the image area changes by a few points.
- **Not properly designed or checked:**
  - The light theme keeps its blue accent. I only spot-checked it on A and fixed marks that vanished.
  - Only part of the tool window was looked at, and it was intact. The save dialog, shortcuts
    window and hover states were not looked at.
  - Nothing was run on a Mac. C relies on the system font, so its digits there need checking.
- **Each branch carries some unused drawing code** for the other two looks' shapes. It should be
  removed once one is chosen.

## Licences

| Item | Licence | Used by |
|---|---|---|
| Phosphor Icons (25 icons only, about 7 kB) | MIT | A, B, C |
| Inter | SIL Open Font License 1.1 | A |
| IBM Plex Sans and Plex Mono | SIL Open Font License 1.1 | B |

All are compatible with open source. Licence texts are in `app/assets/look/` on each branch and
listed in `THIRD_PARTY_NOTICES.md`. Inter's digits were altered to be tabular by default, which its
licence allows; the licence file in the package declares no reserved font name.

## What egui can and can't do

| Area | Finding |
|---|---|
| **Text** | The one real limit. Text is greyscale-smoothed; there is no ClearType-style (LCD) rendering in its paint library, so small text can look a little softer than in native Windows apps. OpenType features are not exposed, which is why Inter's tabular digits had to be built into the font file. Each weight must be loaded as a separate font. Shaping, kerning, hinting control and letter spacing all work |
| **Shadows** | Soft shadows on menus and windows work and are cheap. No inner shadows |
| **Antialiasing** | Clean for lines, rounded rectangles, circles and rounded images |
| **Custom widgets** | Full freedom. Layer rows, histogram, tiles and marks were all redrawn without trouble |
| **Built-in widgets** | The awkward part. egui's slider paints its rail and idle handle in one colour and ties handle size to widget height, which is why the handles are rings. A fully custom slider is a small, contained job |
| **Animation** | Simple fades and value easing are built in. Choreographed transitions would be hand-written |
| **Icons** | An icon font works well and costs about 7 kB. Single colour only |
| **Gradients** | Basic only, through hand-built shapes |

**Verdict:** a really good result is reachable in egui. What made the current look weak was the
styling choices, not the toolkit, and these three changed it with no speed cost.

**If text sharpness bothers you on your monitor**, that is the one thing styling can't fix. The fix
would be replacing only the text drawing (for example with a GPU text library inside the existing
renderer), not the toolkit. A rewrite is not justified by anything found here.

## Ranking (my opinion, from screenshots)

1. **A, Darkroom.** Best fits the purpose: nothing in the window competes with or tints the data.
2. **B, Instrument.** The strongest character, and its fixed-width numbers suit measurement work.
   A good second, and its number styling could be borrowed into A.
3. **C, Studio.** The most comfortable to read and the best-founded surround in principle, but the
   bright panels take the most attention away from the image.
