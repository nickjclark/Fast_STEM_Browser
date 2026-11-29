# Interface pass, early 29 Nov 2026

Every label, button, menu item, tooltip and message the program shows, checked against the
wording rules (bare labels, plain words, no caveats or explanations, one name for one thing,
British spelling), and the Help window against what the keys do. The window wasn't opened: what
needs looking at is listed for Nick below.

## Changed (commit `7b1ae72`)

Explanations and caveats taken out of Noise2Void's tooltips and the add-on panel; the menus in
sentence case (Open folder..., Open file..., Type a path, Open recent, Keyboard shortcuts...); the
Help window lists what the keys do (Left and Right step views too, Esc puts a measuring tool away,
double-click fits); "graphics card" rather than "GPU"; "Working..." in one form; "region 512 × 512
px" with the multiplication sign; Show on FFT; Copy values; From file (Set scale); Remove for the
add-on; "No images" for an empty folder; short tooltips on the eye, ×, the order and aperture
buttons. Bragg's Rectangle said "Second spot not in line with the first" when it was in line.

## Left for Nick

Not renamed, because saved settings are stored under these names and older files would lose
them: the filters' setting names. The window shape is "Window" (Median, Despike), "Search area"
(Non-local means), "Shape" (Local entropy, whose "Window" is a size) and "Patch shape" with
"Round" (Patch-PCA); Non-local means has "Patch" and "Search" where Patch-PCA has "Patch size".
One name each would need the saved names mapped.

Judgement calls:
- Video processing's Stop becomes Resume: Pause and Resume would say what it does.
- Bragg's list says "Hex" and "Rect" where its tools say "+ Hexagon" and "+ Rectangle" (the row
  is already crowded).
- The browser's name box says "Filter", beside the image's "Filters" (Info's says "Search").
- A missing pixel size is "uncalibrated" (browser filter), "not calibrated" (status bar),
  "Unknown scale" (scale bar, Nick's words) and "No pixel size" (Set scale); the pixel size is
  written "/px", "per pixel", "a pixel" and "nm per pixel".
- "Swap", "Swap with the FFT" and "Swap with the main area" for one action; "Reset" and "Reset
  view".
- "Fit" and "1:1" on the bar are "Fit to window" and "Actual pixels" in the menu.
- Set scale's "All like it in this folder".
- 4D's Guess (it guesses the probe's aberrations).
- "Could not ..." and "Can't ..." both appear in messages.
- Filter failures that reach the user in the program's own words ("it gave 3 values for a 4 x 4
  image", "it produced no final result") and three forms of "crashed".
- Exported pictures write "1/nm" and "deg" where the window shows "/nm" and "°".

A Mac question: on a Mac the key marked delete is Backspace, which the viewer takes as Back (up
a folder); deleting a measurement listens for forward delete (fn+delete). To try on the Mac.

To judge by looking:
1. The tools bar with the view bar and filter menus, and in 4D with four more menus: crowded at
   normal widths?
2. A Bragg list row has about 12 small controls on one line: readable?
3. A filter's error text is cut short before Run and ×: can long errors be read?
4. The FFT's corner buttons (10.5 pt on a dark fill) and Swap: legible?
5. Hints in the faintest text colour ("Drag on the image", the Limit line) in the light theme.
6. The 4D progress box over the bottom left of the image, and "Unknown scale" at 17 pt.
7. The browser's "3 ch" and "10 fr" badges.
8. The save progress and message boxes at the bottom centre: do they cover the status bar?
9. The settings folder is called `stem_browser_proto` (Settings › Folder): rename it? That moves
   existing settings.
