# Step 4: the window application audit

From `docs/archive/audit_2026-11-23_app.md`. Each fix gets its own commit and, where the logic can run without the window, an automated test. The look, the panels, the tools bar, the menus, and the behaviour of the peak mask, radial filter, ABSF and Wiener are not changed here.

**Before:** on the main screen a picture or a number can be wrong while its label looks right, and a few cases crash the window, lose the view or keep the processor busy.

## Plan

Each finding was read against the current code first. All 21 are still there, and none has been shown to be wrong so far. "Reproduce" below says how each one is tried before it is fixed.

| # | Problem | Intended fix | How it will be checked |
|---|---|---|---|
| 1 | Videos over 256 frames stop moving on screen | Ask the graphics card for its real limit. A frame past what the card can hold is drawn on its own, so the picture is always the frame asked for. A note appears only if that can't be done | Reproduce on a generated 300-frame series. Test of how many frames fit. Real run on frames past 256 |
| 2 | Before FFT can be another channel's | One function makes the identity of the file's own pixels, always with file, channel and frame | Failing test first |
| 3 | A click on an FFT that is still the previous image gives a wrong d-spacing | Remember which image and frame each FFT on screen belongs to, and ignore clicks unless it is the current one | Test of the rule |
| 4 | Marking a spot on the residual uses an old Before FFT | Use the Before FFT of the current image, or ignore the click until it is ready | Test of the choice |
| 5 | A comparison shows the wrong picture under its label while waiting | Never draw the original as After or Residual. Keep a quick preview until the full result is on the GPU. Say so while the previous picture is still up | Tests of the side's rules. Real run |
| 6 | Comparisons don't say a slow layer hasn't run or is only a preview | The same notes as the final image, in the pane's label | Test of the wording rule |
| 7 | After FFT takes its contrast from an old FFT | Take it from the current Before FFT, worked out when needed. Until it is there, use After's own | Test of the choice |
| 8 | Tool window shows and picks spots on the wrong frame | With the tool window open, the frame is copied when moved to. During playback the window says it is waiting for a pause | Real run. Test of the decision |
| 9 | A cancelled FFT asked for again is lost | A job already told to stop no longer counts as running, so the new request is queued | Failing test first, repeated under load |
| 10 | A refusal from the graphics card ends the program | Install a handler. Never make a texture larger than the card allows. If memory runs out, keep fewer frames on the card | Real run on a series wider than 8,192 px with a layer on |
| 11 | Deleting a running slow layer leaves it running | Stop that image's slow runs when no layer is left on | Failing test first |
| 12 | FFT doesn't say when it is out of date | The caption says so | Test of the rule |
| 13 | Residual contrast markers in the wrong place | Place them from the range each histogram really covers | Failing test first |
| 14 | Filtering or sorting loses the image, and Refresh changes channel | Keep the selection by file, not by position | Test of the decision |
| 15 | Window redraws constantly on an unreadable file | The read-ahead queue only counts as work while an image is being drawn | Real run counting redraws |
| 16 | Heavy work on the window's thread | Only if small: use all cores for the shrunk copies. The frame copy stays | Timing test |
| 17 | Arrow keys stuck after jumping to an unreadable file | Clear the layer selection on such a file | Test of the decision |
| 18 | Save and Copy silent while a series is being read | Say so in the save message line | Test of the decision |
| 19 | Log-polar stays on "Working out…" for very narrow images | Say why there is no picture | Failing test first |
| 20 | Waiting playback redraws constantly | Wait for the wake-up, with a slow retry | Test of the decision |
| 21 | Linux: a relative `XDG_CONFIG_HOME` is accepted | Ignore it, as the cache folder does | Test |

## Progress

- **9 (lost FFT).** Moving to another image and straight back while an FFT is working no longer leaves the previous FFT up. A job that has been told to stop no longer counts as running, so asking for it again queues it. Reproduced first: a test that holds the job while it is stopped and asked for again never got its result. With the fix it passed 2,118 repeated runs, six copies at once, with no failure.
- **21 (Linux settings folder).** A relative `XDG_CONFIG_HOME` is now ignored, as it already was for the thumbnail folder, so settings can't land in whatever folder the viewer was started from. Checked: a test for each system. Not run on Linux.
- **Extra: the "slider is being dragged" flag (from the extensibility review).** The flag was cleared only while the Layers section was drawn. If it stayed set, slow layers would not start and video runs would stay stopped. In today's layout it can't stick, because the Layers section is drawn every frame, including when a row closes or the tool window is used. It would stick as soon as a redesign can hide that section. It is now cleared once a frame before any control is drawn, so it no longer depends on the layout. Checked: a small test of the clearing. The stuck state itself could not be reproduced, for the reason above.
- **2 (Before FFT of another channel).** The identity of the file's own pixels now comes from one function, always with file, channel and frame, so Before, Residual and Split FFT can no longer pick up another channel's FFT. Reproduced first: a test gave the same identity for two channels of one file. Not tried by hand on a real multi-channel file yet.
- **3, 4, 7, 12 (an FFT that is no longer current).** Each FFT on screen now remembers which image and frame it is of.
  - **3:** a click on an FFT still showing an earlier image or frame does nothing, so it can't store a wrong d-spacing.
  - **4:** on a residual, spots are looked for in the Before FFT of the current image. Until that is ready the click does nothing.
  - **7:** After takes its contrast from the current image's Before FFT, which is now worked out when After needs it. Until it arrives, After uses its own limits, so the contrast can shift slightly when it lands. The log-polar view does the same.
  - **12:** the caption adds "still the previous image or frame". It appears at once during playback or while an arrow key is held, and otherwise after 0.3 s, so a quick FFT doesn't make it flicker.
  - Checked: tests of each rule. These were confirmed by reading the code and were not reproduced in the running window. The caption's look needs Nick's eye.
- **5, 6 (what a comparison shows while it waits).**
  - The original image no longer stands in for After or Residual, or for their FFTs. Until a result arrives the pane says "Working out…". If the run was stopped first it says "Not worked out: stopped".
  - A quick preview stays up, with its contrast, until the full result has reached the graphics card.
  - Before on the lowest layer is the file's own image, so it now follows the frame at once.
  - After moving frame or selecting another layer, the last picture stays and its label says "working: still showing the previous result".
  - The label also says when the picture is a quick preview, and gives a slow layer's state, such as "Patch-PCA has not run on this frame". A slow layer stopped before its first result now says it has no result.
  - Checked: tests of each rule. Real window, off-screen: Residual on the WS2 image with ABSF drew with its plain label once finished. The waiting states were not caught on screen, and how the labels look needs Nick's eye.
- **1, 10 (long videos and what the graphics card refuses).**
  - The viewer now asks the card for its real limit on frames (2,048 on this PC, up from 256). A frame past what the card holds, because of that limit or the 2 GB per image, is copied out and drawn on its own, so the picture is always the frame asked for. Only a series too wide or tall for one texture and also past the limit still can't show that frame: it then says "Frame N doesn't fit on the graphics card: showing frame M".
  - Anything the card refuses no longer ends the program: the status line says "The graphics card refused part of this image". A processed video frame over the 8,192 px limit is drawn from a reduced copy. If the card runs out of memory for a long series, fewer frames are kept on it and the rest are drawn one at a time.
  - Reproduced first, on generated files: frames 256, 271 and 300 of a 300-frame series were pixel-identical on screen, and a 9,000 px wide series with a layer ended the program with a texture size error.
  - After the fix, in the real window off-screen: frames past 256 each show their own picture. With the limit forced down to 100 frames, frames 251 and 300 were pixel-identical to the normal view. Playback ran from frame 236 to 296 across the limit, with and without that forced limit. The 9,000 px series opens with a layer on. Tests cover how many frames fit and the reduced copy.
  - Not exercised: a real out-of-memory refusal from the card.
- **11 (slow layer left running).** Deleting or switching off the only layer now stops its Patch-PCA run on that image, instead of leaving it using the processor with no Stop button. A run on another image is left alone. Switching the layer back on doesn't restart it: its row offers Run, and the label says if it has only a quick result or none. Reproduced first: a test found the run still going 3 s after the layer was removed.
- **19 (log-polar on very narrow images).** The pane now says "No log-polar view: this image is too narrow" instead of staying on "Working out…". While a new log-polar picture is on its way, the old one keeps the axes of the FFT it was made from, its caption says it is the previous image or frame, and clicks on it are ignored. Checked: a test, and the real window off-screen on a 2000 x 4 px image and on the WS2 image with ABSF.
- **13 (residual contrast markers).** The two markers now sit where their values really are on each histogram: at the edges for the FFT residual at the default setting, and at the true positions on the image residual's own range. Dragging a marker sets the limit it shows. Checked: tests of the positions and of dragging. How they look needs Nick's eye.
- **14 (losing the image or its channel).** Pressing Newest or typing in the filter now stays on the selected file while it is still listed. Refresh and Subfolders keep the channel you were on. If the filter hides the selected file, it is still deselected and the image goes, because the list has nothing to show as selected. Reproduced first in the real app: Refresh went from channel 2 to channel 1, and Newest dropped the selection. Both now hold, on the real multi-channel EMD and generated files.
- **15, 20 (redrawing for nothing).** With an unreadable file selected, the window no longer redraws constantly. Measured in the real app over 5 s while idle: about 2,400 redraws a second before, none after. Playback waiting for a frame from a stopped or failed run now checks four times a second instead of about 125, and a frame on its way to the graphics card is still picked up at once. Playback across frame 256 was run again afterwards. The wait in 20 is checked by a test only.
- **17 (arrow keys stuck).** Landing on an unreadable or online-only file now clears the layer selection, so Left and Right go back to moving between images. Checked in the real app: with a layer selected, End to an unreadable file and then Left twice moved to the two files before it.
- **18 (Save and Copy while a series is read).** Ctrl+S, Save and Copy now say "This series is still being read. Save and Copy work once all its frames have arrived." instead of doing nothing. Checked: a test of the rule. Not seen in the window, because the message only appears during the moment a series is arriving.
- **8 (tool window on the wrong frame).** With the tool window open, moving to another frame now gives it that frame's pixels and asks for the layer's output, so its tabs and its Bragg spots belong to the frame shown. During playback it says "Playing: this view updates when the video is paused" and takes no clicks, because copying every frame would hold up playback. Reproduced first in the real window: on a 300-frame series the tool's picture stayed pixel-identical on frames 1 and 201. After the fix it changes with the frame, matches a window opened on that frame, and is right again after pausing playback.
- **16 (heavy work on the window's thread), in part.** The shrunk copy of a very large result now uses all cores: on an 8192 x 8192 image, about 38 ms fell to about 9 ms, with identical pixels (three runs, and a test on odd sizes and several frames). Left as it was: copying the whole frame on the window's thread when moving frames while comparing or with a slow layer. Moving it needs the restructuring under separate review.

## Outcome

None of the 21 findings was wrong. The "How it was checked" column says how far each one was really tried.

| # | Status | How it was checked | Commit |
|---|---|---|---|
| 1 | Fixed | Reproduced in the real window. Frames past 256 now differ, and playback crosses them. Test of how many frames fit | 4a06179 |
| 2 | Fixed | Failing test first | d5e7abf |
| 3 | Fixed | Test of the rule. Not reproduced in the window | 0c41a12 |
| 4 | Fixed | Test of the choice. Not reproduced in the window | 0c41a12 |
| 5 | Fixed | Tests of each rule. The finished view was seen in the window, the waiting states were not | 05e0d68 |
| 6 | Fixed | Test of the wording rule. Not seen in the window | 05e0d68 |
| 7 | Fixed | Follows the same rule as 3. Not reproduced in the window | 0c41a12 |
| 8 | Fixed | Reproduced in the real window, and right after the fix, also after pausing playback | 7ba9b3a |
| 9 | Fixed | Failing test first, then 2,118 repeated runs with six copies at once | d9ba17a |
| 10 | Fixed | Reproduced: a 9,000 px series with a layer ended the program, and now opens. A real out-of-memory refusal was not tried | 4a06179 |
| 11 | Fixed | Failing test first | a92675f |
| 12 | Fixed | Test of the rule. How the caption looks needs Nick | 0c41a12 |
| 13 | Fixed | Tests of the positions and of dragging | 0a472df |
| 14 | Fixed, one case left | Reproduced in the real app, and right after the fix. A file hidden by the filter is still deselected | bac9e93 |
| 15 | Fixed | Measured in the real app: about 2,400 redraws a second while idle, now none | 6345b31 |
| 16 | Partly fixed | Shrunk copy about 38 ms to 9 ms, identical pixels. The frame copy stays | ae3a448 |
| 17 | Fixed | Real app: End to an unreadable file, then Left, moves between files | efefca7 |
| 18 | Fixed | Test of the rule. Not seen in the window | 715e5b8 |
| 19 | Fixed | Test, and the real window on a 2000 x 4 px image | 2671fcc |
| 20 | Fixed | Test of the rule. Not reproduced | 6345b31 |
| 21 | Fixed | Test for each system. Not run on Linux | a3d2bdc |
| Extra | Made safe | The "dragging" flag can't stick in today's layout, so this was not reproduced. It no longer depends on the layout | 9a0488d |

**After:** all 199 automated tests pass, up from 175, and the Mac check passes. All the test programs passed 270 runs with five copies at once. The app's scripted test of its real controls ran to the end on the WS2 image.

What you will see:

- **Long videos** show every frame, past 256.
- **A comparison** never shows the original under an After or Residual label. Its label says when it is working, a quick preview, or still the previous result, and when a slow layer hasn't run.
- **The FFT** says when it is still the previous image or frame, and ignores clicks until it is current.
- **The tool window** follows the frame on a video, and says it is waiting during playback.
- **Refresh, Newest and the filter** keep your image and channel.
- **A series too wide for the graphics card** opens instead of ending the program.

Left to do or not checked:

- **Decision for Nick (14):** when the filter hides the selected file, the image still goes and any whole-video run stops. Keeping it would mean showing a file the list doesn't contain.
- **16:** moving frames while comparing or with a slow layer still copies the frame on the window's thread. Moving that needs the restructuring under separate review.
- **New cost (8):** with the tool window open, each frame you step to is copied and recalculated on the current frame.
- **7:** After can change contrast slightly when the current Before FFT arrives.
- Needs Nick's eye: the new labels on comparisons, the FFT caption note, the residual markers, the "too narrow" message, and the status line note about the graphics card.
- Not seen in the running window, because they last only a moment: the waiting states of 5 and 6, the click rules of 3 and 4, and the Save message of 18.
- Not exercised: a real out-of-memory refusal from the graphics card. Linux was not compiled or run.
