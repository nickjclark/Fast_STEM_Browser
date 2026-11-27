# Step 3: stalls, lost work and smaller bugs

From `docs/archive/review_2026-11-23.md`, sections B and C. B7, B8 and section D are not part of this step.
Each fix gets its own commit and, where the logic can run without the window, an automated test.

**Before:** opening or playing a long video can hold up the window, a save can be lost or left
stuck, and several smaller bugs show the wrong thing.

## Plan

Each finding was checked against the code first. All 13 are still present.

| # | Problem | Intended fix | How it will be checked |
|---|---|---|---|
| B1 | Opening a video freezes the window while up to 2 GB goes to the GPU | Copy the first frame at once and the rest a slice per screen refresh. Show frames as they arrive, say so when the frame asked for isn't there yet, and let playback wait for it | Test of the pacing rules. Real run on a generated stack, measuring the longest frame. How it looks needs Nick |
| B2 | Playback copies each frame on the window's thread | With no layers on, don't copy the frame at all: nothing uses it | Test of the decision. With a slow layer that isn't running on the whole video, the copy stays, because that frame is being recalculated |
| B3 | Saving the original of a very large series can crash the app | Check the size first and ask for the memory in a way that can fail, then stop with a message | Test with an impossible size and with a limit. Real file saved as before |
| B4 | Closing the window during a save kills it and leaves a `.partial` file | Closing asks: keep saving, or stop and close. If the app exits anyway, it cancels the save and waits briefly so the temporary file is removed | Real run: close a running save, check the program ends and no `.partial` is left |
| B5 | A crash inside a save leaves the save UI stuck | Catch the crash, report it as a failed save, and treat a vanished worker the same way | Test with a forced crash |
| B6 | Video, preview and save cancel each other through the mains filter's single job | One job per input. A job is stopped only when nobody is waiting for it | Test: a second request leaves the first running and both finish |
| C1 | A file changing on disk leaves the view on "Reading…" | Ask for the changed file to be read again | Test of the decision |
| C2 | With newest-first sorting, following the newest selects the oldest | Follow the true newest position for the sort order | Test |
| C3 | Newer Velox files get repeated detector names for channels | Read the names from the newer file layout too. If a name is still repeated, add the detector | Test, and real old and new layout files |
| C4 | Older Velox files lose their display metadata when saved | Read it from where older files keep it | Real old and new layout files |
| C5 | Settings path prefers `LOCALAPPDATA` on every OS and ignores `XDG_CACHE_HOME` | Choose the folder by operating system | Test |
| C6 | Copy image may paste nothing on Linux | Keep the clipboard open after copying on Linux | Compiling only: there is no Linux build here |
| C7 | `build_share.ps1` leaves settings in the terminal and its name check is case-sensitive; neither script uses `--locked` | Restore the settings, ignore case, add `--locked` | Run the script against a stand-in for `cargo`. The Mac script is checked by reading only |

## Progress

- **B4, B5 (saving).** Closing the window during a save now asks: keep saving, or stop and close. A crash inside a save shows as a failed save, and Save works again afterwards. Checked: tests of the crash handling and of the close decision. Real run: a close message sent to the viewer during a 671 MB save ended it in 0.3 s and left no temporary file. That run uses the route for scripted saves, which stops without asking, so the question window itself has not been seen.
- **B3 (very large saves).** Saving the original of a series too large for the memory now stops with a message such as "it needs 500.0 GB of memory and 94.5 GB is available", instead of ending the program. Checked: a test of the limits. Real run: a small file declaring a 500 GB series, saved through the app, gave that message and wrote nothing. A save that fits is limited by what is free at the time, and 512 MB is kept back for the rest of the program.
- **B6 (filters cancelling each other).** The mains filter is the only filter that kept one job for everyone. Now the window, a video run and a save each get their own measurement, and one is stopped only when nothing is waiting for it. Save no longer reports "Cancelled" because the view moved on. Checked: tests that a new image leaves a waited-for job running, stops an unwanted one, keeps at most two finished results, and that four requests at once all finish. Not tried in the running app with a real video.
- **C1, C2 (following a folder).** A selected file that changes on disk is read again instead of staying on "Reading…". With newest-first sorting, staying on the newest file now follows the true newest. Checked: tests of both decisions. Not tried with a file really changing while the viewer is open. Layers on a file that changes are not carried over, because the viewer treats the changed file as a new image.
- **C3, C4 (Velox names and metadata).** Channels of newer Velox files now show the names Velox gives them (C, Sn, O, Ref DF-S). If several images share a name, the detector is added, as in "C (Zebra)" and "C (UltraX)", and anything still repeated is numbered, as in "DF-S 1". Saves of older files now keep their display metadata. Checked: tests of the naming, and three real files, one older and two newer, read through the engine. The names in the window need Nick's eye.
- **C5 (thumbnail folder).** The optional thumbnail folder now follows the operating system: `LOCALAPPDATA` on Windows, `~/Library/Caches` on a Mac, and `XDG_CACHE_HOME` or `~/.cache` on Linux. The settings file already did this. Nothing is written unless thumbnails are turned on. Checked: a test for each system.
- **C6 (Copy image on Linux).** On Linux the viewer now keeps the copied image available after copying, so it can be pasted while the viewer is open. After the viewer closes, it may be gone unless the system has a clipboard manager. Checked by compiling for Windows and Mac only: this PC has no Linux build, so the Linux path has never been compiled or run. Copying was not run on Windows either, to leave this PC's clipboard alone.
- **C7 (build scripts).** `build_share.ps1` now gives the terminal its own settings back, also after a failed build, and finds the user name in any mix of capitals. Both scripts build with `--locked`, so they stop if `Cargo.lock` is out of date. Checked: the Windows script run against a stand-in for `cargo` (good build, refused build, failed build). The app builds with `--locked` for Windows and passes the Mac check with it. The Mac script itself was only checked for valid syntax.
- **B1 (opening a long video).** The first frame goes to the graphics card at once and the rest follow a slice per screen refresh, so the window keeps responding. If you move to a frame that hasn't arrived, the viewer shows the nearest one that has and says "Frame N is still loading: showing frame M". Playback waits for frames that haven't arrived, and the pixel readout follows the frame actually shown. Single images and series up to 64 MB are copied in one go, as before. Measured on a generated 2048 px, 80-frame series (1.3 GB on the GPU), two runs each: the longest frame while opening fell from about 250 ms to about 50 ms, and all frames reached the GPU. Stepping and playing a 1024 px, 40-frame series through the real app showed no frame missing. The badge and the look while frames arrive need Nick's eye.
- **B2 (playback copies).** With no layers on, moving through a video no longer copies each frame on the window's thread. The frame is copied only when a layer is added. Left as it was: with a slow layer that isn't running on the whole video, or while dragging a layer's slider, each new frame is still copied, because that frame is being recalculated. Checked: a test of the decision, and the real-app stepping and playback runs above, which use a layer. Playing with no layers, then adding a layer on a later frame, was checked by reading the code only.

- **Mains filter could hang.** Under load, about 1 run in 1,000 of the Mains test never finished, and the view would stay on "working" until a setting changed. A thread helping with the measurement could pick up the next request, which then waited for the measurement beneath it on the same thread. The measurement now has its own threads. Checked: 8,792 repeated runs with 4 and 8 copies at once and none hung. Before the fix, 2 of 2,697 runs hung.

## Outcome

| # | Status | How it was checked | Commit |
|---|---|---|---|
| B1 | Fixed | Tests of the pacing. Real app: longest frame while opening a 1.3 GB series fell from about 250 ms to about 50 ms | 5125a40, 91edd13 |
| B2 | Partly fixed | Test of the decision. The case with no layers is fixed. The copy stays with a slow layer not run on the whole video, and during a slider drag | 770da49 |
| B3 | Fixed | Test of the limits. Real app: a file declaring 500 GB gave a message and wrote nothing | d991d98 |
| B4 | Fixed | Test of the decision. Real app: closing during a 671 MB save ended it in 0.3 s and left no temporary file | a072439 |
| B5 | Fixed | Test with a forced crash | a072439 |
| B6 | Fixed | Tests of which jobs are stopped, and of four requests at once | fbf7774 |
| C1 | Fixed | Test of the decision | a4ed904 |
| C2 | Fixed | Test of the decision | a4ed904 |
| C3 | Fixed | Tests of the naming, and three real files | 54f679a |
| C4 | Fixed | Three real files | 54f679a |
| C5 | Fixed | Test for each operating system | efd396b |
| C6 | Fixed, not tried on Linux | Compiled for Windows and Mac only | b406630 |
| C7 | Fixed | Windows script run against a stand-in for `cargo`. Mac script: syntax only | 7515c43 |

**After:** all automated tests pass (79), the Mac check passes, and the save round trip passes 17 of 17 checks.

What you will see:

- **Opening a long video** no longer holds up the window. Frames arrive over a moment, and a note says when the one you asked for is still loading.
- **Playing a video with no layers** no longer copies each frame.
- **Closing during a save** asks what to do, and a stopped save leaves no temporary file.
- **A save that can't run** says why, and Save keeps working. This includes an Original too large for the memory.
- **The mains filter** no longer makes a save report "Cancelled" or restart when the view moves.
- **A file changing on disk** is shown again once it settles, and following the newest file works with either sort order.
- **Newer Velox files** show their real channel names, and saves of older ones keep their display metadata.

Left to do or not checked:

- B2: with a slow layer not run on the whole video, or while dragging a layer's slider, each new frame is still copied on the window's thread. That frame is being recalculated, and moving the copy off that thread needs the restructuring in section D.
- C6 has never been built or run on Linux. Copy image was not run on Windows either, to leave this PC's clipboard alone.
- Needs Nick's eye: the close-during-save question, the "still loading" note, and the channel names in the window.
- Not tried in the real app: a file really changing while it is open, the mains filter during a real video and save, and adding a layer after playing with none.
- Opening a long video still has one frame of about 50 ms, measured on this PC with a fast graphics card. A slower card will take longer.
- `docs/viewer.md` still says With layers saves only the frames the viewer has read. Step 1 changed that, and this step left the line alone.
