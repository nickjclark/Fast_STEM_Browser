//! Running 4D work in the background, with its progress.

use super::*;

/// Run heavy 4D work (holding, PCA, NMF, SSB, the 4D filters) in the heavy lane, so the window's
/// own parallel work (drawing patterns, detector images) never waits behind it. Everything
/// parallel inside `work` stays on its threads.
pub fn in_background<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    in_background_with(None, work)
}

/// As [`in_background`], reporting how far it has got into `progress` (see [`report`]).
pub fn in_background_with<R: Send>(progress: Option<std::sync::Arc<Progress>>, work: impl FnOnce() -> R + Send) -> R {
    crate::lanes::install(crate::lanes::Lane::Heavy, move || {
        CURRENT.with(|c| *c.borrow_mut() = progress);
        let r = work();
        CURRENT.with(|c| *c.borrow_mut() = None);
        r
    })
}

/// Run work the window is waiting to show (a detector's image, the centre of mass) in the
/// picture lane, apart from the heavy 4D work, so it never waits behind it.
pub fn for_the_view<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    crate::lanes::install(crate::lanes::Lane::Picture, work)
}

/// A way to report on the background job on this thread from any thread: inside a parallel loop
/// `report` reaches nothing, as the job's progress is kept per thread (SSB's bar sat at 0 %).
pub fn reporter() -> impl Fn(f32, &str) + Send + Sync {
    let p = CURRENT.with(|c| c.borrow().clone());
    move |frac: f32, what: &str| {
        if let Some(p) = &p {
            p.set(frac, what);
        }
    }
}

/// Report how far the background job on this thread has got, if it is being watched.
pub fn report(frac: f32, what: &str) {
    CURRENT.with(|c| {
        if let Some(p) = &*c.borrow() {
            p.set(frac, what);
        }
    });
}
