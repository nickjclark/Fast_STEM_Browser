//! Cancel and progress for long calls.

use std::fmt;

/// Why a call did not finish.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The caller asked it to stop.
    Cancelled,
    /// The input or settings cannot be used. The text is for the user.
    Invalid(String),
    /// The data source failed to deliver data.
    Source(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cancelled => write!(f, "stopped"),
            Error::Invalid(s) | Error::Source(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for Error {}

type StopFn<'a> = &'a (dyn Fn() -> bool + Sync);
type ReportFn<'a> = &'a (dyn Fn(&'static str, f64) + Sync);

/// How a long call is cancelled and how it reports progress.
///
/// To connect a viewer layer:
/// `Control::new(&|| cx.stop.stale(), &|_, f| cx.report(f))`.
#[derive(Clone, Copy)]
pub struct Control<'a> {
    stop: Option<StopFn<'a>>,
    report: Option<ReportFn<'a>>,
    /// The part of the overall 0..1 progress that this stage covers.
    span: (f64, f64),
}

impl<'a> Control<'a> {
    /// No cancel and no progress.
    pub fn none() -> Self {
        Control { stop: None, report: None, span: (0.0, 1.0) }
    }

    pub fn new(stop: StopFn<'a>, report: ReportFn<'a>) -> Self {
        Control { stop: Some(stop), report: Some(report), span: (0.0, 1.0) }
    }

    /// `Err(Cancelled)` once the caller has asked to stop.
    #[inline]
    pub fn check(&self) -> Result<(), Error> {
        match self.stop {
            Some(s) if s() => Err(Error::Cancelled),
            _ => Ok(()),
        }
    }

    /// Report progress through the current stage, 0 to 1.
    pub fn report(&self, stage: &'static str, fraction: f64) {
        if let Some(r) = self.report {
            let (a, b) = self.span;
            r(stage, a + (b - a) * fraction.clamp(0.0, 1.0));
        }
    }

    /// The same control, mapping 0..1 onto part of this control's range.
    pub fn part(&self, from: f64, to: f64) -> Control<'a> {
        let (a, b) = self.span;
        Control { stop: self.stop, report: self.report, span: (a + (b - a) * from, a + (b - a) * to) }
    }
}
