//! A setting that is either a value or `Auto`.

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Setting<T> {
    #[default]
    Auto,
    Value(T),
}

impl<T: Copy> Setting<T> {
    /// The value, or what `auto` computes when the setting is `Auto`.
    pub fn or_auto(self, auto: impl FnOnce() -> T) -> T {
        match self {
            Setting::Auto => auto(),
            Setting::Value(v) => v,
        }
    }
    pub fn is_auto(self) -> bool {
        matches!(self, Setting::Auto)
    }
}

impl<T> From<T> for Setting<T> {
    fn from(v: T) -> Self {
        Setting::Value(v)
    }
}
