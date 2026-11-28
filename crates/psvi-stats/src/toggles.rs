//! Runtime toggles in the reference's file format (`common/runtimeToggles.h`).
//!
//! The file holds `name=0|1` lines. A name's value is decided by the first line that starts
//! with `name=`: `1` if the character after `=` is `1`, else `0`; no such line (or no file)
//! is -1 ("default"). The reference re-reads the file at most every 250 ms inside `Find`; here
//! the caller drives [`Toggles::tick`] (for example once per frame) and stages read a
//! [`ToggleSnapshot`] taken at that tick, so a frame sees one consistent set of values and the
//! lookup takes no lock.

use std::path::{Path, PathBuf};
use std::sync::Arc;

/// `Find` of runtimeToggles.h (lines 39-63) on a file text: 1, 0, or -1 when no line starts with
/// `name=`.
pub fn find_toggle(text: &str, name: &str) -> i32 {
    let key = format!("{name}=");
    let bytes = text.as_bytes();
    let mut pos = 0;
    while let Some(off) = text.get(pos..).and_then(|t| t.find(&key)) {
        let at = pos + off;
        if at == 0 || bytes[at - 1] == b'\n' {
            return i32::from(bytes.get(at + key.len()) == Some(&b'1'));
        }
        pos = at + key.len();
    }
    -1
}

/// The toggle values of one tick.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToggleSnapshot {
    text: Arc<str>,
    enabled: bool,
}

impl ToggleSnapshot {
    /// A snapshot of the given file text (tests, replays).
    pub fn from_text(text: &str) -> Self {
        Self {
            text: text.into(),
            enabled: true,
        }
    }

    /// 1 or 0 as the file says, -1 without a line for `name` or without a toggle file.
    pub fn find(&self, name: &str) -> i32 {
        if !self.enabled {
            return -1;
        }
        find_toggle(&self.text, name)
    }

    /// `Get`: true only for an explicit `name=1`.
    pub fn get(&self, name: &str) -> bool {
        self.find(name) == 1
    }

    /// The value, or `default` when the file does not mention it (`walker_guard` style).
    pub fn get_or(&self, name: &str, default: bool) -> bool {
        match self.find(name) {
            -1 => default,
            v => v == 1,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// The toggle file reader. Owned by the context; no thread, no global.
#[derive(Debug)]
pub struct Toggles {
    path: Option<PathBuf>,
    interval_s: f64,
    next_s: Option<f64>,
    current: ToggleSnapshot,
}

impl Toggles {
    /// Reference re-read interval (runtimeToggles.h:44).
    pub const DEFAULT_INTERVAL_S: f64 = 0.25;

    /// `path`: the toggle file (the reference takes it from `KYTY_TOGGLE_FILE`; the caller reads
    /// whatever setting it uses). `None` or empty: toggles off, every lookup is -1.
    pub fn new(path: Option<&Path>) -> Self {
        let path = path
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf);
        let enabled = path.is_some();
        Self {
            path,
            interval_s: Self::DEFAULT_INTERVAL_S,
            next_s: None,
            current: ToggleSnapshot {
                text: "".into(),
                enabled,
            },
        }
    }

    pub fn with_interval(mut self, seconds: f64) -> Self {
        self.interval_s = seconds.max(0.0);
        self
    }

    pub fn enabled(&self) -> bool {
        self.path.is_some()
    }

    /// Re-reads the file when the interval has passed since the last read (`now_s` is the
    /// caller's clock in seconds). Returns the new text when it changed (the reference prints
    /// `Runtime toggles: <text>` then). A missing or unreadable file reads as empty, as in the
    /// reference.
    pub fn tick(&mut self, now_s: f64) -> Option<&str> {
        let path = self.path.as_ref()?;
        if self.next_s.is_some_and(|n| now_s < n) {
            return None;
        }
        self.next_s = Some(now_s + self.interval_s);
        let bytes = std::fs::read(path).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        if *text != *self.current.text {
            self.current = ToggleSnapshot {
                text: text.as_ref().into(),
                enabled: true,
            };
            return Some(&self.current.text);
        }
        None
    }

    /// The values as of the last tick (cheap clone).
    pub fn snapshot(&self) -> ToggleSnapshot {
        self.current.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_semantics() {
        let t = "exact=1\npred_off=0\nwalker_guard=0\nxexact=1\n";
        assert_eq!(find_toggle(t, "exact"), 1);
        assert_eq!(find_toggle(t, "pred_off"), 0);
        assert_eq!(find_toggle(t, "walker_guard"), 0);
        assert_eq!(find_toggle(t, "missing"), -1);
        // "xexact=1" does not start a line for "exact"; only line starts count.
        assert_eq!(find_toggle("xexact=1\n", "exact"), -1);
        // First line wins; anything but '1' is 0; "=10" reads its first char.
        assert_eq!(find_toggle("a=0\na=1\n", "a"), 0);
        assert_eq!(find_toggle("a=2", "a"), 0);
        assert_eq!(find_toggle("a=10", "a"), 1);
        assert_eq!(find_toggle("a=", "a"), 0);
        assert_eq!(find_toggle("", "a"), -1);
    }

    #[test]
    fn off_without_path() {
        let mut t = Toggles::new(None);
        assert!(t.tick(0.0).is_none());
        assert_eq!(t.snapshot().find("a"), -1);
        assert!(!t.snapshot().get("a"));
        assert!(t.snapshot().get_or("a", true));
    }
}
