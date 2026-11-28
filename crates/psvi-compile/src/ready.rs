//! [`ReadyCell`]: a value that becomes ready exactly once. Pollable without blocking
//! ([`ReadyCell::try_get`], one atomic load when not ready) and waitable without polling
//! ([`ReadyCell::wait`], a condition variable).

use crate::sync::{AtomicBool, Condvar, Mutex, Ordering, lock};

pub struct ReadyCell<T> {
    ready: AtomicBool,
    value: Mutex<Option<T>>,
    cv: Condvar,
}

impl<T> Default for ReadyCell<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> ReadyCell<T> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ready: AtomicBool::new(false),
            value: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    /// Whether the value is set (never goes back to false).
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// Sets the value. Returns it back as `Err` if the cell was already set (exactly-once).
    pub fn set(&self, v: T) -> Result<(), T> {
        let mut g = lock(&self.value);
        if g.is_some() {
            return Err(v);
        }
        *g = Some(v);
        self.ready.store(true, Ordering::Release);
        drop(g);
        self.cv.notify_all();
        Ok(())
    }
}

impl<T: Clone> ReadyCell<T> {
    /// The value if ready; never blocks on a pending value.
    pub fn try_get(&self) -> Option<T> {
        if !self.is_ready() {
            return None;
        }
        lock(&self.value).clone()
    }

    /// Blocks until the value is set.
    pub fn wait(&self) -> T {
        let mut g = lock(&self.value);
        loop {
            if let Some(v) = g.as_ref() {
                return v.clone();
            }
            g = match self.cv.wait(g) {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
        }
    }

    /// Blocks until set or `timeout` elapsed.
    #[cfg(not(loom))]
    pub fn wait_timeout(&self, timeout: std::time::Duration) -> Option<T> {
        let deadline = std::time::Instant::now() + timeout;
        let mut g = lock(&self.value);
        loop {
            if let Some(v) = g.as_ref() {
                return Some(v.clone());
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return None;
            }
            g = match self.cv.wait_timeout(g, deadline - now) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
    }
}
