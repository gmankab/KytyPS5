//! Ordered reorder buffer: workers insert results out of order under a sequence number, one
//! consumer takes them strictly in sequence order. Bounded: an insert more than `capacity` ahead of
//! the consumer blocks until the window moves (backpressure). Nothing polls: both sides park on
//! condition variables.
//!
//! Moved here from psvi-sync (the record stage is its only user; stage crates do not depend on
//! each other).

use std::collections::VecDeque;

#[cfg(loom)]
use loom::sync::{Condvar, Mutex, MutexGuard};
#[cfg(not(loom))]
use std::sync::{Condvar, Mutex, MutexGuard};

/// Errors of the reorder buffer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReorderError {
    /// A sequence number below the next one to be taken was inserted.
    #[error("sequence number {seq} is already consumed (next is {next})")]
    StaleSequence { seq: u64, next: u64 },
    /// A sequence number was inserted twice.
    #[error("sequence number {seq} was inserted twice")]
    DuplicateSequence { seq: u64 },
    /// The buffer was closed.
    #[error("closed")]
    Closed,
}

/// Locks a mutex, ignoring poisoning (every critical section moves whole values).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

/// Waits on a condition variable, ignoring poisoning.
fn wait<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match cv.wait(g) {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

struct Inner<T> {
    /// Sequence number of `slots[0]`.
    next: u64,
    /// Window of `capacity` slots, `slots[i]` holds sequence `next + i`.
    slots: VecDeque<Option<T>>,
    closed: bool,
}

/// A bounded reorder buffer. Share it by reference or `Arc`.
pub struct ReorderBuffer<T> {
    inner: Mutex<Inner<T>>,
    /// Signalled when `slots[0]` becomes filled or the buffer is closed.
    ready: Condvar,
    /// Signalled when the window advances or the buffer is closed.
    space: Condvar,
    capacity: usize,
}

impl<T> ReorderBuffer<T> {
    /// A buffer whose window holds `capacity` (at least 1) sequence numbers, starting at `first`.
    #[must_use]
    pub fn new(first: u64, capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let mut slots = VecDeque::with_capacity(capacity);
        slots.resize_with(capacity, || None);
        Self {
            inner: Mutex::new(Inner {
                next: first,
                slots,
                closed: false,
            }),
            ready: Condvar::new(),
            space: Condvar::new(),
            capacity,
        }
    }

    /// Window size.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Inserts `item` under `seq`. Blocks while `seq` is at least `capacity` ahead of the next
    /// sequence to be taken. On error the item is returned with the reason.
    pub fn insert(&self, seq: u64, item: T) -> Result<(), (ReorderError, T)> {
        let mut g = lock(&self.inner);
        loop {
            if g.closed {
                return Err((ReorderError::Closed, item));
            }
            if seq < g.next {
                let next = g.next;
                return Err((ReorderError::StaleSequence { seq, next }, item));
            }
            let off = seq - g.next;
            if off < self.capacity as u64 {
                let off = off as usize;
                if g.slots[off].is_some() {
                    return Err((ReorderError::DuplicateSequence { seq }, item));
                }
                g.slots[off] = Some(item);
                if off == 0 {
                    self.ready.notify_one();
                }
                return Ok(());
            }
            g = wait(&self.space, g);
        }
    }

    /// Takes the item with the next sequence number, blocking until it is inserted. Returns `None`
    /// once the buffer is closed and the next item is missing (items after a gap are dropped).
    pub fn take(&self) -> Option<T> {
        let mut g = lock(&self.inner);
        loop {
            if let Some(item) = g.slots.front_mut().and_then(Option::take) {
                g.slots.pop_front();
                g.slots.push_back(None);
                g.next += 1;
                self.space.notify_all();
                return Some(item);
            }
            if g.closed {
                return None;
            }
            g = wait(&self.ready, g);
        }
    }

    /// Takes the next item if it is already present.
    pub fn try_take(&self) -> Option<T> {
        let mut g = lock(&self.inner);
        let item = g.slots.front_mut().and_then(Option::take)?;
        g.slots.pop_front();
        g.slots.push_back(None);
        g.next += 1;
        self.space.notify_all();
        Some(item)
    }

    /// The next sequence number the consumer will take.
    #[must_use]
    pub fn next_sequence(&self) -> u64 {
        lock(&self.inner).next
    }

    /// Closes the buffer: blocked producers fail with [`ReorderError::Closed`], the consumer drains
    /// the contiguous prefix and then gets `None`.
    pub fn close(&self) {
        let mut g = lock(&self.inner);
        g.closed = true;
        drop(g);
        self.ready.notify_all();
        self.space.notify_all();
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn in_order_out_of_order() {
        let rb = ReorderBuffer::new(10, 4);
        rb.insert(12, 'c').unwrap();
        rb.insert(11, 'b').unwrap();
        assert_eq!(rb.try_take(), None);
        rb.insert(10, 'a').unwrap();
        assert_eq!(rb.take(), Some('a'));
        assert_eq!(rb.take(), Some('b'));
        assert_eq!(rb.take(), Some('c'));
        assert_eq!(rb.next_sequence(), 13);
    }

    #[test]
    fn errors() {
        let rb = ReorderBuffer::new(0, 2);
        rb.insert(0, 1).unwrap();
        assert_eq!(
            rb.insert(0, 2).unwrap_err().0,
            ReorderError::DuplicateSequence { seq: 0 }
        );
        assert_eq!(rb.take(), Some(1));
        assert_eq!(
            rb.insert(0, 3).unwrap_err().0,
            ReorderError::StaleSequence { seq: 0, next: 1 }
        );
        rb.close();
        assert_eq!(rb.insert(1, 4).unwrap_err().0, ReorderError::Closed);
        assert_eq!(rb.take(), None);
    }

    #[test]
    fn close_drains_prefix() {
        let rb = ReorderBuffer::new(0, 4);
        rb.insert(0, 0).unwrap();
        rb.insert(2, 2).unwrap();
        rb.close();
        assert_eq!(rb.take(), Some(0));
        assert_eq!(rb.take(), None);
    }
}
