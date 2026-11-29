//! The resolve side: the walker's `ImageHeapSource` answered from the heap.
//!
//! Two sources, matching the resolve stage's parallel/serial split:
//! - [`FrozenSource`]: lock-free, read-only answers published at the last batch boundary
//!   ([`Frozen`], one hash lookup per acquisition). A request it does not know (a new view, a
//!   table that changed since) is recorded with no answer; the walk then treats the root as not
//!   resident and the stage redoes the op serially.
//! - [`SerialSource`]: the real [`Mirror`] in op order (`ImageHeap::Acquire`), for serial walks
//!   and the post-pass replay. Each answer it gives is also published for later frozen walks.
//!
//! Both record every acquisition in order (at most [`MAX_WALK_ACQUIRES`] per walk).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use psvi_shader::{ImageHeapRequest, ImageHeapSource, ImageHeapView};
use rustc_hash::FxHashMap;

use crate::mirror::{Answer, Mirror, RequestKey, TableSource, request_key};

/// Most acquisitions one walk records (more: the op must be redone serially).
pub const MAX_WALK_ACQUIRES: usize = 8;

/// One acquisition and what it got (`None`: not resident / unknown to the frozen answers).
#[derive(Clone, Debug)]
pub struct Acquired {
    pub request: ImageHeapRequest,
    pub answer: Option<Answer>,
}

/// Answers by request, as of the last batch boundary (read-only while walks run).
#[derive(Clone, Default)]
pub struct Frozen {
    map: FxHashMap<RequestKey, Answer>,
}

impl Frozen {
    pub fn get(&self, r: &ImageHeapRequest) -> Option<&Answer> {
        self.map.get(&request_key(r))
    }
    pub fn insert(&mut self, r: &ImageHeapRequest, a: Answer) {
        self.map.insert(request_key(r), a);
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    /// Answers whose slot buffers left (views dropped or reallocated) must not be handed out.
    pub fn retain(&mut self, mut keep: impl FnMut(&Answer) -> bool) {
        self.map.retain(|_, a| keep(a));
    }
}

struct Log {
    slots: [OnceLock<Acquired>; MAX_WALK_ACQUIRES],
    next: AtomicUsize,
    overflow: AtomicBool,
}

impl Log {
    fn new() -> Self {
        Self {
            slots: Default::default(),
            next: AtomicUsize::new(0),
            overflow: AtomicBool::new(false),
        }
    }
    fn push(&self, a: Acquired) -> Option<&Acquired> {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(cell) = self.slots.get(i) else {
            self.overflow.store(true, Ordering::Relaxed);
            return None;
        };
        let _ = cell.set(a);
        cell.get()
    }
    fn drain(&mut self, out: &mut Vec<Acquired>) -> bool {
        let n = (*self.next.get_mut()).min(MAX_WALK_ACQUIRES);
        out.extend(self.slots[..n].iter_mut().filter_map(|c| c.take()));
        *self.next.get_mut() = 0;
        !std::mem::replace(self.overflow.get_mut(), false)
    }
}

fn view(a: &Acquired) -> Option<ImageHeapView<'_>> {
    let ans = a.answer.as_ref()?;
    Some(ImageHeapView {
        slots: ans.slots,
        slot_count: ans.slot_count,
        kinds: &ans.kinds,
    })
}

/// Lock-free source over published answers (one per walk; cheap to create).
pub struct FrozenSource<'a> {
    frozen: &'a Frozen,
    log: Log,
}

impl<'a> FrozenSource<'a> {
    pub fn new(frozen: &'a Frozen) -> Self {
        Self {
            frozen,
            log: Log::new(),
        }
    }
    /// The acquisitions in order; `false` if more were made than recorded.
    pub fn drain(&mut self, out: &mut Vec<Acquired>) -> bool {
        self.log.drain(out)
    }
    /// Whether any acquisition missed (the op must be redone with a [`SerialSource`]).
    pub fn missed(&self) -> bool {
        let n = self.log.next.load(Ordering::Relaxed).min(MAX_WALK_ACQUIRES);
        self.log.overflow.load(Ordering::Relaxed)
            || self.log.slots[..n]
                .iter()
                .any(|c| c.get().is_none_or(|a| a.answer.is_none()))
    }
}

impl ImageHeapSource for FrozenSource<'_> {
    fn acquire(&self, request: &ImageHeapRequest) -> Option<ImageHeapView<'_>> {
        let answer = self.frozen.get(request).cloned();
        view(self.log.push(Acquired {
            request: *request,
            answer,
        })?)
    }
}

/// The real heap, in op order (one per walk).
pub struct SerialSource<'a> {
    mirror: &'a Mutex<Mirror>,
    tables: &'a (dyn TableSource + Sync),
    log: Log,
}

impl<'a> SerialSource<'a> {
    pub fn new(mirror: &'a Mutex<Mirror>, tables: &'a (dyn TableSource + Sync)) -> Self {
        Self {
            mirror,
            tables,
            log: Log::new(),
        }
    }
    pub fn drain(&mut self, out: &mut Vec<Acquired>) -> bool {
        self.log.drain(out)
    }
}

impl ImageHeapSource for SerialSource<'_> {
    fn acquire(&self, request: &ImageHeapRequest) -> Option<ImageHeapView<'_>> {
        let answer = match self.mirror.lock() {
            Ok(mut m) => m.acquire(request, self.tables),
            Err(e) => e.into_inner().acquire(request, self.tables),
        };
        view(self.log.push(Acquired {
            request: *request,
            answer,
        })?)
    }
}

/// Publishes answers for frozen walks: the serial side inserts what it acquired, the batch
/// boundary swaps the map in (an `Arc` per batch; readers hold it for their walks).
#[derive(Default)]
pub struct Publisher {
    next: Frozen,
    current: Arc<Frozen>,
}

impl Publisher {
    pub fn note(&mut self, acquired: &[Acquired]) {
        for a in acquired {
            if let Some(ans) = &a.answer {
                self.next.insert(&a.request, ans.clone());
            }
        }
    }
    /// Batch boundary: the answers noted so far become visible; `live` filters answers whose
    /// slot buffers are gone.
    pub fn publish(&mut self, live: impl FnMut(&Answer) -> bool) -> Arc<Frozen> {
        self.next.retain(live);
        self.current = Arc::new(self.next.clone());
        Arc::clone(&self.current)
    }
    pub fn current(&self) -> Arc<Frozen> {
        Arc::clone(&self.current)
    }
}
