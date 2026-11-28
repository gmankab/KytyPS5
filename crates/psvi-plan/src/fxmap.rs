//! Integer-keyed maps with the workspace's hot-path hasher (`rustc-hash`; lookups only, nothing
//! iterates a map, so plans stay deterministic).

pub type FxMap<K, V> = rustc_hash::FxHashMap<K, V>;
