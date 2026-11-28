//! Locating the store and recipes files in a pipeline-cache directory without naming the title:
//! the directory holds `<title><variant>.shaders` and `<title>.recipes`.

use std::path::{Path, PathBuf};

fn find_ext(dir: &Path, ext: &str) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == ext))
        .collect();
    v.sort();
    v.into_iter().next()
}

/// The `.shaders` file: `path` itself if it is a file, else the first `*.shaders` in the directory
/// (or in its `_PipelineCache` subdirectory).
pub fn store_file(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    find_ext(path, "shaders").or_else(|| find_ext(&path.join("_PipelineCache"), "shaders"))
}

/// The `.recipes` file next to the store.
pub fn recipes_file(path: &Path) -> Option<PathBuf> {
    let dir = if path.is_file() {
        path.parent()?.to_path_buf()
    } else {
        path.to_path_buf()
    };
    find_ext(&dir, "recipes").or_else(|| find_ext(&dir.join("_PipelineCache"), "recipes"))
}
