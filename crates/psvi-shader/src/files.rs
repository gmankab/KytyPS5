//! Locating the store and recipes files in a pipeline-cache directory without naming the title.
//!
//! The emulator writes `<title><variant>.shaders` and one `<title>.recipes` shared by every
//! variant. The variant suffix is empty for the default code-generation switches, else
//! `-sw<hex switches>` and/or `-loop<limit>` (optionally followed by `-<16 hex digits>`, the one
//! shader the limit applies to); see the translator's `ShaderStore::Variant()`. A directory may
//! hold several variants side by side: the lookup takes the plain `<title>.shaders` unless a
//! variant is asked for (by naming the file itself, or [`locate_store_variant`]), and fails with
//! the candidates listed instead of guessing when the choice is not unique.

use std::path::{Path, PathBuf};

/// The environment variable the tools read the store location from (a pipeline-cache
/// directory or the `.shaders` file itself); named in lookup errors.
pub const STORE_ENV: &str = "PSVI_SHADER_STORE";

/// Why a store or recipes file could not be located.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LookupError {
    /// No matching file; `seen` lists the files with the extension that did not match.
    NotFound {
        dir: PathBuf,
        ext: &'static str,
        seen: Vec<PathBuf>,
    },
    /// Several files match equally well.
    Ambiguous {
        ext: &'static str,
        candidates: Vec<PathBuf>,
    },
}

impl std::fmt::Display for LookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |v: &[PathBuf]| {
            v.iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            LookupError::NotFound { dir, ext, seen } if seen.is_empty() => write!(
                f,
                "no .{ext} file in {} (or its _PipelineCache); set {STORE_ENV} to the \
                 pipeline-cache directory or the .shaders file",
                dir.display()
            ),
            LookupError::NotFound { dir, ext, seen } => write!(
                f,
                "no plain <title>.{ext} in {} (only variants: {}); point {STORE_ENV} at the \
                 .shaders file to use one",
                dir.display(),
                list(seen)
            ),
            LookupError::Ambiguous { ext, candidates } => write!(
                f,
                "several .{ext} files match: {}; point {STORE_ENV} at the .shaders file to choose",
                list(candidates)
            ),
        }
    }
}

impl std::error::Error for LookupError {}

fn list_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == ext) && p.is_file())
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

fn stem(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Splits a store file stem into (title, variant suffix) following the emulator's naming:
/// `-sw<hex>` then `-loop<dec>` then optionally `-<16 hex>`, each part optional.
pub fn split_variant(stem: &str) -> (&str, &str) {
    let mut end = stem.len();
    // `-<16 hex>` only after `-loopN`.
    let mut rest = &stem[..end];
    if let Some(i) = rest.rfind('-') {
        let h = &rest[i + 1..];
        let before = &rest[..i];
        if h.len() == 16
            && h.bytes().all(|b| b.is_ascii_hexdigit())
            && before.rfind("-loop").is_some_and(|j| {
                let d = &before[j + 5..];
                !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
            })
        {
            end = i;
            rest = &stem[..end];
        }
    }
    if let Some(j) = rest.rfind("-loop") {
        let d = &rest[j + 5..];
        if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
            end = j;
            rest = &stem[..end];
        }
    }
    if let Some(j) = rest.rfind("-sw") {
        let h = &rest[j + 3..];
        if !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()) {
            end = j;
        }
    }
    (&stem[..end], &stem[end..])
}

/// The directory to search: `path`, or its `_PipelineCache` subdirectory when `path` itself
/// holds no file with the extension.
fn search_dir(path: &Path, ext: &str) -> (PathBuf, Vec<PathBuf>) {
    let v = list_ext(path, ext);
    if !v.is_empty() {
        return (path.to_path_buf(), v);
    }
    let sub = path.join("_PipelineCache");
    let v = list_ext(&sub, ext);
    if v.is_empty() {
        (path.to_path_buf(), v)
    } else {
        (sub, v)
    }
}

/// The `.shaders` file for the given variant suffix (`""`: the plain `<title>.shaders`).
/// `path` itself if it is a file; else the directory (or its `_PipelineCache`) must hold
/// exactly one `<title><variant>.shaders`, preferring titles that have a `<title>.recipes`.
pub fn locate_store_variant(path: &Path, variant: &str) -> Result<PathBuf, LookupError> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let (dir, all) = search_dir(path, "shaders");
    let mut cands: Vec<PathBuf> = all
        .iter()
        .filter(|p| {
            let s = stem(p);
            s.strip_suffix(variant)
                .is_some_and(|t| !t.is_empty() && split_variant(&s).1 == variant)
        })
        .cloned()
        .collect();
    if cands.len() > 1 {
        let titles: Vec<String> = list_ext(&dir, "recipes").iter().map(|p| stem(p)).collect();
        let with_recipes: Vec<PathBuf> = cands
            .iter()
            .filter(|p| titles.iter().any(|t| *t == split_variant(&stem(p)).0))
            .cloned()
            .collect();
        if !with_recipes.is_empty() {
            cands = with_recipes;
        }
    }
    match cands.len() {
        1 => Ok(cands.remove(0)),
        0 => Err(LookupError::NotFound {
            dir,
            ext: "shaders",
            seen: all,
        }),
        _ => Err(LookupError::Ambiguous {
            ext: "shaders",
            candidates: cands,
        }),
    }
}

/// The plain `<title>.shaders` (see [`locate_store_variant`]).
pub fn locate_store(path: &Path) -> Result<PathBuf, LookupError> {
    locate_store_variant(path, "")
}

/// The `.recipes` file shared by the store's variants. For a `.shaders` file: the
/// `<title>.recipes` next to it (any single `.recipes` there if that name is missing); for a
/// directory: its only `.recipes`, or the one of the store [`locate_store`] picks.
pub fn locate_recipes(path: &Path) -> Result<PathBuf, LookupError> {
    let (dir, title) = if path.is_file() {
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        (dir, Some(split_variant(&stem(path)).0.to_string()))
    } else {
        let (dir, _) = search_dir(path, "recipes");
        (dir, None)
    };
    let all = list_ext(&dir, "recipes");
    if let Some(t) = &title
        && let Some(p) = all.iter().find(|p| stem(p) == *t)
    {
        return Ok(p.clone());
    }
    match all.len() {
        1 => Ok(all[0].clone()),
        0 => Err(LookupError::NotFound {
            dir,
            ext: "recipes",
            seen: all,
        }),
        _ => {
            if title.is_none()
                && let Ok(store) = locate_store(path)
            {
                let t = split_variant(&stem(&store)).0.to_string();
                if let Some(p) = all.iter().find(|p| stem(p) == t) {
                    return Ok(p.clone());
                }
            }
            Err(LookupError::Ambiguous {
                ext: "recipes",
                candidates: all,
            })
        }
    }
}

/// [`locate_store`] as an `Option`; a failed lookup is printed to stderr (with the candidates).
pub fn store_file(path: &Path) -> Option<PathBuf> {
    locate_store(path)
        .map_err(|e| eprintln!("shader store: {e}"))
        .ok()
}

/// [`locate_recipes`] as an `Option`; a failed lookup is printed to stderr.
pub fn recipes_file(path: &Path) -> Option<PathBuf> {
    locate_recipes(path)
        .map_err(|e| eprintln!("shader recipes: {e}"))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir_with(name: &str, files: &[&str]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("psvi-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for f in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        d
    }

    #[test]
    fn split() {
        assert_eq!(split_variant("T"), ("T", ""));
        assert_eq!(split_variant("T-loop65536"), ("T", "-loop65536"));
        assert_eq!(
            split_variant("T-loop65536-00112233aabbccdd"),
            ("T", "-loop65536-00112233aabbccdd")
        );
        assert_eq!(split_variant("T-sw3-loop0"), ("T", "-sw3-loop0"));
        assert_eq!(split_variant("T-sw1f"), ("T", "-sw1f"));
        assert_eq!(split_variant("T-00112233aabbccdd"), ("T-00112233aabbccdd", ""));
        assert_eq!(split_variant("T-swz"), ("T-swz", ""));
    }

    #[test]
    fn plain_store_preferred_over_variants_sorting_first() {
        let d = dir_with(
            "plain",
            &[
                "ABCD10000-loop65536-00112233aabbccdd.shaders",
                "ABCD10000-loop65536.shaders",
                "ABCD10000.shaders",
                "ABCD10000.recipes",
            ],
        );
        assert_eq!(locate_store(&d).unwrap(), d.join("ABCD10000.shaders"));
        assert_eq!(
            locate_store_variant(&d, "-loop65536").unwrap(),
            d.join("ABCD10000-loop65536.shaders")
        );
        // Naming the file selects a variant explicitly; its recipes are the shared ones.
        let v = d.join("ABCD10000-loop65536.shaders");
        assert_eq!(locate_store(&v).unwrap(), v);
        assert_eq!(locate_recipes(&v).unwrap(), d.join("ABCD10000.recipes"));
        assert_eq!(locate_recipes(&d).unwrap(), d.join("ABCD10000.recipes"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn pipeline_cache_subdir_and_errors() {
        let d = dir_with("sub", &["_PipelineCache/ABCD10000.shaders"]);
        assert_eq!(
            locate_store(&d).unwrap(),
            d.join("_PipelineCache/ABCD10000.shaders")
        );
        let _ = std::fs::remove_dir_all(&d);

        let d = dir_with("amb", &["A.shaders", "B.shaders"]);
        let e = locate_store(&d).unwrap_err();
        assert!(matches!(&e, LookupError::Ambiguous { candidates, .. } if candidates.len() == 2));
        let msg = e.to_string();
        assert!(msg.contains("A.shaders") && msg.contains("B.shaders") && msg.contains(STORE_ENV));
        // A recipes file decides between titles.
        std::fs::write(d.join("B.recipes"), b"x").unwrap();
        assert_eq!(locate_store(&d).unwrap(), d.join("B.shaders"));
        assert_eq!(locate_recipes(&d).unwrap(), d.join("B.recipes"));
        std::fs::write(d.join("A.recipes"), b"x").unwrap();
        assert!(matches!(
            locate_recipes(&d),
            Err(LookupError::Ambiguous { .. })
        ));
        let _ = std::fs::remove_dir_all(&d);

        let d = dir_with("onlyvar", &["A-loop0.shaders"]);
        let e = locate_store(&d).unwrap_err();
        assert!(matches!(&e, LookupError::NotFound { seen, .. } if seen.len() == 1));
        assert!(e.to_string().contains(STORE_ENV));
        let _ = std::fs::remove_dir_all(&d);
    }
}
