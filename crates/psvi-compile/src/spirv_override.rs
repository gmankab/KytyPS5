//! SPIR-V override (opt-in experiments with another shader compiler): a module's stored SPIR-V
//! is replaced by `<dir>/<module id as 16 hex digits>.spv` when that file exists. Everything
//! else (layout, bindings, pipeline key, resolve) stays the store's. An override is accepted
//! only when its interface matches the stored module's by a quick reflection: execution model,
//! descriptor (set, binding) pairs, push-constant block presence, and stage inputs/outputs by
//! location. The translator's output stays the default; without a directory nothing changes.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The interface of a SPIR-V module (what the pipeline layout and the neighbouring stages see).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Interface {
    /// Execution models of the entry points.
    pub models: BTreeSet<u32>,
    /// (set, binding) of every decorated resource variable.
    pub bindings: BTreeSet<(u32, u32)>,
    pub push_constants: bool,
    /// Locations of non-builtin Input / Output variables.
    pub inputs: BTreeSet<u32>,
    pub outputs: BTreeSet<u32>,
}

const OP_ENTRY_POINT: u32 = 15;
const OP_DECORATE: u32 = 71;
const OP_VARIABLE: u32 = 59;
const OP_FUNCTION: u32 = 54;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_SET: u32 = 34;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PUSH: u32 = 9;

/// Reflects `words` (`None` if not a well-formed SPIR-V header / instruction stream prefix).
#[must_use]
pub fn reflect(words: &[u32]) -> Option<Interface> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut set = std::collections::HashMap::new();
    let mut binding = std::collections::HashMap::new();
    let mut location = std::collections::HashMap::new();
    let mut builtin = std::collections::HashSet::new();
    let mut vars = Vec::new();
    let mut iface = Interface::default();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if n == 0 || i + n > words.len() {
            return None;
        }
        let a = &words[i + 1..i + n];
        match op {
            OP_ENTRY_POINT if !a.is_empty() => {
                iface.models.insert(a[0]);
            }
            OP_DECORATE if a.len() >= 2 => match a[1] {
                DEC_SET if a.len() >= 3 => {
                    set.insert(a[0], a[2]);
                }
                DEC_BINDING if a.len() >= 3 => {
                    binding.insert(a[0], a[2]);
                }
                DEC_LOCATION if a.len() >= 3 => {
                    location.insert(a[0], a[2]);
                }
                DEC_BUILTIN => {
                    builtin.insert(a[0]);
                }
                _ => {}
            },
            OP_VARIABLE if a.len() >= 3 => vars.push((a[1], a[2])),
            OP_FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    for (id, sc) in vars {
        if let Some(&b) = binding.get(&id) {
            iface
                .bindings
                .insert((set.get(&id).copied().unwrap_or(0), b));
        }
        match sc {
            SC_PUSH => iface.push_constants = true,
            SC_INPUT | SC_OUTPUT if !builtin.contains(&id) => {
                if let Some(&l) = location.get(&id) {
                    if sc == SC_INPUT {
                        iface.inputs.insert(l);
                    } else {
                        iface.outputs.insert(l);
                    }
                }
            }
            _ => {}
        }
    }
    Some(iface)
}

/// Why `candidate` cannot replace `stored` (`None`: interfaces match).
#[must_use]
pub fn mismatch(stored: &Interface, candidate: &Interface) -> Option<String> {
    let mut why = Vec::new();
    if stored.models != candidate.models {
        why.push(format!(
            "execution model {:?} vs stored {:?}",
            candidate.models, stored.models
        ));
    }
    if stored.bindings != candidate.bindings {
        why.push(format!(
            "descriptor bindings {:?} vs stored {:?}",
            candidate.bindings, stored.bindings
        ));
    }
    if stored.push_constants != candidate.push_constants {
        why.push(format!(
            "push-constant block {} vs stored {}",
            candidate.push_constants, stored.push_constants
        ));
    }
    if stored.inputs != candidate.inputs {
        why.push(format!(
            "input locations {:?} vs stored {:?}",
            candidate.inputs, stored.inputs
        ));
    }
    if stored.outputs != candidate.outputs {
        why.push(format!(
            "output locations {:?} vs stored {:?}",
            candidate.outputs, stored.outputs
        ));
    }
    (!why.is_empty()).then(|| why.join("; "))
}

/// An override directory.
#[derive(Clone, Debug)]
pub struct SpirvOverride {
    pub dir: PathBuf,
}

impl SpirvOverride {
    /// The override file of a module id.
    #[must_use]
    pub fn path(&self, module_id: u64) -> PathBuf {
        self.dir.join(format!("{module_id:016x}.spv"))
    }

    /// The override words for `module_id` if a file exists: `Ok(None)` without a file,
    /// `Err(why)` when the file is unreadable, malformed or its interface differs from `stored`.
    pub fn load(&self, module_id: u64, stored: &[u32]) -> Result<Option<Vec<u32>>, String> {
        load_from(&self.path(module_id), stored)
    }
}

fn load_from(p: &Path, stored: &[u32]) -> Result<Option<Vec<u32>>, String> {
    let bytes = match std::fs::read(p) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", p.display())),
    };
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: length {} is not a multiple of 4",
            p.display(),
            bytes.len()
        ));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let cand = reflect(&words).ok_or_else(|| format!("{}: not well-formed SPIR-V", p.display()))?;
    let base = reflect(stored).ok_or_else(|| "stored module does not reflect".to_string())?;
    if let Some(why) = mismatch(&base, &cand) {
        return Err(format!(
            "{}: interface differs from the stored module: {why}",
            p.display()
        ));
    }
    Ok(Some(words))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(out: &mut Vec<u32>, op: u32, a: &[u32]) {
        out.push(((a.len() as u32 + 1) << 16) | op);
        out.extend_from_slice(a);
    }

    fn module(binding: u32, out_loc: u32) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        inst(&mut w, OP_ENTRY_POINT, &[4, 1, 0]);
        inst(&mut w, OP_DECORATE, &[10, DEC_SET, 0]);
        inst(&mut w, OP_DECORATE, &[10, DEC_BINDING, binding]);
        inst(&mut w, OP_DECORATE, &[11, DEC_LOCATION, out_loc]);
        inst(&mut w, OP_VARIABLE, &[20, 10, 12]);
        inst(&mut w, OP_VARIABLE, &[21, 11, SC_OUTPUT]);
        inst(&mut w, OP_VARIABLE, &[22, 13, SC_PUSH]);
        w
    }

    #[test]
    fn reflection_and_mismatch() {
        let a = reflect(&module(3, 0)).unwrap();
        assert_eq!(a.bindings, [(0, 3)].into_iter().collect());
        assert!(a.push_constants);
        assert_eq!(a.outputs, [0].into_iter().collect());
        assert_eq!(mismatch(&a, &a), None);
        let b = reflect(&module(4, 0)).unwrap();
        assert!(mismatch(&a, &b).unwrap().contains("descriptor bindings"));
        let c = reflect(&module(3, 1)).unwrap();
        assert!(mismatch(&a, &c).unwrap().contains("output locations"));
        assert_eq!(reflect(&[1, 2, 3]), None);
    }

    #[test]
    fn missing_file_is_no_override() {
        let o = SpirvOverride {
            dir: PathBuf::from("/nonexistent-psvi-override-dir"),
        };
        assert_eq!(o.load(1, &module(3, 0)), Ok(None));
    }
}
