//! Minimal SPIR-V reflection: descriptor bindings, push-block size, execution model and local
//! size. Untrusted words: every index is bounds-checked, malformed input gives partial results.

use std::collections::{BTreeMap, HashMap};

/// Descriptor class of one binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DescKind {
    StorageBuffer,
    UniformBuffer,
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
    Sampler,
    CombinedImageSampler,
    AccelerationStructure,
    Unknown,
}

impl DescKind {
    #[must_use]
    pub fn is_buffer(self) -> bool {
        matches!(self, Self::StorageBuffer | Self::UniformBuffer)
    }
}

/// One (set, binding) of a module. `count == 0`: run-time array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub kind: DescKind,
    pub count: u32,
}

/// What a module declares.
#[derive(Clone, Debug, Default)]
pub struct Reflection {
    /// `ExecutionModel` of the first entry point (5 compute, 5365 mesh, 4 fragment).
    pub exec_model: u32,
    pub local_size: [u32; 3],
    pub bindings: BTreeMap<(u32, u32), Binding>,
    /// Bytes of the push-constant block (0: none).
    pub push_bytes: u32,
}

const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_TYPE_ACCEL: u32 = 5341;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BINDING: u32 = 33;
const DEC_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

/// Reflects a module (words).
#[must_use]
pub fn reflect(spv: &[u32]) -> Reflection {
    let mut deco: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut member_off: HashMap<(u32, u32), u32> = HashMap::new();
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut out = Reflection::default();
    let mut got_model = false;
    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xffff;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        let w = &spv[i..i + wc];
        match op {
            OP_ENTRY_POINT if wc >= 2 && !got_model => {
                out.exec_model = w[1];
                got_model = true;
            }
            OP_EXECUTION_MODE if wc >= 6 && w[2] == 17 => out.local_size = [w[3], w[4], w[5]],
            OP_DECORATE if wc >= 3 => deco.entry(w[1]).or_default().push((w[2], w.get(3).copied().unwrap_or(0))),
            OP_MEMBER_DECORATE if wc >= 5 && w[3] == DEC_OFFSET => {
                member_off.insert((w[1], w[2]), w[4]);
            }
            OP_TYPE_INT..=OP_TYPE_POINTER | OP_TYPE_ACCEL if wc >= 2 => {
                let mut v = vec![op];
                v.extend_from_slice(&w[2..]);
                types.insert(w[1], v);
            }
            OP_CONSTANT if wc >= 4 => {
                consts.insert(w[2], w[3]);
            }
            OP_VARIABLE if wc >= 4 => vars.push((w[2], w[1], w[3])),
            _ => {}
        }
        i += wc;
    }
    let has = |id: u32, d: u32| deco.get(&id).is_some_and(|v| v.iter().any(|x| x.0 == d));
    let get = |id: u32, d: u32| deco.get(&id).and_then(|v| v.iter().find(|x| x.0 == d)).map(|x| x.1);
    for (id, pty, sc) in vars {
        let Some(pointee) = types.get(&pty).and_then(|v| v.get(2)).copied() else { continue };
        match sc {
            0 | 2 | 12 => {
                let (Some(set), Some(binding)) = (get(id, DEC_SET), get(id, DEC_BINDING)) else { continue };
                // unwrap one array level
                let (elem, count) = match types.get(&pointee).map(Vec::as_slice) {
                    Some([OP_TYPE_ARRAY, e, len, ..]) => (*e, consts.get(len).copied().unwrap_or(1)),
                    Some([OP_TYPE_RUNTIME_ARRAY, e, ..]) => (*e, 0),
                    _ => (pointee, 1),
                };
                let t = types.get(&elem).map(Vec::as_slice).unwrap_or(&[]);
                let kind = match (sc, t) {
                    (12, _) => DescKind::StorageBuffer,
                    (2, _) if has(elem, DEC_BUFFER_BLOCK) => DescKind::StorageBuffer,
                    (2, _) if has(elem, DEC_BLOCK) => DescKind::UniformBuffer,
                    (0, [OP_TYPE_IMAGE, _, dim, _, _, _, sampled, ..]) => match (*dim, *sampled) {
                        (5, 2) => DescKind::StorageTexelBuffer,
                        (5, _) => DescKind::UniformTexelBuffer,
                        (_, 2) => DescKind::StorageImage,
                        _ => DescKind::SampledImage,
                    },
                    (0, [OP_TYPE_SAMPLER, ..]) => DescKind::Sampler,
                    (0, [OP_TYPE_SAMPLED_IMAGE, ..]) => DescKind::CombinedImageSampler,
                    (0, [OP_TYPE_ACCEL, ..]) => DescKind::AccelerationStructure,
                    _ => DescKind::Unknown,
                };
                let e = out.bindings.entry((set, binding)).or_insert(Binding { kind, count });
                if e.kind != kind {
                    e.kind = DescKind::Unknown;
                }
                if count == 0 || e.count == 0 {
                    e.count = 0;
                } else {
                    e.count = e.count.max(count);
                }
            }
            9 => {
                let sz = type_size(pointee, &types, &consts, &member_off, &deco, 0);
                out.push_bytes = out.push_bytes.max(sz.next_multiple_of(4));
            }
            _ => {}
        }
    }
    out
}

fn type_size(
    t: u32,
    types: &HashMap<u32, Vec<u32>>,
    consts: &HashMap<u32, u32>,
    off: &HashMap<(u32, u32), u32>,
    deco: &HashMap<u32, Vec<(u32, u32)>>,
    depth: u32,
) -> u32 {
    if depth > 8 {
        return 0;
    }
    let Some(v) = types.get(&t) else { return 0 };
    let rec = |x: u32| type_size(x, types, consts, off, deco, depth + 1);
    match v.as_slice() {
        [OP_TYPE_INT | OP_TYPE_FLOAT, w, ..] => w / 8,
        [OP_TYPE_VECTOR | OP_TYPE_MATRIX, e, n, ..] => rec(*e).saturating_mul(*n),
        [OP_TYPE_ARRAY, e, len, ..] => {
            let stride = deco
                .get(&t)
                .and_then(|d| d.iter().find(|x| x.0 == DEC_ARRAY_STRIDE))
                .map_or_else(|| rec(*e), |x| x.1);
            stride.saturating_mul(consts.get(len).copied().unwrap_or(0))
        }
        [OP_TYPE_STRUCT, members @ ..] => members
            .iter()
            .enumerate()
            .map(|(m, &mt)| off.get(&(t, m as u32)).copied().unwrap_or(0).saturating_add(rec(mt)))
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(op: u32, ops: &[u32]) -> Vec<u32> {
        let mut v = vec![((ops.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(ops);
        v
    }

    #[test]
    fn storage_buffer_array_push_and_local_size() {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        w.extend(inst(OP_ENTRY_POINT, &[5, 1, 0]));
        w.extend(inst(OP_EXECUTION_MODE, &[1, 17, 64, 1, 1]));
        w.extend(inst(OP_DECORATE, &[10, DEC_BLOCK]));
        w.extend(inst(OP_DECORATE, &[20, DEC_SET, 0]));
        w.extend(inst(OP_DECORATE, &[20, DEC_BINDING, 3]));
        w.extend(inst(OP_MEMBER_DECORATE, &[30, 0, DEC_OFFSET, 0]));
        w.extend(inst(OP_MEMBER_DECORATE, &[30, 1, DEC_OFFSET, 16]));
        w.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
        w.extend(inst(OP_TYPE_VECTOR, &[4, 2, 4]));
        w.extend(inst(OP_TYPE_RUNTIME_ARRAY, &[5, 2]));
        w.extend(inst(OP_TYPE_STRUCT, &[10, 5]));
        w.extend(inst(OP_CONSTANT, &[2, 6, 7]));
        w.extend(inst(OP_TYPE_ARRAY, &[11, 10, 6]));
        w.extend(inst(OP_TYPE_POINTER, &[12, 12, 11]));
        w.extend(inst(OP_VARIABLE, &[12, 20, 12]));
        w.extend(inst(OP_TYPE_STRUCT, &[30, 4, 2]));
        w.extend(inst(OP_TYPE_POINTER, &[31, 9, 30]));
        w.extend(inst(OP_VARIABLE, &[31, 40, 9]));
        let r = reflect(&w);
        assert_eq!(r.exec_model, 5);
        assert_eq!(r.local_size, [64, 1, 1]);
        assert_eq!(r.bindings[&(0, 3)], Binding { kind: DescKind::StorageBuffer, count: 7 });
        assert_eq!(r.push_bytes, 20);
    }

    #[test]
    fn truncated_input_does_not_panic() {
        let r = reflect(&[0x0723_0203, 0, 0, 0, 0, 0xffff_0001]);
        assert!(r.bindings.is_empty());
    }
}
