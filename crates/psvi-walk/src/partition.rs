//! Material / per-draw partition of a program.
//!
//! Textures, samplers and the module they select recur between frames (78-82% of the tuples of
//! frame 1 were seen in frame 0 on the golden sets), while constant buffers and flattened-SRT
//! words are new per draw. A program therefore splits into
//! - the **material part**: nodes only image/sampler descriptor words depend on. Its result is a
//!   function of the user-data words and load values it reads, so it can be cached under
//!   (program, those user-data values) and validated with the versions of the pages its loads
//!   touched ([`Partition::material_user_data`], `WalkOutput::load_nodes`);
//! - the **per-draw part**: nodes that buffer descriptors, flat words, walked outputs, call targets
//!   or block conditions depend on. It always runs; nodes shared with the material part run here.
//!
//! A compiler maximises the cacheable share by keeping texture/sampler pointer chains separate from
//! constant-buffer chains (no shared prefix loads beyond the root table), and by putting
//! module-selecting fields only on image/sampler descriptors.

use crate::program::{Operand, Program};

pub const MATERIAL: u8 = 1;
pub const PER_DRAW: u8 = 2;

#[derive(Clone, Debug, Default)]
pub struct Partition {
    /// Per node: [`MATERIAL`] and/or [`PER_DRAW`] use (0: never used by a result).
    pub class: Vec<u8>,
    /// User-data words the material-only part reads (its cache key besides the program).
    pub material_user_data: Vec<u32>,
    /// User-data words the per-draw part reads.
    pub per_draw_user_data: Vec<u32>,
}

impl Partition {
    pub fn material_only(&self, node: usize) -> bool {
        self.class.get(node) == Some(&MATERIAL)
    }
}

pub fn partition(p: &Program) -> Partition {
    let n = p.nodes.len();
    let mut class = vec![0u8; n];
    let mut ud: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mark = |roots: &mut dyn Iterator<Item = Operand>,
                bit: u8,
                class: &mut Vec<u8>,
                ud: &mut Vec<u32>| {
        let mut stack: Vec<u32> = Vec::new();
        let visit =
            |o: Operand, stack: &mut Vec<u32>, class: &mut Vec<u8>, ud: &mut Vec<u32>| match o {
                Operand::Node(i) if class[i as usize] & bit == 0 => {
                    class[i as usize] |= bit;
                    stack.push(i);
                }
                Operand::UserData(u) => ud.push(u),
                _ => {}
            };
        for o in roots {
            visit(o, &mut stack, class, ud);
        }
        while let Some(i) = stack.pop() {
            let nd = p.nodes[i as usize];
            for k in 0..nd.nargs {
                visit(p.operands[(nd.args + k) as usize], &mut stack, class, ud);
            }
        }
    };
    let words = |s: u32| -> Vec<Operand> {
        p.sources
            .get(s as usize)
            .map(|s| s.words[..s.count as usize].to_vec())
            .unwrap_or_default()
    };
    let mut material: Vec<Operand> = Vec::new();
    for i in &p.images {
        material.extend(words(i.source));
    }
    for s in &p.samplers {
        material.extend(words(s.source));
    }
    let mut per_draw: Vec<Operand> = Vec::new();
    for b in &p.buffers {
        per_draw.extend(words(b.source));
    }
    per_draw.extend(p.flat.iter().map(|f| f.value));
    per_draw.extend(p.outputs.iter().map(|o| o.value));
    per_draw.extend(p.blocks.iter().map(|b| b.condition));
    per_draw.extend(p.call_targets.iter().flatten().copied());
    let [m, d] = &mut ud;
    mark(&mut material.into_iter(), MATERIAL, &mut class, m);
    mark(&mut per_draw.into_iter(), PER_DRAW, &mut class, d);
    for v in ud.iter_mut() {
        v.sort_unstable();
        v.dedup();
    }
    let [material_user_data, per_draw_user_data] = ud;
    Partition {
        class,
        material_user_data,
        per_draw_user_data,
    }
}
