//! Three plan shapes written by hand in the walk-program format (what a compiler would emit),
//! executed over synthetic memory. They check that the format expresses the reference's
//! constructs and that the executor follows its semantics: (1) a straight pointer chain to V#s,
//! T#/S# and flattened-SRT words; (2) a uniform branch on a loaded word selecting the active
//! texture; (3) a loop-carried Phi whose predecessor becomes reachable late (restart).

use psvi_walk::program::{
    AluOp, Block, BufferRoot, FlatRead, GATE_ALWAYS, ImageRoot, LoadKind, Node, Op, Operand,
    Program, Range, SamplerRoot, Source, image_class,
};
use psvi_walk::{Config, Inputs, WalkContext, WalkError, WalkMemory};
use std::collections::HashMap;

/// Walks with the reference executor after checking that the compiled executor gives the same
/// results (outputs, loads, failure).
trait Checked {
    fn checked<'c>(
        &'c mut self,
        p: &Program,
        i: &Inputs<'_>,
        m: &dyn WalkMemory,
        pages: bool,
    ) -> Result<psvi_walk::WalkOutput<'c>, WalkError>;
}

type Summary = (Vec<u32>, Vec<psvi_walk::Descriptor>, Vec<psvi_walk::Descriptor>, Vec<u8>, Vec<(u64, u32)>);

fn summary(r: Result<psvi_walk::WalkOutput<'_>, WalkError>) -> Result<Summary, WalkError> {
    r.map(|o| {
        let mut d = o.buffers().to_vec();
        d.extend_from_slice(o.samplers());
        (o.flattened_srt().to_vec(), d, o.images().to_vec(), o.specialization().to_vec(), o.loads().to_vec())
    })
}

impl Checked for WalkContext {
    fn checked<'c>(
        &'c mut self,
        p: &Program,
        i: &Inputs<'_>,
        m: &dyn WalkMemory,
        pages: bool,
    ) -> Result<psvi_walk::WalkOutput<'c>, WalkError> {
        let f = psvi_walk::fast::Fast::new(p.clone());
        let mut other = WalkContext::new(self.config);
        let a = summary(other.walk_fast(&f, i, m, pages));
        let b = summary(self.walk(p, i, m, pages));
        assert_eq!(a, b, "compiled and reference executors differ");
        self.walk(p, i, m, pages)
    }
}

struct Mem(HashMap<u64, u32>);

impl WalkMemory for Mem {
    fn read_dword(&self, a: u64) -> Option<u32> {
        self.0.get(&a).copied()
    }
}

#[derive(Default)]
struct B {
    p: Program,
}

impl B {
    fn node(&mut self, op: Op, args: &[Operand]) -> Operand {
        let start = self.p.operands.len() as u32;
        self.p.operands.extend_from_slice(args);
        self.p.nodes.push(Node {
            op,
            args: start,
            nargs: args.len() as u32,
        });
        Operand::Node(self.p.nodes.len() as u32 - 1)
    }
    /// s_load_dword from a 64-bit pointer held in user data (lo, hi) at a byte offset.
    fn sload(&mut self, lo: Operand, hi: Operand, off: u32) -> Operand {
        self.node(
            Op::Load {
                kind: LoadKind::Address,
                offset: 0,
            },
            &[lo, hi, Operand::Const(u64::from(off))],
        )
    }
    fn list(&mut self, v: &[u32]) -> Range {
        let start = self.p.lists.len() as u32;
        self.p.lists.extend_from_slice(v);
        Range {
            start,
            len: v.len() as u32,
        }
    }
    fn source(&mut self, words: &[Operand], blocks: &[u32], gate_self: bool) -> u32 {
        let k = self.p.sources.len() as u32;
        let mut w = [Operand::Unknown; 8];
        w[..words.len()].copy_from_slice(words);
        let gates = if gate_self {
            self.list(&[k])
        } else {
            self.list(&[GATE_ALWAYS])
        };
        let blocks = self.list(blocks);
        self.p.sources.push(Source {
            words: w,
            count: words.len() as u32,
            gates,
            blocks,
            ..Default::default()
        });
        k
    }
}

fn tsharp(base: u32) -> [u32; 8] {
    // 2D, format k8_8_8_8UNorm (56), identity swizzle, levels 0..0.
    [base, 56 << 20, 0, 0x9000_0000 | 0xfac, 0, 0, 0, 0]
}

#[test]
fn straight_chain() {
    // user data 0/1: pointer to a table: [V# x4][T# x8][S# x4][two constants]
    let mut b = B::default();
    let (lo, hi) = (Operand::UserData(0), Operand::UserData(1));
    let v: Vec<Operand> = (0..18).map(|k| b.sload(lo, hi, 4 * k)).collect();
    let sb = b.source(&v[0..4], &[], true);
    let st = b.source(&v[4..12], &[], true);
    let ss = b.source(&v[12..16], &[], true);
    b.p.flat = vec![
        FlatRead {
            value: v[16],
            word: 0,
            branch_only: false,
        },
        FlatRead {
            value: v[17],
            word: 1,
            branch_only: false,
        },
    ];
    b.p.flat_len = 2;
    b.p.buffers.push(BufferRoot {
        source: sb,
        ..Default::default()
    });
    b.p.images.push(ImageRoot {
        source: st,
        class: image_class::SAMPLED,
        numeric_class: 1,
        dimension: 3,
        mip_count: 1,
        shader_swizzle: 0xfac,
        indirect_root: u32::MAX,
        unfiltered_access_only: true,
        sample_access_only: true,
        ..Default::default()
    });
    b.p.image_blocks.push(Range::default());
    b.p.samplers.push(SamplerRoot {
        source: ss,
        gather_lod: false,
    });
    b.p.sampled_pairs.push((0, 0));
    b.p.min_user_data = 2;
    b.p.validate().unwrap();
    let table = 0x1_0000_1000u64;
    let mut m = HashMap::new();
    let vs = [0x2000u32, 0x0010_0000, 64, 0x0002_7fac];
    let ts = tsharp(0x30);
    let ss_ = [1u32, 2, 3, 4];
    for (k, w) in vs.iter().chain(&ts).chain(&ss_).chain(&[7, 9]).enumerate() {
        m.insert(table + 4 * k as u64, *w);
    }
    let mut cx = WalkContext::new(Config::default());
    let o = cx
        .checked(
            &b.p,
            &Inputs {
                user_data: &[table as u32, (table >> 32) as u32],
                shader_base: 0,
                indirect_args_address: 0,
                ..Default::default()
            },
            &Mem(m),
            true,
        )
        .unwrap();
    assert_eq!(o.flattened_srt(), &[7, 9]);
    assert_eq!(&o.buffers()[0].dwords[..4], &vs);
    assert_eq!(o.images()[0].dwords, ts);
    assert_eq!(&o.samplers()[0].dwords[..4], &ss_);
    assert_eq!(o.loads().len(), 18);
    // Flat words are walked before descriptors.
    assert_eq!(o.load_ranges(), &[(table + 64, 8), (table, 64)]);
    assert_eq!(o.pages(), &[table]);
    // Buffer specialization: stride 16 at run time, unformatted -> identity swizzle.
    assert_eq!(o.spec().buffers[0].packed_stride, 1 << 31);
    assert_eq!(o.spec().images[0].numeric_class, 1);
}

#[test]
fn uniform_branch_selects_texture() {
    // block 0: if (load flag) != 0 -> block 1 (texture A) else block 2 (texture B)
    let mut b = B::default();
    let (lo, hi) = (Operand::UserData(0), Operand::UserData(1));
    let flag = b.sload(lo, hi, 0);
    let cond = b.node(Op::Alu(AluOp::Ne32), &[flag, Operand::Const(0)]);
    let ta: Vec<Operand> = (0..8).map(|k| b.sload(lo, hi, 0x10 + 4 * k)).collect();
    let tb: Vec<Operand> = (0..8).map(|k| b.sload(lo, hi, 0x30 + 4 * k)).collect();
    let sa = b.source(&ta, &[1], true);
    let sb = b.source(&tb, &[2], true);
    let succ = b.list(&[1, 2]);
    let none = b.list(&[]);
    b.p.blocks = vec![
        Block {
            condition: cond,
            successors: succ,
            flat: none,
            rechecks: none,
        },
        Block {
            condition: Operand::Unknown,
            successors: none,
            flat: none,
            rechecks: none,
        },
        Block {
            condition: Operand::Unknown,
            successors: none,
            flat: none,
            rechecks: none,
        },
    ];
    for s in [sa, sb] {
        b.p.images.push(ImageRoot {
            source: s,
            class: image_class::SAMPLED,
            numeric_class: 1,
            dimension: 3,
            mip_count: 1,
            shader_swizzle: 0xfac,
            indirect_root: u32::MAX,
            ..Default::default()
        });
    }
    let (r1, r2) = (b.list(&[1]), b.list(&[2]));
    b.p.image_blocks = vec![r1, r2];
    b.p.min_user_data = 2;
    b.p.validate().unwrap();
    let base = 0x8000u64;
    let walk = |flag: u32| {
        let mut m = HashMap::new();
        m.insert(base, flag);
        for (k, w) in tsharp(0xa).iter().enumerate() {
            m.insert(base + 0x10 + 4 * k as u64, *w);
        }
        for (k, w) in tsharp(0xb).iter().enumerate() {
            m.insert(base + 0x30 + 4 * k as u64, *w);
        }
        let mut cx = WalkContext::new(Config::default());
        let o = cx
            .checked(
                &b.p,
                &Inputs {
                    user_data: &[base as u32, 0],
                    shader_base: 0,
                    indirect_args_address: 0,
                    ..Default::default()
                },
                &Mem(m),
                false,
            )
            .unwrap();
        (
            o.images()[0].dwords[0],
            o.images()[1].dwords[0],
            o.loads().len(),
        )
    };
    // Only the taken side's descriptor is loaded; the other reads as null.
    assert_eq!(walk(1), (0xa, 0, 9));
    assert_eq!(walk(0), (0, 0xb, 9));
}

#[test]
fn loop_phi_restarts() {
    // block 0 -> block 1 (loop head, Phi(i0 from block 0, i1 from block 2)) -> block 2 -> back
    // to 1. The Phi is evaluated once block 1 is reached from block 0; reaching block 2 later
    // (a new predecessor) restarts the walk, after which the two incoming values disagree and
    // the Phi (and the flat word it feeds) is unknown -> the walk fails like the reference's.
    let mut b = B::default();
    let start = b.list(&[]);
    let s01 = b.list(&[1]);
    let s12 = b.list(&[2, 2]);
    let s21 = b.list(&[1]);
    let flat_list = b.list(&[0]);
    let phi_pred = b.p.phi_blocks.len() as u32;
    b.p.phi_blocks.extend_from_slice(&[0, 2]);
    // Phi(UserData(0) from block 0, UserData(0)+1 from block 2)
    let inc_placeholder = Operand::Node(1);
    let phi = b.node(
        Op::Phi { pred: phi_pred },
        &[Operand::UserData(0), inc_placeholder],
    );
    let _inc = b.node(Op::Alu(AluOp::IAdd32), &[phi, Operand::Const(1)]);
    let cond = b.node(Op::Alu(AluOp::Ne32), &[phi, Operand::Const(0)]);
    let rc = b.list(&[0]);
    let none = b.list(&[]);
    b.p.blocks = vec![
        Block {
            condition: Operand::Unknown,
            successors: s01,
            flat: start,
            rechecks: none,
        },
        Block {
            condition: cond,
            successors: s12,
            flat: flat_list,
            rechecks: rc,
        },
        Block {
            condition: Operand::Unknown,
            successors: s21,
            flat: none,
            rechecks: rc,
        },
    ];
    b.p.flat = vec![FlatRead {
        value: phi,
        word: 0,
        branch_only: false,
    }];
    b.p.flat_len = 1;
    b.p.min_user_data = 1;
    b.p.validate().unwrap();
    let mut cx = WalkContext::new(Config::default());
    let r = cx.checked(
        &b.p,
        &Inputs {
            user_data: &[5],
            shader_base: 0,
            indirect_args_address: 0,
            ..Default::default()
        },
        &Mem(HashMap::new()),
        false,
    );
    assert!(matches!(r, Err(WalkError::Failed(_))));
    assert_eq!(cx.stats.restarts, 1);
    // As branch-only, the unknown word is left 0 instead.
    b.p.flat[0].branch_only = true;
    let o = cx
        .checked(
            &b.p,
            &Inputs {
                user_data: &[5],
                shader_base: 0,
                indirect_args_address: 0,
                ..Default::default()
            },
            &Mem(HashMap::new()),
            false,
        )
        .unwrap();
    assert_eq!(o.flattened_srt(), &[0]);
}

#[test]
fn validation_rejects_bad_indices() {
    let mut p = Program::default();
    p.operands.push(Operand::Node(3));
    p.nodes.push(Node {
        op: Op::Alias,
        args: 0,
        nargs: 1,
    });
    assert!(p.validate().is_err());
}
