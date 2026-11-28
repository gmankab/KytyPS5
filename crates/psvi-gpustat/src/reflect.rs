//! Interface reflection of a translated module: descriptor bindings, stage, fragment I/O.
//! Enough to build a pipeline layout and a matching vertex stage for compile-only pipelines.

use std::collections::HashMap;

use crate::spirv::{Module, deco, op, sc};

/// Descriptor kind of a binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescKind {
    /// Storage buffer.
    StorageBuffer,
    /// Uniform buffer.
    UniformBuffer,
    /// Sampled image.
    SampledImage,
    /// Storage image.
    StorageImage,
    /// Uniform texel buffer.
    UniformTexelBuffer,
    /// Storage texel buffer.
    StorageTexelBuffer,
    /// Sampler.
    Sampler,
    /// Combined image sampler.
    CombinedImageSampler,
    /// Acceleration structure.
    AccelerationStructure,
}

/// One descriptor binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    /// Set.
    pub set: u32,
    /// Binding.
    pub binding: u32,
    /// Kind.
    pub kind: DescKind,
    /// Array length; 0 = runtime array.
    pub count: u32,
}

/// Numeric base type of a stage variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    /// 32-bit float.
    F32,
    /// Unsigned int.
    U32,
    /// Signed int.
    I32,
}

/// A located stage variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IoVar {
    /// Location.
    pub location: u32,
    /// Base type.
    pub base: Base,
    /// Components (1..4).
    pub components: u32,
    /// Flat decoration.
    pub flat: bool,
    /// Component decoration (first component within the location).
    pub component: u32,
}

/// Stage of the entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Vertex.
    Vertex,
    /// Fragment.
    Fragment,
    /// Compute.
    Compute,
    /// Mesh / task / other.
    Other(u32),
}

/// Reflection result.
#[derive(Clone, Debug)]
pub struct Interface {
    /// Entry stage.
    pub stage: Stage,
    /// Entry point name.
    pub entry: String,
    /// Bindings.
    pub bindings: Vec<Binding>,
    /// Fragment inputs (or vertex inputs).
    pub inputs: Vec<IoVar>,
    /// Outputs.
    pub outputs: Vec<IoVar>,
    /// Writes FragDepth.
    pub frag_depth: bool,
    /// Writes FragStencilRefEXT.
    pub frag_stencil: bool,
    /// Has a push-constant block.
    pub push_constants: bool,
}

#[derive(Clone, Debug)]
enum T {
    Int(bool),
    Float,
    Bool,
    Vector(u32, u32),
    Image { sampled: u32, buffer: bool },
    Sampler,
    SampledImage,
    Array(u32, u32),
    RuntimeArray(u32),
    Struct,
    Pointer(u32, u32),
    Accel,
    Other,
}

fn decode_string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take_while(|b| *b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Reflects the module interface.
pub fn reflect(m: &Module) -> Interface {
    let mut types: HashMap<u32, T> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut decos: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut buffer_block: HashMap<u32, bool> = HashMap::new();
    let mut vars: Vec<(u32, u32)> = Vec::new(); // (id, pointer type)
    let mut stage = Stage::Other(u32::MAX);
    let mut entry = String::from("main");
    let mut iface: Vec<u32> = Vec::new();
    for i in &m.insts {
        match i.op {
            15 => {
                stage = match i.at(0) {
                    0 => Stage::Vertex,
                    4 => Stage::Fragment,
                    5 => Stage::Compute,
                    x => Stage::Other(x),
                };
                let name_words = &i.w[2.min(i.w.len())..];
                entry = decode_string(name_words);
                let name_len = (entry.len() + 4) / 4;
                iface = i.w.iter().skip(2 + name_len).copied().collect();
            }
            op::DECORATE => {
                decos.entry(i.at(0)).or_default().push((i.at(1), i.at(2)));
                if i.at(1) == deco::BUFFER_BLOCK {
                    buffer_block.insert(i.at(0), true);
                }
            }
            op::TYPE_INT => {
                types.insert(i.at(0), T::Int(i.at(2) != 0));
            }
            op::TYPE_FLOAT => {
                types.insert(i.at(0), T::Float);
            }
            op::TYPE_BOOL => {
                types.insert(i.at(0), T::Bool);
            }
            op::TYPE_VECTOR => {
                types.insert(i.at(0), T::Vector(i.at(1), i.at(2)));
            }
            op::TYPE_IMAGE => {
                types.insert(
                    i.at(0),
                    T::Image {
                        sampled: i.at(6),
                        buffer: i.at(2) == 5,
                    },
                );
            }
            op::TYPE_SAMPLER => {
                types.insert(i.at(0), T::Sampler);
            }
            op::TYPE_SAMPLED_IMAGE => {
                types.insert(i.at(0), T::SampledImage);
            }
            op::TYPE_ARRAY => {
                types.insert(i.at(0), T::Array(i.at(1), i.at(2)));
            }
            op::TYPE_RUNTIME_ARRAY => {
                types.insert(i.at(0), T::RuntimeArray(i.at(1)));
            }
            op::TYPE_STRUCT => {
                types.insert(i.at(0), T::Struct);
            }
            op::TYPE_POINTER => {
                types.insert(i.at(0), T::Pointer(i.at(1), i.at(2)));
            }
            5341 => {
                types.insert(i.at(0), T::Accel);
            }
            op::CONSTANT => {
                consts.insert(i.at(1), i.at(2));
            }
            op::VARIABLE => vars.push((i.at(1), i.at(0))),
            19..=39 => {
                types.insert(i.at(0), T::Other);
            }
            _ => {}
        }
    }
    let get_deco = |id: u32, d: u32| {
        decos
            .get(&id)
            .and_then(|v| v.iter().find(|x| x.0 == d))
            .map(|x| x.1)
    };
    let has_deco = |id: u32, d: u32| decos.get(&id).is_some_and(|v| v.iter().any(|x| x.0 == d));
    let mut bindings = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut frag_depth = false;
    let mut frag_stencil = false;
    let mut push_constants = false;
    for (id, pty) in vars {
        let Some(T::Pointer(storage, pointee)) = types.get(&pty).cloned() else {
            continue;
        };
        match storage {
            sc::UNIFORM_CONSTANT | sc::UNIFORM | sc::STORAGE_BUFFER => {
                let (Some(set), Some(binding)) = (
                    get_deco(id, deco::DESCRIPTOR_SET),
                    get_deco(id, deco::BINDING),
                ) else {
                    continue;
                };
                let mut t = pointee;
                let mut count = 1u32;
                loop {
                    match types.get(&t) {
                        Some(T::Array(e, len)) => {
                            count = count.saturating_mul(consts.get(len).copied().unwrap_or(1));
                            t = *e;
                        }
                        Some(T::RuntimeArray(e)) => {
                            count = 0;
                            t = *e;
                        }
                        _ => break,
                    }
                }
                let kind = match (storage, types.get(&t)) {
                    (sc::STORAGE_BUFFER, _) => DescKind::StorageBuffer,
                    (sc::UNIFORM, _) => {
                        if buffer_block.contains_key(&t) {
                            DescKind::StorageBuffer
                        } else {
                            DescKind::UniformBuffer
                        }
                    }
                    (
                        _,
                        Some(T::Image {
                            sampled: 2,
                            buffer: true,
                        }),
                    ) => DescKind::StorageTexelBuffer,
                    (_, Some(T::Image { buffer: true, .. })) => DescKind::UniformTexelBuffer,
                    (_, Some(T::Image { sampled: 2, .. })) => DescKind::StorageImage,
                    (_, Some(T::Image { .. })) => DescKind::SampledImage,
                    (_, Some(T::Sampler)) => DescKind::Sampler,
                    (_, Some(T::SampledImage)) => DescKind::CombinedImageSampler,
                    (_, Some(T::Accel)) => DescKind::AccelerationStructure,
                    _ => continue,
                };
                bindings.push(Binding {
                    set,
                    binding,
                    kind,
                    count,
                });
            }
            sc::PUSH_CONSTANT => push_constants = true,
            sc::INPUT | sc::OUTPUT => {
                if !iface.contains(&id) && !iface.is_empty() {
                    continue;
                }
                if let Some(b) = get_deco(id, deco::BUILT_IN) {
                    if storage == sc::OUTPUT && b == 22 {
                        frag_depth = true;
                    }
                    if storage == sc::OUTPUT && b == 5014 {
                        frag_stencil = true;
                    }
                    continue;
                }
                let Some(location) = get_deco(id, deco::LOCATION) else {
                    continue;
                };
                // per-vertex (barycentric) inputs are arrays of the vertex stage's output type
                let pointee = match types.get(&pointee) {
                    Some(T::Array(e, _)) => *e,
                    _ => pointee,
                };
                let (base, components) = match types.get(&pointee) {
                    Some(T::Vector(c, n)) => (base_of(types.get(c)), *n),
                    Some(other) => (base_of(Some(other)), 1),
                    None => continue,
                };
                let component = get_deco(id, 31).unwrap_or(0);
                let v = IoVar {
                    location,
                    base,
                    components,
                    flat: has_deco(id, deco::FLAT),
                    component,
                };
                if storage == sc::INPUT {
                    inputs.push(v)
                } else {
                    outputs.push(v)
                }
            }
            _ => {}
        }
    }
    bindings.sort_by_key(|b| (b.set, b.binding));
    inputs.sort_by_key(|v| (v.location, v.component));
    outputs.sort_by_key(|v| (v.location, v.component));
    Interface {
        stage,
        entry,
        bindings,
        inputs,
        outputs,
        frag_depth,
        frag_stencil,
        push_constants,
    }
}

fn base_of(t: Option<&T>) -> Base {
    match t {
        Some(T::Int(true)) => Base::I32,
        Some(T::Int(false)) | Some(T::Bool) => Base::U32,
        _ => Base::F32,
    }
}

/// GLSL source of a vertex shader whose outputs match `inputs` (non-constant values so the
/// driver cannot fold the fragment stage's inputs).
pub fn matching_vertex_glsl(inputs: &[IoVar]) -> String {
    let mut s = String::from("#version 450\n");
    for v in inputs {
        let ty = match (v.base, v.components) {
            (Base::F32, 1) => "float",
            (Base::F32, 2) => "vec2",
            (Base::F32, 3) => "vec3",
            (Base::F32, _) => "vec4",
            (Base::U32, 1) => "uint",
            (Base::U32, 2) => "uvec2",
            (Base::U32, 3) => "uvec3",
            (Base::U32, _) => "uvec4",
            (Base::I32, 1) => "int",
            (Base::I32, 2) => "ivec2",
            (Base::I32, 3) => "ivec3",
            (Base::I32, _) => "ivec4",
        };
        let flat = if v.flat || v.base != Base::F32 {
            "flat "
        } else {
            ""
        };
        s.push_str(&format!(
            "layout(location = {}, component = {}) {flat}out {ty} o{}_{};\n",
            v.location, v.component, v.location, v.component
        ));
    }
    s.push_str("void main() {\n  float f = float(gl_VertexIndex);\n  gl_Position = vec4(f, f * 0.5, 0.0, 1.0);\n");
    for v in inputs {
        let ctor = match (v.base, v.components) {
            (Base::F32, 1) => "float(f)".to_string(),
            (Base::F32, n) => format!("vec{}(f)", n.min(4)),
            (Base::U32, 1) => "uint(gl_VertexIndex)".to_string(),
            (Base::U32, n) => format!("uvec{}(gl_VertexIndex)", n.min(4)),
            (Base::I32, 1) => "int(gl_VertexIndex)".to_string(),
            (Base::I32, n) => format!("ivec{}(gl_VertexIndex)", n.min(4)),
        };
        s.push_str(&format!("  o{}_{} = {ctor};\n", v.location, v.component));
    }
    s.push_str("}\n");
    s
}
