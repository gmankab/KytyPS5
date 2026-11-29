//! The task stage of `mesh_task` modules (pure data, `forbid(unsafe_code)`).
//!
//! On a host with task shaders the reference compiles the mesh module of an indirect mesh draw
//! to read its draw parameters from a task payload (`ModuleFacts::mesh_task`) and adds its own
//! task stage (`shaders.cpp` CreateHostPipeline: `GPU_MESH_INDIRECT_SPV`, gpu_mesh_indirect.task)
//! that reads the guest record and launches the record's groups. PSVI's task stage
//! (`shaders/mesh_task.task`) takes the record already clamped by the indirect guard: push dwords
//! 0..1 address the six payload words (the guard slot's mesh parameters), dwords 2..3 the launch
//! (the slot's groups and instances); it is drawn as `vkCmdDrawMeshTasksEXT(1, 1, 1)`.
#![forbid(unsafe_code)]

/// SPIR-V bytes of the task stage (empty when `glslc` was missing at build time).
pub const SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh_task.task.spv"));

/// The task stage as SPIR-V words; `None` when it was not built or is not SPIR-V.
#[must_use]
pub fn spirv_words() -> Option<Vec<u32>> {
    words(SPIRV)
}

fn words(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (w[0] == 0x0723_0203).then_some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_need_the_spirv_magic() {
        assert_eq!(words(&[]), None);
        assert_eq!(words(&[1, 2, 3]), None);
        assert_eq!(words(&[0, 0, 0, 0]), None);
        assert_eq!(words(&0x0723_0203u32.to_le_bytes()), Some(vec![0x0723_0203]));
    }

    /// The built stage is a task (TaskEXT) entry point named `main` that declares a 6-dword
    /// payload, the interface `mesh_task` modules read. Skips when glslc was missing.
    #[test]
    fn built_stage_is_a_task_entry_point() {
        let Some(w) = spirv_words() else {
            eprintln!("mesh task stage not built (no glslc): skipped");
            return;
        };
        let mut i = 5;
        let (mut entry, mut payload) = (false, false);
        while i < w.len() {
            let (len, op) = ((w[i] >> 16) as usize, w[i] & 0xffff);
            assert!(len > 0 && i + len <= w.len(), "instruction at word {i}");
            // OpEntryPoint TaskEXT (5364) "main".
            if op == 15 && w[i + 1] == 5364 && w[i + 3] == u32::from_le_bytes(*b"main") {
                entry = true;
            }
            // OpVariable in TaskPayloadWorkgroupEXT (5402).
            if op == 59 && len >= 4 && w[i + 3] == 5402 {
                payload = true;
            }
            i += len;
        }
        assert!(entry, "no TaskEXT entry point main");
        assert!(payload, "no task payload variable");
    }
}
