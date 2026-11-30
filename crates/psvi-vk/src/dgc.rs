//! Raw bindings for `VK_EXT_device_generated_commands` (spec version 1).
//!
//! `ash` 0.38 (Vulkan headers 1.3.281) predates the extension (headers 1.3.296), so its handles,
//! enums, structs and entry points are declared here by hand. Every item mirrors
//! `vulkan_core.h` of Vulkan-Headers 1.4.363 (`#define VK_EXT_device_generated_commands 1`
//! block, lines 25351-25586; structure types lines 1363-1376; object types lines 1822-1823;
//! stage/access bits lines 2948, 3131-3132, 7203, 7288-7289; `VK_BUFFER_USAGE_2_PREPROCESS_*`
//! line 8308; `VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT` line 8377;
//! `VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT` line 23639). The layout tests at the bottom pin
//! size, alignment and every member offset against that header.
//!
//! Bindings only: nothing in the renderer enables the extension or records generated commands
//! yet. When `ash` is bumped to a version with `vk::GeneratedCommandsInfoEXT` and friends, this
//! module can be replaced by re-exports (the layouts are identical).

use std::ffi::{CStr, c_void};
use std::fmt;

use ash::vk;

/// `VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME`.
pub const EXTENSION_NAME: &CStr = c"VK_EXT_device_generated_commands";
/// `VK_EXT_DEVICE_GENERATED_COMMANDS_SPEC_VERSION`.
pub const SPEC_VERSION: u32 = 1;

/// `VkStructureType` values added by the extension.
pub mod s_type {
    use ash::vk::StructureType;

    pub const PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT: StructureType =
        StructureType::from_raw(1_000_572_000);
    pub const PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT: StructureType =
        StructureType::from_raw(1_000_572_001);
    pub const GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_002);
    pub const INDIRECT_EXECUTION_SET_CREATE_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_003);
    pub const GENERATED_COMMANDS_INFO_EXT: StructureType = StructureType::from_raw(1_000_572_004);
    pub const INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_006);
    pub const INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT: StructureType =
        StructureType::from_raw(1_000_572_007);
    pub const WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT: StructureType =
        StructureType::from_raw(1_000_572_008);
    pub const WRITE_INDIRECT_EXECUTION_SET_SHADER_EXT: StructureType =
        StructureType::from_raw(1_000_572_009);
    pub const INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_010);
    pub const INDIRECT_EXECUTION_SET_SHADER_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_011);
    pub const INDIRECT_EXECUTION_SET_SHADER_LAYOUT_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_012);
    pub const GENERATED_COMMANDS_PIPELINE_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_013);
    pub const GENERATED_COMMANDS_SHADER_INFO_EXT: StructureType =
        StructureType::from_raw(1_000_572_014);
}

/// `VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT`.
pub const OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT: vk::ObjectType =
    vk::ObjectType::from_raw(1_000_572_000);
/// `VK_OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT`.
pub const OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT: vk::ObjectType =
    vk::ObjectType::from_raw(1_000_572_001);

/// `VK_PIPELINE_STAGE_COMMAND_PREPROCESS_BIT_EXT`.
pub const PIPELINE_STAGE_COMMAND_PREPROCESS_EXT: vk::PipelineStageFlags =
    vk::PipelineStageFlags::from_raw(0x0002_0000);
/// `VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT`.
pub const PIPELINE_STAGE_2_COMMAND_PREPROCESS_EXT: vk::PipelineStageFlags2 =
    vk::PipelineStageFlags2::from_raw(0x0002_0000);
/// `VK_ACCESS_COMMAND_PREPROCESS_READ_BIT_EXT`.
pub const ACCESS_COMMAND_PREPROCESS_READ_EXT: vk::AccessFlags =
    vk::AccessFlags::from_raw(0x0002_0000);
/// `VK_ACCESS_COMMAND_PREPROCESS_WRITE_BIT_EXT`.
pub const ACCESS_COMMAND_PREPROCESS_WRITE_EXT: vk::AccessFlags =
    vk::AccessFlags::from_raw(0x0004_0000);
/// `VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT`.
pub const ACCESS_2_COMMAND_PREPROCESS_READ_EXT: vk::AccessFlags2 =
    vk::AccessFlags2::from_raw(0x0002_0000);
/// `VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT`.
pub const ACCESS_2_COMMAND_PREPROCESS_WRITE_EXT: vk::AccessFlags2 =
    vk::AccessFlags2::from_raw(0x0004_0000);
/// `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`.
pub const BUFFER_USAGE_2_PREPROCESS_BUFFER_EXT: vk::BufferUsageFlags2KHR =
    vk::BufferUsageFlags2KHR::from_raw(0x8000_0000);
/// `VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT`.
pub const PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT: vk::PipelineCreateFlags2KHR =
    vk::PipelineCreateFlags2KHR::from_raw(0x40_0000_0000);
/// `VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT`.
pub const SHADER_CREATE_INDIRECT_BINDABLE_EXT: vk::ShaderCreateFlagsEXT =
    vk::ShaderCreateFlagsEXT::from_raw(0x0000_0080);

macro_rules! dgc_handle {
    ($(#[$doc:meta])* $name:ident, $object_type:expr) => {
        $(#[$doc])*
        #[repr(transparent)]
        #[derive(Eq, PartialEq, Ord, PartialOrd, Clone, Copy, Hash, Default)]
        pub struct $name(u64);

        impl vk::Handle for $name {
            const TYPE: vk::ObjectType = $object_type;
            fn as_raw(self) -> u64 {
                self.0
            }
            fn from_raw(x: u64) -> Self {
                Self(x)
            }
        }

        impl $name {
            pub const fn null() -> Self {
                Self(0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "0x{:x}", self.0)
            }
        }
    };
}

dgc_handle!(
    /// `VkIndirectExecutionSetEXT` (non-dispatchable).
    IndirectExecutionSetEXT,
    OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT
);
dgc_handle!(
    /// `VkIndirectCommandsLayoutEXT` (non-dispatchable).
    IndirectCommandsLayoutEXT,
    OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT
);

/// `VkIndirectExecutionSetInfoTypeEXT`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct IndirectExecutionSetInfoTypeEXT(pub i32);

impl IndirectExecutionSetInfoTypeEXT {
    pub const PIPELINES: Self = Self(0);
    pub const SHADER_OBJECTS: Self = Self(1);
}

/// `VkIndirectCommandsTokenTypeEXT`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct IndirectCommandsTokenTypeEXT(pub i32);

impl IndirectCommandsTokenTypeEXT {
    pub const EXECUTION_SET: Self = Self(0);
    pub const PUSH_CONSTANT: Self = Self(1);
    pub const SEQUENCE_INDEX: Self = Self(2);
    pub const INDEX_BUFFER: Self = Self(3);
    pub const VERTEX_BUFFER: Self = Self(4);
    pub const DRAW_INDEXED: Self = Self(5);
    pub const DRAW: Self = Self(6);
    pub const DRAW_INDEXED_COUNT: Self = Self(7);
    pub const DRAW_COUNT: Self = Self(8);
    pub const DISPATCH: Self = Self(9);
    pub const PUSH_DATA: Self = Self(1_000_135_000);
    pub const PUSH_DATA_SEQUENCE_INDEX: Self = Self(1_000_135_001);
    pub const DRAW_MESH_TASKS_NV: Self = Self(1_000_202_002);
    pub const DRAW_MESH_TASKS_COUNT_NV: Self = Self(1_000_202_003);
    pub const DRAW_MESH_TASKS: Self = Self(1_000_328_000);
    pub const DRAW_MESH_TASKS_COUNT: Self = Self(1_000_328_001);
    pub const TRACE_RAYS2: Self = Self(1_000_386_004);
}

/// `VkIndirectCommandsInputModeFlagsEXT` (bits of `VkIndirectCommandsInputModeFlagBitsEXT`).
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct IndirectCommandsInputModeFlagsEXT(pub vk::Flags);

impl IndirectCommandsInputModeFlagsEXT {
    pub const VULKAN_INDEX_BUFFER: Self = Self(0x1);
    pub const DXGI_INDEX_BUFFER: Self = Self(0x2);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

/// `VkIndirectCommandsLayoutUsageFlagsEXT`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct IndirectCommandsLayoutUsageFlagsEXT(pub vk::Flags);

impl IndirectCommandsLayoutUsageFlagsEXT {
    pub const EXPLICIT_PREPROCESS: Self = Self(0x1);
    pub const UNORDERED_SEQUENCES: Self = Self(0x2);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for IndirectCommandsLayoutUsageFlagsEXT {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// `VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub device_generated_commands: vk::Bool32,
    pub dynamic_generated_pipeline_layout: vk::Bool32,
}

impl Default for PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
            p_next: std::ptr::null_mut(),
            device_generated_commands: vk::FALSE,
            dynamic_generated_pipeline_layout: vk::FALSE,
        }
    }
}

/// `VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub max_indirect_pipeline_count: u32,
    pub max_indirect_shader_object_count: u32,
    pub max_indirect_sequence_count: u32,
    pub max_indirect_commands_token_count: u32,
    pub max_indirect_commands_token_offset: u32,
    pub max_indirect_commands_indirect_stride: u32,
    pub supported_indirect_commands_input_modes: IndirectCommandsInputModeFlagsEXT,
    pub supported_indirect_commands_shader_stages: vk::ShaderStageFlags,
    pub supported_indirect_commands_shader_stages_pipeline_binding: vk::ShaderStageFlags,
    pub supported_indirect_commands_shader_stages_shader_binding: vk::ShaderStageFlags,
    pub device_generated_commands_transform_feedback: vk::Bool32,
    pub device_generated_commands_multi_draw_indirect_count: vk::Bool32,
}

impl Default for PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT,
            p_next: std::ptr::null_mut(),
            max_indirect_pipeline_count: 0,
            max_indirect_shader_object_count: 0,
            max_indirect_sequence_count: 0,
            max_indirect_commands_token_count: 0,
            max_indirect_commands_token_offset: 0,
            max_indirect_commands_indirect_stride: 0,
            supported_indirect_commands_input_modes: IndirectCommandsInputModeFlagsEXT::default(),
            supported_indirect_commands_shader_stages: vk::ShaderStageFlags::empty(),
            supported_indirect_commands_shader_stages_pipeline_binding: vk::ShaderStageFlags::empty(
            ),
            supported_indirect_commands_shader_stages_shader_binding: vk::ShaderStageFlags::empty(),
            device_generated_commands_transform_feedback: vk::FALSE,
            device_generated_commands_multi_draw_indirect_count: vk::FALSE,
        }
    }
}

/// `VkGeneratedCommandsMemoryRequirementsInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsMemoryRequirementsInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub indirect_execution_set: IndirectExecutionSetEXT,
    pub indirect_commands_layout: IndirectCommandsLayoutEXT,
    pub max_sequence_count: u32,
    pub max_draw_count: u32,
}

impl Default for GeneratedCommandsMemoryRequirementsInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT,
            p_next: std::ptr::null(),
            indirect_execution_set: IndirectExecutionSetEXT::null(),
            indirect_commands_layout: IndirectCommandsLayoutEXT::null(),
            max_sequence_count: 0,
            max_draw_count: 0,
        }
    }
}

/// `VkIndirectExecutionSetPipelineInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectExecutionSetPipelineInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub initial_pipeline: vk::Pipeline,
    pub max_pipeline_count: u32,
}

impl Default for IndirectExecutionSetPipelineInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT,
            p_next: std::ptr::null(),
            initial_pipeline: vk::Pipeline::null(),
            max_pipeline_count: 0,
        }
    }
}

/// `VkIndirectExecutionSetShaderLayoutInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectExecutionSetShaderLayoutInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub set_layout_count: u32,
    pub p_set_layouts: *const vk::DescriptorSetLayout,
}

impl Default for IndirectExecutionSetShaderLayoutInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::INDIRECT_EXECUTION_SET_SHADER_LAYOUT_INFO_EXT,
            p_next: std::ptr::null(),
            set_layout_count: 0,
            p_set_layouts: std::ptr::null(),
        }
    }
}

/// `VkIndirectExecutionSetShaderInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectExecutionSetShaderInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub shader_count: u32,
    pub p_initial_shaders: *const vk::ShaderEXT,
    pub p_set_layout_infos: *const IndirectExecutionSetShaderLayoutInfoEXT,
    pub max_shader_count: u32,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const vk::PushConstantRange,
}

impl Default for IndirectExecutionSetShaderInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::INDIRECT_EXECUTION_SET_SHADER_INFO_EXT,
            p_next: std::ptr::null(),
            shader_count: 0,
            p_initial_shaders: std::ptr::null(),
            p_set_layout_infos: std::ptr::null(),
            max_shader_count: 0,
            push_constant_range_count: 0,
            p_push_constant_ranges: std::ptr::null(),
        }
    }
}

/// `VkIndirectExecutionSetInfoEXT` (selected by [`IndirectExecutionSetCreateInfoEXT::ty`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub union IndirectExecutionSetInfoEXT {
    pub p_pipeline_info: *const IndirectExecutionSetPipelineInfoEXT,
    pub p_shader_info: *const IndirectExecutionSetShaderInfoEXT,
}

impl Default for IndirectExecutionSetInfoEXT {
    fn default() -> Self {
        Self {
            p_pipeline_info: std::ptr::null(),
        }
    }
}

impl fmt::Debug for IndirectExecutionSetInfoEXT {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IndirectExecutionSetInfoEXT { .. }")
    }
}

/// `VkIndirectExecutionSetCreateInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectExecutionSetCreateInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: IndirectExecutionSetInfoTypeEXT,
    pub info: IndirectExecutionSetInfoEXT,
}

impl Default for IndirectExecutionSetCreateInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::INDIRECT_EXECUTION_SET_CREATE_INFO_EXT,
            p_next: std::ptr::null(),
            ty: IndirectExecutionSetInfoTypeEXT::PIPELINES,
            info: IndirectExecutionSetInfoEXT::default(),
        }
    }
}

/// `VkGeneratedCommandsInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub shader_stages: vk::ShaderStageFlags,
    pub indirect_execution_set: IndirectExecutionSetEXT,
    pub indirect_commands_layout: IndirectCommandsLayoutEXT,
    pub indirect_address: vk::DeviceAddress,
    pub indirect_address_size: vk::DeviceSize,
    pub preprocess_address: vk::DeviceAddress,
    pub preprocess_size: vk::DeviceSize,
    pub max_sequence_count: u32,
    pub sequence_count_address: vk::DeviceAddress,
    pub max_draw_count: u32,
}

impl Default for GeneratedCommandsInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::GENERATED_COMMANDS_INFO_EXT,
            p_next: std::ptr::null(),
            shader_stages: vk::ShaderStageFlags::empty(),
            indirect_execution_set: IndirectExecutionSetEXT::null(),
            indirect_commands_layout: IndirectCommandsLayoutEXT::null(),
            indirect_address: 0,
            indirect_address_size: 0,
            preprocess_address: 0,
            preprocess_size: 0,
            max_sequence_count: 0,
            sequence_count_address: 0,
            max_draw_count: 0,
        }
    }
}

/// `VkWriteIndirectExecutionSetPipelineEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WriteIndirectExecutionSetPipelineEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub index: u32,
    pub pipeline: vk::Pipeline,
}

impl Default for WriteIndirectExecutionSetPipelineEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT,
            p_next: std::ptr::null(),
            index: 0,
            pipeline: vk::Pipeline::null(),
        }
    }
}

/// `VkIndirectCommandsPushConstantTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndirectCommandsPushConstantTokenEXT {
    pub update_range: vk::PushConstantRange,
}

/// `VkIndirectCommandsVertexBufferTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndirectCommandsVertexBufferTokenEXT {
    pub vertex_binding_unit: u32,
}

/// `VkIndirectCommandsIndexBufferTokenEXT` (`mode` is a single
/// `VkIndirectCommandsInputModeFlagBitsEXT`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndirectCommandsIndexBufferTokenEXT {
    pub mode: IndirectCommandsInputModeFlagsEXT,
}

/// `VkIndirectCommandsExecutionSetTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndirectCommandsExecutionSetTokenEXT {
    pub ty: IndirectExecutionSetInfoTypeEXT,
    pub shader_stages: vk::ShaderStageFlags,
}

/// `VkIndirectCommandsTokenDataEXT` (selected by [`IndirectCommandsLayoutTokenEXT::ty`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub union IndirectCommandsTokenDataEXT {
    pub p_push_constant: *const IndirectCommandsPushConstantTokenEXT,
    pub p_vertex_buffer: *const IndirectCommandsVertexBufferTokenEXT,
    pub p_index_buffer: *const IndirectCommandsIndexBufferTokenEXT,
    pub p_execution_set: *const IndirectCommandsExecutionSetTokenEXT,
}

impl Default for IndirectCommandsTokenDataEXT {
    fn default() -> Self {
        Self {
            p_push_constant: std::ptr::null(),
        }
    }
}

impl fmt::Debug for IndirectCommandsTokenDataEXT {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IndirectCommandsTokenDataEXT { .. }")
    }
}

/// `VkIndirectCommandsLayoutTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectCommandsLayoutTokenEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: IndirectCommandsTokenTypeEXT,
    pub data: IndirectCommandsTokenDataEXT,
    pub offset: u32,
}

impl Default for IndirectCommandsLayoutTokenEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
            p_next: std::ptr::null(),
            ty: IndirectCommandsTokenTypeEXT::EXECUTION_SET,
            data: IndirectCommandsTokenDataEXT::default(),
            offset: 0,
        }
    }
}

/// `VkIndirectCommandsLayoutCreateInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectCommandsLayoutCreateInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub flags: IndirectCommandsLayoutUsageFlagsEXT,
    pub shader_stages: vk::ShaderStageFlags,
    pub indirect_stride: u32,
    pub pipeline_layout: vk::PipelineLayout,
    pub token_count: u32,
    pub p_tokens: *const IndirectCommandsLayoutTokenEXT,
}

impl Default for IndirectCommandsLayoutCreateInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
            p_next: std::ptr::null(),
            flags: IndirectCommandsLayoutUsageFlagsEXT::default(),
            shader_stages: vk::ShaderStageFlags::empty(),
            indirect_stride: 0,
            pipeline_layout: vk::PipelineLayout::null(),
            token_count: 0,
            p_tokens: std::ptr::null(),
        }
    }
}

/// `VkDrawIndirectCountIndirectCommandEXT` (GPU-side record for the `*_COUNT` tokens).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawIndirectCountIndirectCommandEXT {
    pub buffer_address: vk::DeviceAddress,
    pub stride: u32,
    pub command_count: u32,
}

/// `VkBindVertexBufferIndirectCommandEXT` (GPU-side record for `VERTEX_BUFFER` tokens).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindVertexBufferIndirectCommandEXT {
    pub buffer_address: vk::DeviceAddress,
    pub size: u32,
    pub stride: u32,
}

/// `VkBindIndexBufferIndirectCommandEXT` (GPU-side record for `INDEX_BUFFER` tokens).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindIndexBufferIndirectCommandEXT {
    pub buffer_address: vk::DeviceAddress,
    pub size: u32,
    pub index_type: vk::IndexType,
}

/// `VkGeneratedCommandsPipelineInfoEXT` (chained into [`GeneratedCommandsInfoEXT`] or
/// [`GeneratedCommandsMemoryRequirementsInfoEXT`] when no execution set is used).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsPipelineInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline: vk::Pipeline,
}

impl Default for GeneratedCommandsPipelineInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::GENERATED_COMMANDS_PIPELINE_INFO_EXT,
            p_next: std::ptr::null_mut(),
            pipeline: vk::Pipeline::null(),
        }
    }
}

/// `VkGeneratedCommandsShaderInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsShaderInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_count: u32,
    pub p_shaders: *const vk::ShaderEXT,
}

impl Default for GeneratedCommandsShaderInfoEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::GENERATED_COMMANDS_SHADER_INFO_EXT,
            p_next: std::ptr::null_mut(),
            shader_count: 0,
            p_shaders: std::ptr::null(),
        }
    }
}

/// `VkWriteIndirectExecutionSetShaderEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WriteIndirectExecutionSetShaderEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub index: u32,
    pub shader: vk::ShaderEXT,
}

impl Default for WriteIndirectExecutionSetShaderEXT {
    fn default() -> Self {
        Self {
            s_type: s_type::WRITE_INDIRECT_EXECUTION_SET_SHADER_EXT,
            p_next: std::ptr::null(),
            index: 0,
            shader: vk::ShaderEXT::null(),
        }
    }
}

/// `PFN_vkGetGeneratedCommandsMemoryRequirementsEXT`.
pub type PfnGetGeneratedCommandsMemoryRequirementsEXT = unsafe extern "system" fn(
    device: vk::Device,
    p_info: *const GeneratedCommandsMemoryRequirementsInfoEXT,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
);
/// `PFN_vkCmdPreprocessGeneratedCommandsEXT`.
pub type PfnCmdPreprocessGeneratedCommandsEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    p_generated_commands_info: *const GeneratedCommandsInfoEXT,
    state_command_buffer: vk::CommandBuffer,
);
/// `PFN_vkCmdExecuteGeneratedCommandsEXT`.
pub type PfnCmdExecuteGeneratedCommandsEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    is_preprocessed: vk::Bool32,
    p_generated_commands_info: *const GeneratedCommandsInfoEXT,
);
/// `PFN_vkCreateIndirectCommandsLayoutEXT`.
pub type PfnCreateIndirectCommandsLayoutEXT = unsafe extern "system" fn(
    device: vk::Device,
    p_create_info: *const IndirectCommandsLayoutCreateInfoEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_indirect_commands_layout: *mut IndirectCommandsLayoutEXT,
) -> vk::Result;
/// `PFN_vkDestroyIndirectCommandsLayoutEXT`.
pub type PfnDestroyIndirectCommandsLayoutEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_commands_layout: IndirectCommandsLayoutEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
);
/// `PFN_vkCreateIndirectExecutionSetEXT`.
pub type PfnCreateIndirectExecutionSetEXT = unsafe extern "system" fn(
    device: vk::Device,
    p_create_info: *const IndirectExecutionSetCreateInfoEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_indirect_execution_set: *mut IndirectExecutionSetEXT,
) -> vk::Result;
/// `PFN_vkDestroyIndirectExecutionSetEXT`.
pub type PfnDestroyIndirectExecutionSetEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_execution_set: IndirectExecutionSetEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
);
/// `PFN_vkUpdateIndirectExecutionSetPipelineEXT`.
pub type PfnUpdateIndirectExecutionSetPipelineEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_execution_set: IndirectExecutionSetEXT,
    execution_set_write_count: u32,
    p_execution_set_writes: *const WriteIndirectExecutionSetPipelineEXT,
);
/// `PFN_vkUpdateIndirectExecutionSetShaderEXT`.
pub type PfnUpdateIndirectExecutionSetShaderEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_execution_set: IndirectExecutionSetEXT,
    execution_set_write_count: u32,
    p_execution_set_writes: *const WriteIndirectExecutionSetShaderEXT,
);

/// The extension's device-level entry points, in header order.
#[derive(Clone, Copy)]
pub struct DeviceFn {
    pub get_generated_commands_memory_requirements: PfnGetGeneratedCommandsMemoryRequirementsEXT,
    pub cmd_preprocess_generated_commands: PfnCmdPreprocessGeneratedCommandsEXT,
    pub cmd_execute_generated_commands: PfnCmdExecuteGeneratedCommandsEXT,
    pub create_indirect_commands_layout: PfnCreateIndirectCommandsLayoutEXT,
    pub destroy_indirect_commands_layout: PfnDestroyIndirectCommandsLayoutEXT,
    pub create_indirect_execution_set: PfnCreateIndirectExecutionSetEXT,
    pub destroy_indirect_execution_set: PfnDestroyIndirectExecutionSetEXT,
    pub update_indirect_execution_set_pipeline: PfnUpdateIndirectExecutionSetPipelineEXT,
    pub update_indirect_execution_set_shader: PfnUpdateIndirectExecutionSetShaderEXT,
}

impl fmt::Debug for DeviceFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("dgc::DeviceFn { .. }")
    }
}

/// Entry-point names, in the order of the [`DeviceFn`] fields.
pub const COMMAND_NAMES: [&CStr; 9] = [
    c"vkGetGeneratedCommandsMemoryRequirementsEXT",
    c"vkCmdPreprocessGeneratedCommandsEXT",
    c"vkCmdExecuteGeneratedCommandsEXT",
    c"vkCreateIndirectCommandsLayoutEXT",
    c"vkDestroyIndirectCommandsLayoutEXT",
    c"vkCreateIndirectExecutionSetEXT",
    c"vkDestroyIndirectExecutionSetEXT",
    c"vkUpdateIndirectExecutionSetPipelineEXT",
    c"vkUpdateIndirectExecutionSetShaderEXT",
];

impl DeviceFn {
    /// Resolves every entry point with `lookup` (normally `vkGetDeviceProcAddr` on a device
    /// created with [`EXTENSION_NAME`] enabled). `None` when any of them is missing.
    ///
    /// # Safety
    /// Each non-null pointer `lookup` returns for a name in [`COMMAND_NAMES`] must be that
    /// Vulkan command, i.e. have the matching `PFN_vk*EXT` signature.
    pub unsafe fn load_with(
        mut lookup: impl FnMut(&CStr) -> vk::PFN_vkVoidFunction,
    ) -> Option<Self> {
        let mut f = [None; 9];
        for (slot, name) in f.iter_mut().zip(COMMAND_NAMES) {
            *slot = Some(lookup(name)?);
        }
        let [a, b, c, d, e, g, h, i, j] = f.map(|p| p.expect("filled above"));
        // SAFETY: caller contract: each pointer is the command named at the same index of
        // `COMMAND_NAMES`, whose C signature is the `Pfn*` type it is transmuted to (same
        // order as the fields). Function pointers have the same size for every signature.
        unsafe {
            Some(Self {
                get_generated_commands_memory_requirements: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnGetGeneratedCommandsMemoryRequirementsEXT,
                >(a),
                cmd_preprocess_generated_commands: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnCmdPreprocessGeneratedCommandsEXT,
                >(b),
                cmd_execute_generated_commands: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnCmdExecuteGeneratedCommandsEXT,
                >(c),
                create_indirect_commands_layout: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnCreateIndirectCommandsLayoutEXT,
                >(d),
                destroy_indirect_commands_layout: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnDestroyIndirectCommandsLayoutEXT,
                >(e),
                create_indirect_execution_set: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnCreateIndirectExecutionSetEXT,
                >(g),
                destroy_indirect_execution_set: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnDestroyIndirectExecutionSetEXT,
                >(h),
                update_indirect_execution_set_pipeline: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnUpdateIndirectExecutionSetPipelineEXT,
                >(i),
                update_indirect_execution_set_shader: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    PfnUpdateIndirectExecutionSetShaderEXT,
                >(j),
            })
        }
    }

    /// Loads the entry points of `device` through `vkGetDeviceProcAddr`.
    ///
    /// # Safety
    /// `device` must be a device of `instance` created with [`EXTENSION_NAME`] enabled.
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Option<Self> {
        // SAFETY: caller contract; `vkGetDeviceProcAddr` returns the device's command for the
        // given name (or null), so every pointer has the signature `load_with` expects.
        unsafe { Self::load_with(|name| instance.get_device_proc_addr(device, name.as_ptr())) }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    /// Asserts size, alignment and member offsets of a struct. Expected values are the C layout
    /// of the `vulkan_core.h` 1.4.363 declaration on 64-bit targets (pointers, handles and
    /// `VkDeviceAddress`/`VkDeviceSize` 8 bytes, enums/flags/`VkBool32`/`uint32_t` 4 bytes).
    macro_rules! layout {
        ($t:ty, size $s:expr, align $a:expr, { $($f:ident: $o:expr),* $(,)? }) => {{
            assert_eq!(size_of::<$t>(), $s, "size_of {}", stringify!($t));
            assert_eq!(align_of::<$t>(), $a, "align_of {}", stringify!($t));
            $(assert_eq!(offset_of!($t, $f), $o, "{}::{}", stringify!($t), stringify!($f));)*
        }};
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn struct_layouts_match_vulkan_core_h() {
        layout!(PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT, size 24, align 8, {
            s_type: 0, p_next: 8, device_generated_commands: 16,
            dynamic_generated_pipeline_layout: 20,
        });
        layout!(PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT, size 64, align 8, {
            s_type: 0, p_next: 8,
            max_indirect_pipeline_count: 16,
            max_indirect_shader_object_count: 20,
            max_indirect_sequence_count: 24,
            max_indirect_commands_token_count: 28,
            max_indirect_commands_token_offset: 32,
            max_indirect_commands_indirect_stride: 36,
            supported_indirect_commands_input_modes: 40,
            supported_indirect_commands_shader_stages: 44,
            supported_indirect_commands_shader_stages_pipeline_binding: 48,
            supported_indirect_commands_shader_stages_shader_binding: 52,
            device_generated_commands_transform_feedback: 56,
            device_generated_commands_multi_draw_indirect_count: 60,
        });
        layout!(GeneratedCommandsMemoryRequirementsInfoEXT, size 40, align 8, {
            s_type: 0, p_next: 8, indirect_execution_set: 16, indirect_commands_layout: 24,
            max_sequence_count: 32, max_draw_count: 36,
        });
        layout!(IndirectExecutionSetPipelineInfoEXT, size 32, align 8, {
            s_type: 0, p_next: 8, initial_pipeline: 16, max_pipeline_count: 24,
        });
        layout!(IndirectExecutionSetShaderLayoutInfoEXT, size 32, align 8, {
            s_type: 0, p_next: 8, set_layout_count: 16, p_set_layouts: 24,
        });
        layout!(IndirectExecutionSetShaderInfoEXT, size 56, align 8, {
            s_type: 0, p_next: 8, shader_count: 16, p_initial_shaders: 24,
            p_set_layout_infos: 32, max_shader_count: 40, push_constant_range_count: 44,
            p_push_constant_ranges: 48,
        });
        layout!(IndirectExecutionSetInfoEXT, size 8, align 8, {
            p_pipeline_info: 0, p_shader_info: 0,
        });
        layout!(IndirectExecutionSetCreateInfoEXT, size 32, align 8, {
            s_type: 0, p_next: 8, ty: 16, info: 24,
        });
        layout!(GeneratedCommandsInfoEXT, size 96, align 8, {
            s_type: 0, p_next: 8, shader_stages: 16, indirect_execution_set: 24,
            indirect_commands_layout: 32, indirect_address: 40, indirect_address_size: 48,
            preprocess_address: 56, preprocess_size: 64, max_sequence_count: 72,
            sequence_count_address: 80, max_draw_count: 88,
        });
        layout!(WriteIndirectExecutionSetPipelineEXT, size 32, align 8, {
            s_type: 0, p_next: 8, index: 16, pipeline: 24,
        });
        layout!(IndirectCommandsPushConstantTokenEXT, size 12, align 4, { update_range: 0 });
        layout!(IndirectCommandsVertexBufferTokenEXT, size 4, align 4, { vertex_binding_unit: 0 });
        layout!(IndirectCommandsIndexBufferTokenEXT, size 4, align 4, { mode: 0 });
        layout!(IndirectCommandsExecutionSetTokenEXT, size 8, align 4, {
            ty: 0, shader_stages: 4,
        });
        layout!(IndirectCommandsTokenDataEXT, size 8, align 8, {
            p_push_constant: 0, p_vertex_buffer: 0, p_index_buffer: 0, p_execution_set: 0,
        });
        layout!(IndirectCommandsLayoutTokenEXT, size 40, align 8, {
            s_type: 0, p_next: 8, ty: 16, data: 24, offset: 32,
        });
        layout!(IndirectCommandsLayoutCreateInfoEXT, size 56, align 8, {
            s_type: 0, p_next: 8, flags: 16, shader_stages: 20, indirect_stride: 24,
            pipeline_layout: 32, token_count: 40, p_tokens: 48,
        });
        layout!(DrawIndirectCountIndirectCommandEXT, size 16, align 8, {
            buffer_address: 0, stride: 8, command_count: 12,
        });
        layout!(BindVertexBufferIndirectCommandEXT, size 16, align 8, {
            buffer_address: 0, size: 8, stride: 12,
        });
        layout!(BindIndexBufferIndirectCommandEXT, size 16, align 8, {
            buffer_address: 0, size: 8, index_type: 12,
        });
        layout!(GeneratedCommandsPipelineInfoEXT, size 24, align 8, {
            s_type: 0, p_next: 8, pipeline: 16,
        });
        layout!(GeneratedCommandsShaderInfoEXT, size 32, align 8, {
            s_type: 0, p_next: 8, shader_count: 16, p_shaders: 24,
        });
        layout!(WriteIndirectExecutionSetShaderEXT, size 32, align 8, {
            s_type: 0, p_next: 8, index: 16, shader: 24,
        });
    }

    #[test]
    fn scalar_types_are_c_sized() {
        assert_eq!(size_of::<IndirectExecutionSetEXT>(), 8);
        assert_eq!(size_of::<IndirectCommandsLayoutEXT>(), 8);
        assert_eq!(size_of::<IndirectExecutionSetInfoTypeEXT>(), 4);
        assert_eq!(size_of::<IndirectCommandsTokenTypeEXT>(), 4);
        assert_eq!(size_of::<IndirectCommandsInputModeFlagsEXT>(), 4);
        assert_eq!(size_of::<IndirectCommandsLayoutUsageFlagsEXT>(), 4);
        assert_eq!(
            size_of::<Option<PfnCmdExecuteGeneratedCommandsEXT>>(),
            size_of::<usize>()
        );
    }

    /// `VkStructureType`, `VkObjectType`, token and flag values (vulkan_core.h 1363-1376,
    /// 1822-1823, the `VkIndirectCommandsTokenTypeEXT` enum of the extension block, 8308, 8377).
    #[test]
    fn enum_values_match_vulkan_core_h() {
        let st = [
            s_type::PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
            s_type::PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT,
            s_type::GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT,
            s_type::INDIRECT_EXECUTION_SET_CREATE_INFO_EXT,
            s_type::GENERATED_COMMANDS_INFO_EXT,
            s_type::INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
            s_type::INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
            s_type::WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT,
            s_type::WRITE_INDIRECT_EXECUTION_SET_SHADER_EXT,
            s_type::INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT,
            s_type::INDIRECT_EXECUTION_SET_SHADER_INFO_EXT,
            s_type::INDIRECT_EXECUTION_SET_SHADER_LAYOUT_INFO_EXT,
            s_type::GENERATED_COMMANDS_PIPELINE_INFO_EXT,
            s_type::GENERATED_COMMANDS_SHADER_INFO_EXT,
        ]
        .map(|s| s.as_raw() - 1_000_572_000);
        // Offset 5 is not assigned by the extension.
        assert_eq!(st, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
        assert_eq!(
            OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT.as_raw(),
            1_000_572_000
        );
        assert_eq!(
            OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT.as_raw(),
            1_000_572_001
        );
        assert_eq!(
            <IndirectExecutionSetEXT as vk::Handle>::TYPE.as_raw(),
            1_000_572_001
        );
        assert_eq!(IndirectCommandsTokenTypeEXT::DISPATCH.0, 9);
        assert_eq!(
            IndirectCommandsTokenTypeEXT::DRAW_MESH_TASKS.0,
            1_000_328_000
        );
        assert_eq!(
            IndirectCommandsTokenTypeEXT::DRAW_MESH_TASKS_COUNT.0,
            1_000_328_001
        );
        assert_eq!(PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT.as_raw(), 1 << 38);
        assert_eq!(BUFFER_USAGE_2_PREPROCESS_BUFFER_EXT.as_raw(), 1 << 31);
        assert_eq!(
            EXTENSION_NAME.to_bytes(),
            b"VK_EXT_device_generated_commands"
        );
    }

    #[test]
    fn defaults_carry_their_s_type() {
        assert_eq!(
            GeneratedCommandsInfoEXT::default().s_type,
            s_type::GENERATED_COMMANDS_INFO_EXT
        );
        assert_eq!(
            IndirectCommandsLayoutCreateInfoEXT::default().s_type,
            s_type::INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT
        );
        assert_eq!(
            PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::default().s_type,
            s_type::PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT
        );
    }

    unsafe extern "system" fn stub() {}

    #[test]
    fn load_with_needs_every_command() {
        let mut asked = Vec::new();
        // SAFETY: the loader is never called through: the stub stands in for every command and
        // the resulting table is only inspected, not invoked.
        let all = unsafe {
            DeviceFn::load_with(|n| {
                asked.push(n.to_owned());
                Some(stub as unsafe extern "system" fn())
            })
        };
        assert!(all.is_some());
        assert_eq!(asked, COMMAND_NAMES.map(CStr::to_owned));
        // SAFETY: as above; one missing command makes the whole table unavailable.
        let missing = unsafe {
            DeviceFn::load_with(|n| {
                (n != c"vkCmdExecuteGeneratedCommandsEXT")
                    .then_some(stub as unsafe extern "system" fn())
            })
        };
        assert!(missing.is_none());
    }
}
