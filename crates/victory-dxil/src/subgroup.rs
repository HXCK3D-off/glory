//! A vertex stage that reads `SubgroupLocalInvocationId` on a device that does not offer subgroups in
//! the vertex stage.
//!
//! `dxil-spirv` maps the DXIL intrinsic `WaveGetLaneIndex` to `BuiltIn SubgroupLocalInvocationId`
//! (`opcodes_dxil_builtins.cpp:254`), which is legal SPIR-V in any execution model once
//! `GroupNonUniform` is declared. It is valid **Vulkan** only when the device reports
//! `VK_SHADER_STAGE_VERTEX_BIT` in `VkPhysicalDeviceSubgroupProperties::supportedStages`, and this
//! device reports `FRAGMENT|COMPUTE`. The value is then undefined, and a module that forms a buffer
//! index from it computes an arbitrary index.
//!
//! The substitution is `0` because that is what a single-lane subgroup reports, which is the
//! semantics a title calling `WaveGetLaneIndex` in a vertex stage is most likely relying on. A title
//! that wanted the vertex index would have read `VertexIndex`.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::Stage;

/// `VkShaderStageFlagBits::VK_SHADER_STAGE_VERTEX_BIT`.
pub const VERTEX_STAGE: u32 = 0x1;

const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const DECORATION_BUILTIN: u32 = 11;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const STORAGE_INPUT: u32 = 1;
const STORAGE_PRIVATE: u32 = 7;

static SUBGROUP_STAGES: AtomicU32 = AtomicU32::new(0);

/// Records what the device reported for `VkPhysicalDeviceSubgroupProperties::supportedStages`.
/// Called once, at device creation, beside the pipeline's own copy of the same mask.
pub fn set_subgroup_stages(mask: u32) {
    SUBGROUP_STAGES.store(mask, Ordering::Relaxed);
}

/// The stage mask the device reported.
pub fn subgroup_stages() -> u32 {
    SUBGROUP_STAGES.load(Ordering::Relaxed)
}

/// Replaces a vertex stage's `SubgroupLocalInvocationId` input with a private variable holding `0`,
/// when the device does not offer subgroups in the vertex stage.
///
/// Returns the line to print, or `None` when there is nothing to say. A module that carries the
/// builtin always returns a line, including when the rewrite is refused: a silent refusal and a
/// module that never had the builtin read identically in the log.
pub fn legalise_vertex_subgroups(words: &mut Vec<u32>, stage: Stage) -> Option<String> {
    if stage != Stage::Vertex {
        return None;
    }
    let stages = subgroup_stages();
    if stages & VERTEX_STAGE != 0 {
        return None;
    }

    let mut list: Vec<(u16, Vec<u32>)> = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let word = words[at];
        let opcode = (word & 0xFFFF) as u16;
        let length = (word >> 16) as usize;
        if length == 0 || at + length > words.len() {
            return Some(format!(
                "subgroup-input: refused, the module does not parse at word {at} device_stages=0x{stages:08x}"
            ));
        }
        list.push((opcode, words[at + 1..at + length].to_vec()));
        at += length;
    }

    let mut target = None;
    for (opcode, operands) in &list {
        if *opcode == OP_DECORATE
            && operands.len() >= 3
            && operands[1] == DECORATION_BUILTIN
            && operands[2] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
        {
            target = Some(operands[0]);
        }
    }
    let Some(target) = target else {
        return None;
    };

    let Some(pointer) = list
        .iter()
        .find(|(opcode, operands)| {
            *opcode == OP_VARIABLE
                && operands.len() >= 3
                && operands[1] == target
                && operands[2] == STORAGE_INPUT
        })
        .map(|(_, operands)| operands[0])
    else {
        return Some(format!(
            "subgroup-input: refused, BuiltIn {BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID} is on %{target} which is not an Input variable device_stages=0x{stages:08x}"
        ));
    };
    let Some(pointee) = list
        .iter()
        .find(|(opcode, operands)| {
            *opcode == OP_TYPE_POINTER && operands.len() >= 3 && operands[0] == pointer
        })
        .map(|(_, operands)| operands[2])
    else {
        return Some(format!(
            "subgroup-input: refused, no OpTypePointer for %{pointer} device_stages=0x{stages:08x}"
        ));
    };
    // `OpConstant` needs a scalar type. A vector builtin would need `OpConstantComposite`, and this
    // refuses by name rather than emitting a module the driver would reject for a different reason.
    let scalar = list.iter().any(|(opcode, operands)| {
        (*opcode == OP_TYPE_INT || *opcode == OP_TYPE_FLOAT)
            && operands.len() >= 2
            && operands[0] == pointee
    });
    if !scalar {
        return Some(format!(
            "subgroup-input: refused, %{pointee} is not a scalar type so no OpConstant can stand in device_stages=0x{stages:08x}"
        ));
    }

    let bound = words[3];
    let zero = bound;
    let mut out: Vec<(u16, Vec<u32>)> = Vec::with_capacity(list.len() + 1);
    for (opcode, operands) in list {
        if opcode == OP_DECORATE
            && operands.len() >= 3
            && operands[0] == target
            && operands[1] == DECORATION_BUILTIN
            && operands[2] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
        {
            continue;
        }
        if opcode == OP_VARIABLE && operands.len() >= 3 && operands[1] == target {
            out.push((OP_VARIABLE, vec![operands[0], target, STORAGE_PRIVATE, zero]));
            continue;
        }
        out.push((opcode, operands));
    }
    let Some(insert_at) = out.iter().position(|(opcode, _)| *opcode == OP_VARIABLE) else {
        return Some(format!(
            "subgroup-input: refused, the module has no OpVariable to place the constant before device_stages=0x{stages:08x}"
        ));
    };
    out.insert(insert_at, (OP_CONSTANT, vec![pointee, zero, 0]));

    let mut assembled: Vec<u32> = words[..5].to_vec();
    assembled[3] = bound + 1;
    for (opcode, operands) in &out {
        assembled.push((((1 + operands.len()) as u32) << 16) | u32::from(*opcode));
        assembled.extend_from_slice(operands);
    }
    *words = assembled;
    Some(format!(
        "subgroup-input: substituted=0 builtin={BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID} variable=%{target} device_stages=0x{stages:08x} reason=the device does not offer subgroups in the vertex stage"
    ))
}
