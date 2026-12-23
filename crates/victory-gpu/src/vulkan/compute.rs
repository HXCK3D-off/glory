//! A compute pipeline this host can create, dispatch, and read back.
//!
//! The port has never run a compute dispatch: `pipeline::create_compute` existed and nothing
//! called it. This module is the smallest thing that can be called a compute path — one
//! storage buffer, one workgroup size, one dispatch — so that the pieces a title's own pass
//! would need (module, descriptor set, pipeline, dispatch, and the way a dispatch's writes come
//! back to this process) are proved separately from the question of whether the title's
//! console program can be translated. It writes a pattern that is a function of the invocation
//! index, so a word that is wrong is wrong in a way a reader can name.

use anyhow::{anyhow, Context, Result};
use ash::vk;

/// One compute pipeline and the buffer its single storage binding points at.
///
/// Owned for the life of the device: nothing in this host destroys a built pipeline, and this
/// is built at most once per run.
pub struct Probe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub pool: vk::DescriptorPool,
    pub set: vk::DescriptorSet,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    /// The buffer's size, and the number of words the stand-in writes.
    pub bytes: u64,
    /// The workgroup size the module declares, as the dispatch arithmetic needs it.
    pub local: u32,
    pub entry: String,
}

/// The number of words the stand-in writes, and so the buffer this host allocates: one page,
/// which is the unit the sampled-page watch hashes.
pub const WORDS: u64 = 1024;

/// A compute pipeline built from a module this host did not write: the title's own program, out
/// of the bake, for the state its dispatch names.
///
/// Only the pipeline and its layout are made here. Its descriptor sets are the next question and
/// are deliberately not guessed: the layout says what the module declares, and the log carries
/// that list so the bindings a dispatch needs can be named before anything is bound to them.
pub struct Module {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    /// The module's own bindings, `set:binding:kind:count@format`, ascending.
    pub bindings: String,
    pub push_constants: u32,
    pub words: usize,
    pub entry: String,
}

/// Creates the pipeline for `words`, and says what it declares.
///
/// # Safety
///
/// `device` must be live and `words` a complete SPIR-V module whose entry point is `entry`.
pub unsafe fn from_module(
    device: &ash::Device,
    words: &[u32],
    entry: &str,
) -> Result<Module> {
    let reflected = crate::vulkan::reflect::module(words)
        .context("reflecting the compute module this host was handed")?;
    let bindings: Vec<String> = reflected
        .set(0)
        .into_iter()
        .chain(reflected.set(1))
        .chain(reflected.set(2))
        .chain(reflected.set(3))
        .map(|binding| {
            format!(
                "{}:{}:{:?}:{}@{}",
                binding.set,
                binding.binding,
                binding.kind,
                binding.count,
                binding.format
            )
        })
        .collect();
    let layouts = crate::vulkan::descriptor::layouts(
        device,
        &[&reflected],
        vk::ShaderStageFlags::COMPUTE,
    )
    .context("the compute module's descriptor layouts")?;
    let stage = unsafe {
        crate::vulkan::pipeline::Stage::new(
            device,
            words,
            std::ffi::CString::new(entry).context("the compute module's entry point name")?,
        )
    }
    .context("the compute module's shader module")?;
    let pipeline = unsafe {
        crate::vulkan::pipeline::create_compute(
            device,
            &crate::vulkan::pipeline::Compute {
                layout: layouts.pipeline,
                stage: &stage,
            },
        )
    }
    .context("creating the compute pipeline for the title's own module")?;
    unsafe { stage.destroy(device) };
    Ok(Module {
        pipeline,
        layout: layouts.pipeline,
        bindings: bindings.join(","),
        push_constants: reflected.push_constants,
        words: words.len(),
        entry: entry.to_owned(),
    })
}

/// The control triangle: a vertex stage with three hard positions and a pixel stage that paints
/// magenta, assembled here from WGSL so the diagnostic depends on nothing of the title's -- no dxbc
/// container, no push block, no window fill. Its three vertices cover the target, so a frame that
/// shows it has been painted by this host's own pipeline and nothing else.
pub fn control_triangle() -> Result<(Vec<u32>, Vec<u32>, String, String)> {
    let vertex = r#"
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  var positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  return vec4<f32>(positions[index], 0.0, 1.0);
}
"#;
    let fragment = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
"#;
    let vertex = build_stage(vertex, naga::ShaderStage::Vertex, "vs_main")?;
    let fragment = build_stage(fragment, naga::ShaderStage::Fragment, "fs_main")?;
    Ok((vertex, fragment, "vs_main".to_owned(), "fs_main".to_owned()))
}

/// `VICTORY_FRAG_PASSTHROUGH=1`: a fragment stage that returns its single location-0 varying, so a
/// state whose own pixel module computes black can be drawn with the varying alone. The type is the
/// one the replaced module declared for its output: a stage that declared another type would fail
/// the create, which would read as the state being undrawable rather than as the varying being read.
pub fn fragment_passthrough(colour_type: &str) -> Result<Vec<u32>> {
    let source = format!(
        r#"
@fragment
fn fs_main(@location(0) colour: {colour_type}) -> @location(0) {colour_type} {{
  return colour;
}}
"#
    );
    build_stage(&source, naga::ShaderStage::Fragment, "fs_main")
}

/// One WGSL stage through naga, shared by every stage this host assembles, so a control and the
/// pass-through it is compared against cannot drift apart in how they are compiled.
fn build_stage(source: &str, stage: naga::ShaderStage, entry: &str) -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| anyhow!("a host stage does not parse: {error}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|error| anyhow!("a host stage does not validate: {error}"))?;
    let options = naga::back::spv::Options::default();
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry.to_owned(),
    };
    naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| anyhow!("a host stage does not emit SPIR-V: {error}"))
}

/// The stand-in program, assembled here rather than in the app: this host has a WGSL front end
/// for the stand-ins a state is drawn with, and a compute stand-in is one more of those.
///
/// A workgroup of 64 and a value written per invocation below `WORDS`, so the pattern is a
/// function of the invocation index -- a word that came back wrong is wrong in a way a reader
/// can name. The execution mode comes from the declaration, which is the one thing a compute
/// module cannot leave out.
pub fn stand_in() -> Result<(Vec<u32>, String)> {
    let source = format!(
        r#"
@group(0) @binding(0) var<storage, read_write> out_words: array<u32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {{
  let at = id.x;
  if (at < {WORDS}u) {{
    out_words[at] = at * 2654435761u + 1u;
  }}
}}
"#
    );
    let module = naga::front::wgsl::parse_str(&source)
        .map_err(|error| anyhow!("the compute stand-in does not parse: {error}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|error| anyhow!("the compute stand-in does not validate: {error}"))?;
    let options = naga::back::spv::Options::default();
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "cs_main".to_owned(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| anyhow!("the compute stand-in does not emit SPIR-V: {error}"))?;
    if words.len() < 5 {
        return Err(anyhow!("the compute stand-in assembled into {} words", words.len()));
    }
    Ok((words, "cs_main".to_owned()))
}

/// Creates the pipeline, its layout, its set and its buffer.
///
/// # Safety
///
/// `device` must be live, and `words` a complete SPIR-V module whose entry point is `entry`
/// and whose single storage binding is set 0, binding 0.
pub unsafe fn probe(
    device: &ash::Device,
    properties: &vk::PhysicalDeviceMemoryProperties,
    words: &[u32],
    entry: &str,
    local: u32,
) -> Result<Probe> {
    let stage = unsafe {
        crate::vulkan::pipeline::Stage::new(
            device,
            words,
            std::ffi::CString::new(entry).context("the stand-in's entry point name")?,
        )
    }
    .context("the compute stand-in's module")?;

    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding)),
            None,
        )
    }
    .context("the compute probe's set layout")?;
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&set_layout)),
            None,
        )
    }
    .context("the compute probe's pipeline layout")?;

    let bytes = WORDS * 4;
    let create = vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&create, None) }
        .context("the compute probe's buffer")?;
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let index = properties
        .memory_types
        .iter()
        .enumerate()
        .find(|(index, kind)| {
            needs.memory_type_bits & (1 << index) != 0
                && kind.property_flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
        })
        .map(|(index, _)| index as u32)
        .ok_or_else(|| anyhow!("no host-visible memory for the compute probe's buffer"))?;
    let memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index),
            None,
        )
    }
    .context("the compute probe's memory")?;
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }
        .context("binding the compute probe's memory")?;

    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        )
    }
    .context("the compute probe's descriptor pool")?;
    let sets = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&set_layout)),
        )
    }
    .context("the compute probe's descriptor set")?;
    let set = sets[0];
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    let pipeline = unsafe {
        crate::vulkan::pipeline::create_compute(
            device,
            &crate::vulkan::pipeline::Compute {
                layout,
                stage: &stage,
            },
        )
    }
    .context("the compute probe's pipeline")?;
    unsafe { stage.destroy(device) };

    Ok(Probe {
        pipeline,
        layout,
        set_layout,
        pool,
        set,
        buffer,
        memory,
        bytes,
        local: local.max(1),
        entry: entry.to_owned(),
    })
}

impl Probe {
    /// The groups a dispatch needs to cover `words` words at this workgroup size.
    pub fn groups(&self) -> u32 {
        u32::try_from(WORDS.div_ceil(self.local as u64)).unwrap_or(1).max(1)
    }

    /// Records the dispatch, with the barriers a host read needs on either side.
    ///
    /// # Safety
    ///
    /// `command` must be recording, and the pipeline and buffer must not be in use by a
    /// submission that has not completed.
    pub unsafe fn dispatch(&self, device: &ash::Device, command: vk::CommandBuffer) {
        let to_write = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &to_write,
                &[],
                &[],
            );
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            device.cmd_dispatch(command, self.groups(), 1, 1);
        }
        let to_host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        unsafe {
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &to_host,
                &[],
                &[],
            );
        }
    }

    /// Copies the buffer into `out`, once the submission that wrote it has completed.
    ///
    /// # Safety
    ///
    /// The command buffer that recorded the dispatch must have completed.
    pub unsafe fn read(&self, device: &ash::Device, out: &mut [u8]) -> Result<()> {
        let want = out.len().min(self.bytes as usize);
        let mapped = unsafe {
            device.map_memory(self.memory, 0, want as u64, vk::MemoryMapFlags::empty())
        }
        .context("mapping the compute probe's memory")?;
        unsafe {
            std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), want);
            device.unmap_memory(self.memory);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The workgroup size the stand-in declares has to be readable from the module alone: a
    /// dispatch's coverage is arithmetic on it, and the fallback of one catches nothing.
    #[test]
    fn the_stand_ins_local_size_is_its_own_declaration() {
        let (words, entry) = stand_in().expect("the stand-in assembles");
        assert_eq!(entry, "cs_main");
        assert_eq!(
            crate::vulkan::reflect::local_size(&words),
            Some(64),
            "the module's OpExecutionMode LocalSize is not being read"
        );
    }
}
