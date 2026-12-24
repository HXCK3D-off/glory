//! Where the D3D bindings live in Vulkan, and the bindless heap.
//!
//! dxil-spirv asks a remapper for every binding it emits. With none installed
//! it maps each binding to its own register (`set = register_space`,
//! `binding = register_index`) and refuses an SM 6.6 `createHandleFromHeap`
//! reference with "SM 6.6 bindless references must be bindless." That is the
//! refusal the lifted console modules hit: the lift emits
//! `dx.op.createHandleFromHeap` for a descriptor the console code reads out of
//! memory, and the default remapper answers `use_heap = false`.
//!
//! This is vkd3d-proton's remapper, `dxil_remap_inner` in
//! `libs/vkd3d-shader/dxil.c`, reduced to the branches this host can reach.
//! vkd3d-proton walks a *declared* binding table — the root signature's
//! `VkDescriptorSetLayoutBinding` list, with `VKD3D_SHADER_BINDING_FLAG_BINDLESS`
//! on the ranges the title marked bindless — and matches each `d3d_binding`
//! against it. This host has no root signature to walk: the console's shaders
//! carry their bindings in their own metadata, and the lift names them there.
//! So the table is empty, every binding the converter asks about is either a
//! global-heap reference or a root register, and the two branches below are the
//! two vkd3d-proton takes for those:
//!
//! * a global-heap reference (`register_index`, `register_space` and
//!   `range_size` all `UINT32_MAX`) goes to the heap's runtime array with no
//!   constant offset and no push-constant index;
//! * anything else keeps its own register as its set and binding, which is what
//!   vkd3d-proton's non-bindless branch does (`set = binding->binding.set`,
//!   `binding = binding->binding.binding + d3d_binding->register_index -
//!   binding->register_index`, and with no declared table the two register
//!   numbers are the same one).
//!
//! The branch this port cannot reach is vkd3d-proton's third: a binding the
//! root signature declares bindless whose reference is *not* the global heap
//! (a descriptor-table range marked bindless). Its `heap_root_offset =
//! descriptor_offset + register_index - binding->register_index` and
//! `root_constant_index = descriptor_table + descriptor_table_offset_words`
//! are terms of a declared table, and there is none here to add up.

use dxil_spirv_sys as ffi;

/// The set the global heaps are bound in. The lifted modules put their root
/// CBV/SRV/UAV handles in set 1 (`ROOT_CBV_SPACE`) and immediate samplers in
/// set 0 (`SAMPLER_SPACE`), so set 2 is free for the heaps.
pub const HEAP_SET: u32 = 2;
/// The resource heap, **split by descriptor type**. A Vulkan descriptor array holds one type, and
/// a D3D12 heap holds whatever type each range declared, so one array cannot express it: every
/// global-heap reference used to map to one binding, and the layout could only give that slot the
/// first type it saw. The state that writes the frame declares its vertex fetch stream as a texel
/// buffer and its UI atlas as a sampled image, both through the heap, so the atlas was never bound
/// and the pixel stage sampled nothing.
///
/// The numbers are fixed and the host binds the same ones
/// (`victory_gpu::vulkan::reflect::HEAP_*`); the two crates do not depend on each other, so the
/// tests on both sides pin them.
pub const HEAP_CONSTANTS: u32 = 0; // kind 13
pub const HEAP_SAMPLERS: u32 = 1; // kind 14
pub const HEAP_IMAGES: u32 = 2; // kinds 1..=9
pub const HEAP_BUFFERS: u32 = 3; // kinds 11, 12
pub const HEAP_TEXELS: u32 = 4; // kinds 10, 15
/// The binding of the resource heap's constant buffers, which is the one every module that reads
/// the heap declares today.
pub const HEAP_BINDING: u32 = HEAP_CONSTANTS;
/// The binding of the sampler heap.
pub const SAMPLER_HEAP_BINDING: u32 = HEAP_SAMPLERS;

const TRUE: ffi::dxil_spv_bool = 1;

/// Whether a D3D binding is a reference into the global descriptor heap, the
/// way `dxil_resource_is_global_heap` in vkd3d-proton asks it: all three
/// register fields are `UINT32_MAX`.
fn is_global_heap(binding: &ffi::dxil_spv_d3d_binding) -> bool {
    binding.register_index == u32::MAX
        && binding.register_space == u32::MAX
        && binding.range_size == u32::MAX
}

/// A binding that keeps its own register: `set` is its space and `binding` its
/// index, which is the identity mapping the converter's default remapper makes.
fn identity(binding: &ffi::dxil_spv_d3d_binding, out: &mut ffi::dxil_spv_vulkan_binding) {
    out.set = binding.register_space;
    out.binding = binding.register_index;
    out.descriptor_type =
        ffi::dxil_spv_vulkan_descriptor_type_DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
}

/// A global-heap reference: the heap's runtime array, indexed by the heap index
/// the shader computes, with no constant offset and no push-constant index.
fn heap(sampler: bool, kind: u32, out: &mut ffi::dxil_spv_vulkan_binding) {
    out.bindless.use_heap = TRUE;
    out.set = HEAP_SET;
    out.binding = if sampler {
        SAMPLER_HEAP_BINDING
    } else {
        heap_binding(kind)
    };
    // No constant offset: the index the shader computes is the heap index.
    out.bindless.heap_root_offset = 0;
    // No push-constant offset: the heap is one descriptor array, not a table
    // whose base the title pushes.
    out.__bindgen_anon_1.root_constant_index = u32::MAX;
    out.descriptor_type =
        ffi::dxil_spv_vulkan_descriptor_type_DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
}

/// The heap array a resource kind belongs in: one array per Vulkan descriptor type, because a
/// descriptor array holds one type and the heap holds several. Kinds are
/// `dxil_spv_resource_kind`: 1..=9 textures, 10 typed buffer, 11 raw buffer, 12 structured buffer,
/// 13 constant buffer, 14 sampler, 15 tbuffer.
fn heap_binding(kind: u32) -> u32 {
    match kind {
        1..=9 => HEAP_IMAGES,
        10 | 15 => HEAP_TEXELS,
        11 | 12 => HEAP_BUFFERS,
        14 => SAMPLER_HEAP_BINDING,
        _ => HEAP_CONSTANTS,
    }
}

fn remap(
    binding: &ffi::dxil_spv_d3d_binding,
    sampler: bool,
    out: &mut ffi::dxil_spv_vulkan_binding,
) {
    *out = ffi::dxil_spv_vulkan_binding::default();
    if is_global_heap(binding) {
        heap(sampler, binding.kind as u32, out);
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = binding.kind,
                sampler,
                set = out.set,
                binding = out.binding,
                heap_root_offset = out.bindless.heap_root_offset,
                root_constant_index = unsafe { out.__bindgen_anon_1.root_constant_index },
                "bindless: a global-heap reference is mapped to the heap runtime array"
            );
        }
    } else {
        identity(binding, out);
    }
}

unsafe extern "C" fn remap_srv(
    _userdata: *mut std::ffi::c_void,
    binding: *const ffi::dxil_spv_d3d_binding,
    out: *mut ffi::dxil_spv_srv_vulkan_binding,
) -> ffi::dxil_spv_bool {
    let binding = unsafe { &*binding };
    let out = unsafe { &mut *out };
    *out = ffi::dxil_spv_srv_vulkan_binding::default();
    remap(binding, false, &mut out.buffer_binding);
    TRUE
}

unsafe extern "C" fn remap_sampler(
    _userdata: *mut std::ffi::c_void,
    binding: *const ffi::dxil_spv_d3d_binding,
    out: *mut ffi::dxil_spv_vulkan_binding,
) -> ffi::dxil_spv_bool {
    let binding = unsafe { &*binding };
    let out = unsafe { &mut *out };
    remap(binding, true, out);
    TRUE
}

unsafe extern "C" fn remap_uav(
    _userdata: *mut std::ffi::c_void,
    binding: *const ffi::dxil_spv_uav_d3d_binding,
    out: *mut ffi::dxil_spv_uav_vulkan_binding,
) -> ffi::dxil_spv_bool {
    let binding = unsafe { &*binding };
    let out = unsafe { &mut *out };
    *out = ffi::dxil_spv_uav_vulkan_binding::default();
    remap(&binding.d3d_binding, false, &mut out.buffer_binding);
    // A counter is a second descriptor beside the buffer's, in the same heap
    // when the buffer is in the heap and in the next space when it is not.
    if binding.has_counter != 0 {
        if is_global_heap(&binding.d3d_binding) {
            heap(false, binding.d3d_binding.kind as u32, &mut out.counter_binding);
        } else {
            out.counter_binding.set = binding.d3d_binding.register_space + 1;
            out.counter_binding.binding = binding.d3d_binding.register_index;
            out.counter_binding.descriptor_type =
                ffi::dxil_spv_vulkan_descriptor_type_DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
        }
    }
    TRUE
}

unsafe extern "C" fn remap_cbv(
    _userdata: *mut std::ffi::c_void,
    binding: *const ffi::dxil_spv_d3d_binding,
    out: *mut ffi::dxil_spv_cbv_vulkan_binding,
) -> ffi::dxil_spv_bool {
    let binding = unsafe { &*binding };
    let out = unsafe { &mut *out };
    *out = ffi::dxil_spv_cbv_vulkan_binding::default();
    // `push_constant` stays false: dxil-spirv refuses push constants for an
    // SM 6.6 bindless reference, and a heap entry is a descriptor, not a range
    // of the title's push constants.
    remap(binding, false, unsafe { &mut out.vulkan.uniform_binding });
    TRUE
}

/// Installs the remapper on `converter`.
///
/// # Safety
///
/// `converter` must be a live converter from `dxil_spv_create_converter`.
pub unsafe fn install(converter: ffi::dxil_spv_converter) {
    unsafe {
        ffi::dxil_spv_converter_set_srv_remapper(converter, Some(remap_srv), std::ptr::null_mut());
        ffi::dxil_spv_converter_set_sampler_remapper(
            converter,
            Some(remap_sampler),
            std::ptr::null_mut(),
        );
        ffi::dxil_spv_converter_set_uav_remapper(converter, Some(remap_uav), std::ptr::null_mut());
        ffi::dxil_spv_converter_set_cbv_remapper(converter, Some(remap_cbv), std::ptr::null_mut());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d3d(space: u32, index: u32, range: u32) -> ffi::dxil_spv_d3d_binding {
        ffi::dxil_spv_d3d_binding {
            stage: 0,
            kind: 0,
            resource_index: 0,
            register_space: space,
            register_index: index,
            range_size: range,
            alignment: 0,
        }
    }

    #[test]
    fn a_global_heap_reference_goes_to_the_heap_array() {
        let mut out = ffi::dxil_spv_vulkan_binding::default();
        remap(&d3d(u32::MAX, u32::MAX, u32::MAX), false, &mut out);
        assert_eq!(out.bindless.use_heap, TRUE);
        assert_eq!(out.set, HEAP_SET);
        assert_eq!(out.binding, HEAP_BINDING);
        assert_eq!(out.bindless.heap_root_offset, 0);
        assert_eq!(unsafe { out.__bindgen_anon_1.root_constant_index }, u32::MAX);
    }

    #[test]
    fn a_sampler_global_heap_reference_goes_to_the_sampler_array() {
        let mut out = ffi::dxil_spv_vulkan_binding::default();
        remap(&d3d(u32::MAX, u32::MAX, u32::MAX), true, &mut out);
        assert_eq!(out.bindless.use_heap, TRUE);
        assert_eq!(out.set, HEAP_SET);
        assert_eq!(out.binding, SAMPLER_HEAP_BINDING);
    }

    #[test]
    fn a_root_register_keeps_its_own_set_and_binding() {
        let mut out = ffi::dxil_spv_vulkan_binding::default();
        remap(&d3d(1, 0, 1), false, &mut out);
        assert_eq!(out.bindless.use_heap, 0);
        assert_eq!(out.set, 1);
        assert_eq!(out.binding, 0);
    }

    #[test]
    fn a_binding_is_a_heap_reference_only_when_all_three_registers_are_unbounded() {
        assert!(is_global_heap(&d3d(u32::MAX, u32::MAX, u32::MAX)));
        assert!(!is_global_heap(&d3d(u32::MAX, u32::MAX, 1)));
        assert!(!is_global_heap(&d3d(0, u32::MAX, u32::MAX)));
        assert!(!is_global_heap(&d3d(u32::MAX, 0, u32::MAX)));
    }
}
