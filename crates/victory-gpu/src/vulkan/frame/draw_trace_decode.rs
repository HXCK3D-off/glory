use super::trace_position;
use ash::vk;

/// A position in the console's own vertex format, decoded from the bytes the GPU
/// would read: `R32G32B32_SFLOAT` at offset 0 of a 24-byte vertex. The trace prints
/// this beside the raw bytes, so the two must be the same three numbers.
#[test]
fn a_float3_position_decodes_to_its_three_numbers() {
    let mut vertex = [0u8; 16];
    for (at, value) in [1.5f32, -2.0, 0.25].iter().enumerate() {
        vertex[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(
        trace_position(vk::Format::R32G32B32_SFLOAT, &vertex).as_deref(),
        Some("(1.500,-2.000,0.250)")
    );
    assert_eq!(
        trace_position(vk::Format::R32G32B32A32_SFLOAT, &vertex).as_deref(),
        Some("(1.500,-2.000,0.250,0.000)")
    );
}

/// A format this decoder does not read decodes to nothing rather than to a wrong
/// number: the bytes stay on the line either way, so a partial decode costs the
/// reading and not the evidence.
#[test]
fn a_format_it_does_not_read_decodes_to_nothing() {
    let vertex = [0u8; 16];
    assert!(trace_position(vk::Format::R16G16B16A16_SFLOAT, &vertex).is_none());
    assert!(trace_position(vk::Format::R8G8B8A8_UNORM, &vertex).is_none());
    // Eight bytes are all a two-component float needs: the cap is per vertex, not per format.
    let short = [0u8; 8];
    assert_eq!(
        trace_position(vk::Format::R32G32_SFLOAT, &short).as_deref(),
        Some("(0.000,0.000)")
    );
}
