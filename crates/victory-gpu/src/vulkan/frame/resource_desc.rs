use super::*;

/// `D3D12_RESOURCE_DESC` as the title writes it: Dimension at 0, Alignment at 8,
/// Width at 0x10, Height at 0x18, DepthOrArraySize at 0x1C, MipLevels at 0x1E,
/// Format at 0x20. The line this checks once read a 3840x2160 RGBA8 texture as
/// `dim=16492674416640x0x2160 format=65537`, which is a width's low word shifted
/// up and the array and mip counts read as a format.
#[test]
fn the_resource_line_reads_the_description_at_the_offsets_it_lives_at() {
    let mut description = [0u8; 56];
    description[0..4].copy_from_slice(&3u32.to_le_bytes());
    description[0x10..0x18].copy_from_slice(&3840u64.to_le_bytes());
    description[0x18..0x1C].copy_from_slice(&2160u32.to_le_bytes());
    description[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    description[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    description[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
    let resource = Resource {
        description,
        address: 0x6e9cca1000,
        bytes: 33_177_600,
    };
    let line = describe_resource(&resource);
    assert!(
        line.contains("kind=3 dim=3840x2160 array=1 mips=1 format=28"),
        "{line}"
    );
    assert!(line.contains("address=0x6e9cca1000 bytes=33177600"), "{line}");
}
