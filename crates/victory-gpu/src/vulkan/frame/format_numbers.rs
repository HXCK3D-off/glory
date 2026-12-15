
/// A stream built by hand, where every field is known: the walk must land on the `INPUT_LAYOUT` subobject and
/// return exactly the pair its body carries.
#[test]
fn a_stream_names_its_input_layout_pair() {
    let mut stream = Vec::new();
    let mut record = |tag: u32, size: usize, aligned: bool, body: &[u8]| {
        stream.extend_from_slice(&tag.to_le_bytes());
        if aligned {
            stream.extend_from_slice(&0u32.to_le_bytes());
        }
        stream.extend_from_slice(body);
        let used = if aligned { size } else { size };
        let _ = used;
    };
    record(0, 8, true, &0x608ed50000u64.to_le_bytes());
    let mut layout = Vec::new();
    layout.extend_from_slice(&0x7f00100040u64.to_le_bytes());
    layout.extend_from_slice(&3u32.to_le_bytes());
    layout.extend_from_slice(&0u32.to_le_bytes());
    record(12, 16, true, &layout);
    assert_eq!(stream.len(), 40);
    assert_eq!(
        layout_pair(&stream, PipelineKind::Stream),
        Some((0x7f00100040, 3))
    );
}

/// A stream of the length the `--io` window captured, built here instead of copied: the
/// walk has to consume all 688 bytes and name a layout that could be read, which is the
/// property the snapshot depends on. The title's own bytes are not in this tree -- the
/// repository's asset policy says nothing from the game is committed, and a captured
/// stream is the game's bytes; the window that read them is in the report, and what is
/// asserted here is the walk.
#[test]
fn a_stream_of_the_captured_length_walks_end_to_end() {
    let mut stream = Vec::new();
    let mut record = |tag: u32, aligned: bool, body: &[u8]| {
        stream.extend_from_slice(&tag.to_le_bytes());
        if aligned {
            stream.extend_from_slice(&0u32.to_le_bytes());
        }
        stream.extend_from_slice(body);
    };
    let mut layout = Vec::new();
    layout.extend_from_slice(&0x7f00100040u64.to_le_bytes());
    layout.extend_from_slice(&3u32.to_le_bytes());
    layout.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..40 {
        record(0, true, &0x608ed50000u64.to_le_bytes());
    }
    for _ in 0..2 {
        record(12, true, &layout);
    }
    assert_eq!(stream.len(), 688);
    let walked = greedy(&stream).expect("a stream of this length walks");
    assert_eq!(walked.iter().map(|entry| entry.2).sum::<usize>(), 688);
    // The stream is built here, so the pair is known: an exact assertion, because a read at
    // the wrong offset answers inside any bounds a test could state.
    assert_eq!(
        layout_pair(&stream, PipelineKind::Stream),
        Some((0x7f00100040, 3))
    );
}

use super::*;

/// Every number this host names, against the Windows `dxgiformat.h` name it means.
/// The failure this test exists for is silent: a wrong row does not fail a build, it
/// feeds a vertex element the wrong format and draws a wrong picture.
#[test]
fn the_microsoft_numbers_name_the_formats_they_mean() {
    let expected = [
        (2u32, vk::Format::R32G32B32A32_SFLOAT),  // R32G32B32A32_FLOAT
        (6, vk::Format::R32G32B32_SFLOAT),        // R32G32B32_FLOAT
        (10, vk::Format::R16G16B16A16_SFLOAT),    // R16G16B16A16_FLOAT
        (11, vk::Format::R16G16B16A16_UNORM),     // R16G16B16A16_UNORM
        (16, vk::Format::R32G32_SFLOAT),          // R32G32_FLOAT
        (28, vk::Format::R8G8B8A8_UNORM),         // R8G8B8A8_UNORM
        (34, vk::Format::R16G16_SFLOAT),          // R16G16_FLOAT
        (37, vk::Format::R16G16_SNORM),           // R16G16_SNORM
        (41, vk::Format::R32_SFLOAT),             // R32_FLOAT
        (45, vk::Format::D24_UNORM_S8_UINT),      // D24_UNORM_S8_UINT
        (49, vk::Format::R8G8_UNORM),             // R8G8_UNORM
        (54, vk::Format::R16_SFLOAT),             // R16_FLOAT
        (87, vk::Format::B8G8R8A8_UNORM),         // B8G8R8A8_UNORM
        (88, vk::Format::from_raw(51)),           // B8G8R8X8_UNORM
        (91, vk::Format::B8G8R8A8_SRGB),          // B8G8R8A8_UNORM_SRGB
    ];
    for (number, format) in expected {
        assert_eq!(format_of(number), Some(format), "DXGI format {number}");
    }
}

/// The numbers that must stay unnamed, including the ones the wrong table was off by
/// one against (89/90/92 are the neighbours of the rows that moved) and 116, which is
/// Xbox's `R10G10B10_7E3_A2_FLOAT`: Vulkan has no 3/7 split, so naming any of its
/// packed formats here would be a wrong number, not a fallback.
#[test]
fn the_unnamed_numbers_stay_unnamed() {
    for number in [
        0u32, 1, 9, 27, 33, 35, 36, 48, 50, 53, 55, 56, 89, 90, 92, 116,
    ] {
        assert_eq!(
            format_of(number),
            None,
            "DXGI format {number} must not be given a Vulkan format here"
        );
    }
}
