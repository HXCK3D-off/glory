use super::*;

/// A reader over the dumped programs, keyed by the addresses the description holds.
fn memory<'a>(files: &'a [(u64, &'a [u8])]) -> impl Fn(u64, &mut [u8]) -> bool + 'a {
    move |at: u64, out: &mut [u8]| {
        let Some((base, bytes)) = files
            .iter()
            .find(|(base, bytes)| at >= *base && at < *base + bytes.len() as u64)
        else {
            return false;
        };
        let offset = (at - base) as usize;
        let take = out.len().min(bytes.len() - offset);
        out[..take].copy_from_slice(&bytes[offset..offset + take]);
        true
    }
}

/// The fixtures are built here rather than checked in. A public tree ships no
/// binary, so the asset policy needs no exception for one, and a reader can see
/// exactly what each blob is meant to be: a 0x248-byte graphics description,
/// two `DXBC` envelopes behind it, a blob that names none, and a 688-byte
/// subobject stream that walks to a description.
///
/// The addresses are ours, not a run's. An address captured from one dump tests
/// that dump, not the parser, and it rots the moment the title moves.
const VERTEX_AT: u64 = 0x1_0000_0000;
const PIXEL_AT: u64 = 0x1_0000_4000;
const UNNAMED_VERTEX_AT: u64 = 0x1_0000_8000;
const UNNAMED_PIXEL_AT: u64 = 0x1_0000_C000;

/// `DXBC` and a header of our own. `sniff` reads the envelope's first four
/// bytes; the rest only has to be long enough to be read as a program.
fn container(stage: u8) -> Vec<u8> {
    let mut bytes = b"DXBC".to_vec();
    bytes.extend_from_slice(&[stage, 0, 0, 0]);
    bytes.resize(64, 0);
    bytes
}

/// A blob that is not a container: the four bytes `sniff` rejects.
fn unnamed(stage: u8) -> Vec<u8> {
    let mut bytes = vec![stage, 0, 0, 0];
    bytes.resize(64, 0);
    bytes
}

/// The canonical 0x248-byte graphics description: the vertex program pair at
/// 0x08 and the pixel pair at 0x18, each `{address, bytes}`.
fn description(vertex_at: u64, vertex_len: u64, pixel_at: u64, pixel_len: u64) -> Vec<u8> {
    let mut out = vec![0u8; 0x248];
    out[0x08..0x10].copy_from_slice(&vertex_at.to_le_bytes());
    out[0x10..0x18].copy_from_slice(&vertex_len.to_le_bytes());
    out[0x18..0x20].copy_from_slice(&pixel_at.to_le_bytes());
    out[0x20..0x28].copy_from_slice(&pixel_len.to_le_bytes());
    out
}

/// A blob of the canonical size that is not a description: its first word is
/// not a subobject tag, which is what the run's own unnamed blob carried.
fn not_a_description(vertex_at: u64, pixel_at: u64) -> Vec<u8> {
    let mut out = description(vertex_at, 64, pixel_at, 64);
    out[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
    out
}

/// A `{address, bytes}` program pair, the sixteen bytes a shader subobject
/// carries.
fn program(at: u64, bytes: u64) -> [u8; 16] {
    let mut pair = [0u8; 16];
    pair[0..8].copy_from_slice(&at.to_le_bytes());
    pair[8..16].copy_from_slice(&bytes.to_le_bytes());
    pair
}

/// One subobject of a `D3D12_PIPELINE_STATE_STREAM_DESC`: the tag, the padding
/// its payload's alignment asks for, the payload, then eight-byte alignment.
fn push(stream: &mut Vec<u8>, tag: u32, payload: &[u8]) {
    let (_, name, size, aligned8) = *subobject(tag).expect("a known tag");
    assert_eq!(payload.len(), size, "the {name} subobject's payload");
    stream.extend_from_slice(&tag.to_le_bytes());
    stream.resize(stream.len() + if aligned8 { 4 } else { 0 }, 0);
    stream.extend_from_slice(payload);
    while stream.len() % 8 != 0 {
        stream.push(0);
    }
}

/// A 688-byte stream carrying both program pairs and enough state that the walk
/// has to follow the size table rather than one tag — the 688-byte shape the
/// loader flagged as a stream. Its length lands on 688 exactly because the
/// table's sizes and the eight-byte alignment are the ones the walk uses.
fn stream() -> Vec<u8> {
    let mut stream = Vec::new();
    push(&mut stream, 1, &program(VERTEX_AT, 64));
    push(&mut stream, 2, &program(PIXEL_AT, 64));
    push(&mut stream, 8, &[0u8; 0x148]);
    push(&mut stream, 10, &[0u8; 0x2C]);
    push(&mut stream, 11, &[0u8; 0x34]);
    push(&mut stream, 21, &[0u8; 0x38]);
    push(&mut stream, 15, &[0u8; 36]);
    push(&mut stream, 17, &[0u8; 8]);
    push(&mut stream, 9, &[0u8; 4]);
    push(&mut stream, 20, &[0u8; 4]);
    push(&mut stream, 16, &[0u8; 4]);
    push(&mut stream, 18, &[0u8; 4]);
    push(&mut stream, 13, &[0u8; 4]);
    push(&mut stream, 14, &[0u8; 4]);
    push(&mut stream, 17, &[0u8; 8]);
    push(&mut stream, 0, &[0u8; 8]);
    stream
}

#[test]
fn a_description_whose_pairs_name_containers_is_taken_canonically() {
    let vertex = container(1);
    let pixel = container(2);
    let description = description(
        VERTEX_AT,
        vertex.len() as u64,
        PIXEL_AT,
        pixel.len() as u64,
    );
    let files = [(VERTEX_AT, vertex.as_slice()), (PIXEL_AT, pixel.as_slice())];
    let read = memory(&files);
    assert_eq!(description.len(), 0x248);
    assert_eq!(sniff(&description, &read), Sniff::Containers);
}

#[test]
fn exactly_one_container_is_half_and_is_neither_answer() {
    let vertex = container(1);
    let other = unnamed(1);
    let description = description(
        VERTEX_AT,
        vertex.len() as u64,
        UNNAMED_PIXEL_AT,
        other.len() as u64,
    );
    let files = [
        (VERTEX_AT, vertex.as_slice()),
        (UNNAMED_PIXEL_AT, other.as_slice()),
    ];
    let read = memory(&files);
    assert_eq!(sniff(&description, &read), Sniff::Half);
}

fn list_of(slots: Vec<u32>, args: Vec<[u64; 6]>) -> List {
    List {
        slots,
        args,
        from: Vec::new(),
        present: 0,
    }
}

#[test]
fn a_wrapper_list_is_a_state_a_target_and_a_triangle() {
    let list = list_of(
        vec![25, 12, 50],
        vec![[0x72d3_c130_0000, 0, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0], [0x72c1_e910_0000, 0, 0, 0, 0, 0]],
    );
    assert_eq!(wrapper_target(&list), Ok((0x72d3_c130_0000, 0x72c1_e910_0000)));
}

#[test]
fn a_list_with_fewer_arguments_than_slots_is_refused_not_read() {
    // The state slot has no argument beside it: reading `args[at]` without the
    // check would be the out-of-bounds read this test exists for.
    let list = list_of(vec![25], Vec::new());
    assert!(wrapper_target(&list).is_err());
    let list = list_of(vec![25, 12, 50], vec![[7, 0, 0, 0, 0, 0]]);
    assert!(wrapper_target(&list).is_err());
}

#[test]
fn any_other_shape_refuses_to_hold_the_list() {
    let target = [0x1000u64, 0, 0, 0, 0, 0];
    let state = [0x2000u64, 0, 0, 0, 0, 0];
    let draw = |vertices: u64| [vertices, 1, 0, 0, 0, 0];
    assert!(wrapper_target(&list_of(vec![25, 12, 50], vec![state, draw(300), target])).is_err());
    assert!(wrapper_target(&list_of(vec![25, 12, 50], vec![state, draw(3), target])).is_ok());
    assert!(wrapper_target(&list_of(vec![25, 13, 50], vec![state, draw(3), target])).is_err());
    assert!(wrapper_target(&list_of(vec![25, 50], vec![state, target])).is_err());
    assert!(wrapper_target(&list_of(vec![12, 50], vec![draw(3), target])).is_err());
    assert!(wrapper_target(&list_of(vec![25, 12], vec![state, draw(3)])).is_err());
    assert!(wrapper_target(&list_of(vec![25, 50, 12, 31], vec![state, target, draw(3), [0, 0, 0, 0, 0, 0]])).is_err());
    assert!(wrapper_target(&list_of(Vec::new(), Vec::new())).is_err());
}

/// Run with `XBOX_MODULE=<a dumped .spv>`: the walk against a real module, which
/// is the check that the colour it reports is the colour the module writes.
#[test]
#[ignore]
fn a_captured_module_says_its_fill() {
    let path = std::env::var("XBOX_MODULE").expect("XBOX_MODULE names a dumped module");
    let bytes = std::fs::read(&path).expect("the module");
    assert_eq!(bytes.len() % 4, 0, "a SPIR-V module is whole words");
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
        .collect();
    match fill_colour(&words) {
        Some(colour) => println!(
            "fill: {} words, colour {:.6} {:.6} {:.6} {:.6}",
            words.len(),
            colour[0],
            colour[1],
            colour[2],
            colour[3]
        ),
        None => println!("not a fill: {} words", words.len()),
    }
    assert_eq!(
        fill_colour(&words).is_some(),
        std::env::var("XBOX_FILL").is_ok_and(|seen| seen == "1")
    );
}

#[test]
fn a_description_that_names_no_container_is_said_so_rather_than_translated() {
    let vertex = unnamed(1);
    let pixel = unnamed(2);
    let description = description(
        UNNAMED_VERTEX_AT,
        vertex.len() as u64,
        UNNAMED_PIXEL_AT,
        pixel.len() as u64,
    );
    let files = [
        (UNNAMED_VERTEX_AT, vertex.as_slice()),
        (UNNAMED_PIXEL_AT, pixel.as_slice()),
    ];
    let read = memory(&files);
    assert_eq!(description.len(), 0x248);
    assert_eq!(sniff(&description, &read), Sniff::Unnamed);
    // And it is not the other shape either: a subobject stream starts with a tag,
    // and this blob's first word is not one, so no conversion rescues it.
    assert_eq!(greedy(&description), None);
}

#[test]
fn the_two_descriptions_take_opposite_branches() {
    let vertex = container(1);
    let pixel = container(2);
    let one = description(
        VERTEX_AT,
        vertex.len() as u64,
        PIXEL_AT,
        pixel.len() as u64,
    );
    let two = not_a_description(UNNAMED_VERTEX_AT, UNNAMED_PIXEL_AT);
    let unnamed_vertex = unnamed(1);
    let unnamed_pixel = unnamed(2);
    let files = [
        (VERTEX_AT, vertex.as_slice()),
        (PIXEL_AT, pixel.as_slice()),
        (UNNAMED_VERTEX_AT, unnamed_vertex.as_slice()),
        (UNNAMED_PIXEL_AT, unnamed_pixel.as_slice()),
    ];
    let read = memory(&files);
    assert_ne!(sniff(&one, &read), sniff(&two, &read));
}

#[test]
fn the_kind_decides_the_form_and_unknown_keeps_the_old_rule() {
    // A loader that says nothing behaves exactly as this host did before the
    // kind existed: the canonical size is read canonically, anything else is
    // walked as a stream.
    assert_eq!(shape(0x248, PipelineKind::Unknown), Shape::Description);
    assert_eq!(shape(688, PipelineKind::Unknown), Shape::Stream);
    // The loader's word beats the length in both directions: a stream can be
    // exactly the description's size, and a description can arrive truncated.
    assert_eq!(shape(0x248, PipelineKind::Stream), Shape::Stream);
    assert_eq!(shape(0x1F0, PipelineKind::Description), Shape::Description);
}

#[test]
fn a_flagged_stream_is_walked_to_the_programs_it_carries() {
    let vertex = container(1);
    let pixel = container(2);
    let stream = stream();
    assert_eq!(stream.len(), 688);
    let files = [(VERTEX_AT, vertex.as_slice()), (PIXEL_AT, pixel.as_slice())];
    let read = memory(&files);
    assert_eq!(shape(stream.len(), PipelineKind::Stream), Shape::Stream);
    let walked = unsafe { stream_description(&stream, &read) }
        .expect("the 688-byte stream is a legal subobject walk");
    assert_eq!(walked.len(), 0x248);
    // And the description it produces names the two containers: the stream
    // path is the one that works.
    assert_eq!(sniff(&walked, &read), Sniff::Containers);
}

#[test]
fn a_584_byte_blob_the_loader_calls_a_stream_has_no_walk() {
    let read = memory(&[]);
    // The blob the title also passes as a description: the loader's kind is the
    // only thing that distinguishes the two, and for this one the walk is not
    // the answer either. The test keeps both facts: the flag decides, and the
    // fixture really is not a subobject stream.
    let blob = not_a_description(UNNAMED_VERTEX_AT, UNNAMED_PIXEL_AT);
    assert_eq!(blob.len(), 0x248);
    assert_eq!(shape(blob.len(), PipelineKind::Stream), Shape::Stream);
    assert_eq!(sniff(&blob, &read), Sniff::Unnamed);
    assert!(unsafe { stream_description(&blob, &read) }.is_err());
}
