use super::*;

/// The block the loader writes for a snapshotted target array, read back
/// through this host's own readers: eight copied handles, then one
/// `{kind, resource}` per handle at `64 + 16 * index`. A change on either side
/// of that contract lands here rather than in a window.
#[test]
fn a_snapshotted_target_array_reads_back_at_the_loader_offsets() {
    let mut block = vec![0u8; 192];
    block[0..8].copy_from_slice(&0x765d4e0000u64.to_le_bytes());
    block[8..16].copy_from_slice(&0x765d4e0020u64.to_le_bytes());
    block[64..68].copy_from_slice(&4u32.to_le_bytes());
    block[72..80].copy_from_slice(&0x7925178000u64.to_le_bytes());
    block[80..84].copy_from_slice(&4u32.to_le_bytes());
    block[88..96].copy_from_slice(&0x6749cf1000u64.to_le_bytes());
    let at = block.as_ptr() as u64;
    let read: Reader<'_> = &|address: u64, out: &mut [u8]| {
        let offset = address.wrapping_sub(at) as usize;
        match block.get(offset..offset + out.len()) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                true
            }
            None => false,
        }
    };
    assert_eq!(read_u64(read, at), Some(0x765d4e0000));
    assert_eq!(read_u64(read, at + 8), Some(0x765d4e0020));
    assert_eq!(
        read_u32(read, at + 64).zip(read_u64(read, at + 72)),
        Some((4, 0x7925178000))
    );
    assert_eq!(
        read_u32(read, at + 80).zip(read_u64(read, at + 88)),
        Some((4, 0x6749cf1000))
    );
    // The block is fixed at eight entries: a ninth index misses rather than
    // reading a neighbour's pair.
    assert_eq!(read_u32(read, at + 192), None);
    // And a zero address is a miss, never a read at the start of the process.
    assert_eq!(read_u64(read, 0), None);
}

/// Every class the depth counter can land in, against synthetic descriptors:
/// the four answers a declined depth bind can have, decided offline so the
/// window only has to count them.
#[test]
fn a_declined_depth_bind_is_classified_by_what_its_handle_holds() {
    let mut depth_view = vec![0u8; 32];
    depth_view[0..4].copy_from_slice(&5u32.to_le_bytes());
    depth_view[8..16].copy_from_slice(&0x6749cf1000u64.to_le_bytes());
    let handle = depth_view.as_ptr() as u64;
    let read: Reader<'_> = &|address: u64, out: &mut [u8]| {
        let offset = address.wrapping_sub(handle) as usize;
        match depth_view.get(offset..offset + out.len()) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                true
            }
            None => false,
        }
    };

    // A depth view of a resource this host recorded: the policy refusal.
    let mut resources: HashMap<u64, Resource> = HashMap::new();
    resources.insert(0x6749cf1000, Resource::default());
    assert_eq!(depth_class(read, &resources, handle), ("bindable", 5, 0x6749cf1000));

    // The same bytes with no such resource: a view naming what this host never
    // saw, which is not the policy's fault.
    resources.clear();
    assert_eq!(depth_class(read, &resources, handle), ("unrecorded", 5, 0x6749cf1000));

    // A descriptor of another kind is not a depth view at all.
    let mut colour_view = depth_view.clone();
    colour_view[0..4].copy_from_slice(&4u32.to_le_bytes());
    let colour_handle = colour_view.as_ptr() as u64;
    let colour_read: Reader<'_> = &|address: u64, out: &mut [u8]| {
        let offset = address.wrapping_sub(colour_handle) as usize;
        match colour_view.get(offset..offset + out.len()) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                true
            }
            None => false,
        }
    };
    assert_eq!(
        depth_class(colour_read, &resources, colour_handle),
        ("wrong_kind", 4, 0x6749cf1000)
    );

    // And a handle that is not readable is its own class.
    assert_eq!(depth_class(read, &resources, 0xdead_beef_0000), ("unreadable", 0, 0));
}
