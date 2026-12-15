use super::*;

#[test]
fn a_page_at_the_base_takes_the_whole_window_from_offset_zero() {
    assert_eq!(storage_range(0x608e_d50000, 0x608e_d50000, 0x1000_0000, 0x10000), Some((0, 0x10000)));
}

#[test]
fn a_page_further_in_keeps_its_offset_and_its_size() {
    // The table's page inside the 182 MiB placement: same window, same base for the shader, different storage.
    assert_eq!(storage_range(0x608e_da0000, 0x608e_d50000, 0x1000_0000, 0x10000), Some((0x50000, 0x10000)));
}

#[test]
fn the_tail_of_a_resource_takes_only_what_is_left() {
    assert_eq!(storage_range(0x608e_d50000 + 0xff000, 0x608e_d50000, 0x100000, 0x10000), Some((0xff000, 0x1000)));
}

#[test]
fn a_page_outside_the_resource_is_not_its_business() {
    assert_eq!(storage_range(0x6000_0000_0000, 0x608e_d50000, 0x1000_0000, 0x10000), None);
    assert_eq!(storage_range(0x608e_d50000 + 0x1000_0000, 0x608e_d50000, 0x1000_0000, 0x10000), None);
    assert_eq!(storage_range(0x608e_d50000, 0x608e_d50000, 0, 0x10000), None);
}
