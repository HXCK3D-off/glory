use super::*;

#[test]
fn a_write_files_against_its_own_page_in_first_appearance_order() {
    let mut pages: Vec<ConsolePage> = Vec::new();
    file_console_write(&mut pages, 0x72b_dcc_0000, 0x72b_dcc_0008, 71, 0x1400_1234, 0x72a0_0000);
    file_console_write(&mut pages, 0x62f_486_0000, 0x62f_486_6218, 72, 0x1400_5678, 0x72a0_0000);
    file_console_write(&mut pages, 0x72b_dcc_0000, 0x72b_dcc_000c, 71, 0x1400_9abc, 0x72a0_0000);
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].page, 0x72b_dcc_0000);
    assert_eq!(pages[0].writes, 2);
    // The seeding write is the first one, and a later write does not replace it.
    assert_eq!(pages[0].first, 0x72b_dcc_0008);
    assert_eq!(pages[0].slot, 71);
    assert_eq!(pages[0].from, 0x1400_1234);
    assert_eq!(pages[1].page, 0x62f_486_0000);
    assert_eq!(pages[1].writes, 1);
    assert_eq!(pages[1].slot, 72);
    assert_eq!(pages[1].first, 0x62f_486_6218);
}

#[test]
fn a_dump_reads_its_words_as_the_numbers_they_are_in_memory() {
    // The word the console's own write put at 0x72b841000c in the 04:43 window, as memory holds it.
    assert_eq!(hex_dwords(&[0x15, 0xee, 0xa5, 0x29]), "29a5ee15");
    assert_eq!(
        hex_dwords(&[0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
        "0000000800000000"
    );
    assert_eq!(hex_dwords(&[]), "");
}
