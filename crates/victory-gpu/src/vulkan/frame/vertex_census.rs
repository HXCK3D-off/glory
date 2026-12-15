use super::*;

#[test]
fn a_stream_of_zeroes_is_not_a_stream_of_one_point() {
    assert_eq!(vertex_census(&[0u8; 32], true), "zero[00000000,00000000,00000000,00000000,00000000,00000000,00000000,00000000]");
    let mut one = Vec::new();
    for _ in 0..8 {
        one.extend_from_slice(&1u32.to_le_bytes());
    }
    assert!(vertex_census(&one, true).starts_with("identical[00000001"));
    let mut varied = Vec::new();
    for value in 0..8u32 {
        varied.extend_from_slice(&value.to_le_bytes());
    }
    assert!(vertex_census(&varied, true).starts_with("varies[00000000,00000001"));
    assert_eq!(vertex_census(&[0u8; 4], false), "unreadable");
    assert_eq!(vertex_census(&[], true), "empty");
}
