// The operator-selected API must preserve the existing one-argument call.
#[test]
fn operator_selected_api() {
    use range_repair::{merge_ranges, merge_ranges_with_adjacency};
    let input = vec![(7, 10), (1, 5), (3, 7)];
    assert_eq!(merge_ranges(input.clone()), [(1, 10)]);
    assert_eq!(merge_ranges_with_adjacency(input.clone(), true), [(1, 10)]);
    assert_eq!(merge_ranges_with_adjacency(input, false), [(1, 7), (7, 10)]);
}
