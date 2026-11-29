//! Normalize unordered half-open ranges while preserving the public entry point.
mod merge;

pub fn merge_ranges(ranges: Vec<(i32, i32)>) -> Vec<(i32, i32)> {
    merge::merge_ranges(ranges)
}
