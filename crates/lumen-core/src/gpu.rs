//! Shared GPU working-set policy for launch, planning and the MLX allocator.

pub const CAP_ENV: &str = "LUMEN_GPU_CAP_PERCENT";
pub const DEFAULT_PERCENT: u8 = 88;

#[must_use]
pub fn percent(value: i64) -> u8 {
    if (1..=100).contains(&value) {
        value as u8
    } else {
        DEFAULT_PERCENT
    }
}

#[must_use]
pub fn parse_percent(value: &str) -> u8 {
    value.trim().parse().map_or(DEFAULT_PERCENT, percent)
}

/// Retain byte precision even for non-integral GiB and large working sets.
#[must_use]
pub fn cap_bytes(working_set: u64, cap_percent: u8) -> u64 {
    (u128::from(working_set) * u128::from(percent(cap_percent.into())) / 100) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_percentages_keep_the_fractional_working_set() {
        let ws = 30_150_672_384;
        for n in [1, 88, 89, 100] {
            assert_eq!(cap_bytes(ws, n), ws * u64::from(n) / 100);
        }
        assert_eq!(cap_bytes(u64::MAX, 100), u64::MAX);
        for bad in ["", "0", "-1", "101", "1000", "99.9", "oops"] {
            assert_eq!(parse_percent(bad), DEFAULT_PERCENT);
        }
    }
}
