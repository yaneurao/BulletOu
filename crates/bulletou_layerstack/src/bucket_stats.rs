//! Descriptive statistics for LayerStack bucket counts.

pub fn bucket_stats_percentile(values: &[usize], pct: f64) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn bucket_stats_mean(values: &[usize]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().map(|&value| value as f64).sum::<f64>() / values.len() as f64
    }
}

pub fn bucket_stats_stddev(values: &[usize], mean: f64) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }
    let variance = values
        .iter()
        .map(|&value| {
            let diff = value as f64 - mean;
            diff * diff
        })
        .sum::<f64>()
        / values.len() as f64;
    variance.sqrt()
}

pub fn bucket_count_percentile(counts: &[u32], pct: f64) -> u32 {
    if counts.is_empty() {
        return 0;
    }
    let mut sorted = counts.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn bucket_count_mean(counts: &[u32]) -> f64 {
    if counts.is_empty() {
        0.0
    } else {
        counts.iter().map(|&count| count as f64).sum::<f64>() / counts.len() as f64
    }
}

pub fn bucket_count_stddev(counts: &[u32], mean: f64) -> f64 {
    if counts.len() <= 1 {
        return 0.0;
    }
    let variance = counts
        .iter()
        .map(|&count| {
            let diff = count as f64 - mean;
            diff * diff
        })
        .sum::<f64>()
        / counts.len() as f64;
    variance.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_statistics_handle_empty_and_unsorted_counts() {
        assert_eq!(bucket_stats_percentile(&[], 0.5), 0);
        assert_eq!(bucket_count_percentile(&[], 0.5), 0);
        assert_eq!(bucket_stats_mean(&[]), 0.0);
        assert_eq!(bucket_count_mean(&[]), 0.0);
        let sizes = [10usize, 1, 7, 4];
        let counts = [10u32, 1, 7, 4];
        assert_eq!(bucket_stats_percentile(&sizes, 0.5), 7);
        assert_eq!(bucket_count_percentile(&counts, 0.5), 7);
        assert_eq!(bucket_stats_mean(&sizes), 5.5);
        assert_eq!(bucket_count_mean(&counts), 5.5);
        assert!((bucket_stats_stddev(&sizes, 5.5) - 11.25f64.sqrt()).abs() < 1e-12);
        assert!((bucket_count_stddev(&counts, 5.5) - 11.25f64.sqrt()).abs() < 1e-12);
    }
}
