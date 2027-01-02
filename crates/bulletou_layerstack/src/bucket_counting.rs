//! Count positions by LayerStack bucket.
use rayon::prelude::*;
use crate::LayerStackMode;

pub fn add_sfnn_bucket_counts_from_positions(
    counts: &mut [u32],
    positions: &[bulletou_lib::shogi::PackedSfenValue],
    layerstack: LayerStackMode,
    stack_count: usize,
    threads: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(), String> {
    if positions.is_empty() {
        return Ok(());
    }
    let bucket_kind = layerstack.bucket_kind();
    if threads <= 1 || positions.len() < 4096 {
        for pos in positions {
            let bucket = bucket_kind.bucket_fast(pos);
            if bucket >= stack_count {
                return Err(format!("teacher position bucket {bucket} is out of range 0..{stack_count}"));
            }
            counts[bucket] = counts[bucket]
                .checked_add(1)
                .ok_or_else(|| format!("bucket {bucket} count overflowed u32; reduce --positions"))?;
        }
        return Ok(());
    }

    let worker_count = threads.min(positions.len()).max(1);
    let chunk_size = positions.len().div_ceil(worker_count).max(1);
    let compute_local_counts = || {
        positions
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut local = vec![0u32; stack_count];
                for pos in chunk {
                    let bucket = bucket_kind.bucket_fast(pos);
                    if bucket >= stack_count {
                        return Err(format!("teacher position bucket {bucket} is out of range 0..{stack_count}"));
                    }
                    local[bucket] += 1;
                }
                Ok(local)
            })
            .collect::<Vec<Result<Vec<u32>, String>>>()
    };
    let locals = match pool {
        Some(pool) => pool.install(compute_local_counts),
        None => compute_local_counts(),
    };
    for local in locals {
        let local = local?;
        for (bucket, add) in local.into_iter().enumerate().filter(|&(_, add)| add != 0) {
            counts[bucket] = counts[bucket]
                .checked_add(add)
                .ok_or_else(|| format!("bucket {bucket} count overflowed u32; reduce --positions"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bulletou_lib::shogi::PackedSfenValue;

    #[test]
    fn serial_and_parallel_bucket_counts_match_and_detect_overflow() {
        let mut position = PackedSfenValue::default();
        position.as_bytes_mut()[0] = 8;
        position.as_bytes_mut()[1] = 76;
        for i in 0..54 { let bit = 94 + i * 3 + 1; position.as_bytes_mut()[bit / 8] |= 1 << (bit % 8); }
        position.as_bytes_mut()[38] = 1;
        let positions = (0..8192).map(|i| {
            let mut p = position;
            let black_king = ((i % 3) * 3) as u8;
            let white_king = (((i / 3) % 3) * 3 + 1) as u8;
            p.as_bytes_mut()[0] = (black_king << 1) | ((i / 9) % 2) as u8;
            p.as_bytes_mut()[1] = white_king;
            p
        }).collect::<Vec<_>>();
        let layerstack = LayerStackMode::Kingrank3by3;
        let bucket = layerstack.bucket_kind().bucket_fast(&positions[0]);
        assert!(bucket < 9);
        let mut serial = vec![0; 9];
        let mut parallel = vec![0; 9];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        add_sfnn_bucket_counts_from_positions(&mut serial, &positions, layerstack, 9, 1, None).unwrap();
        add_sfnn_bucket_counts_from_positions(&mut parallel, &positions, layerstack, 9, 4, Some(&pool)).unwrap();
        assert_eq!(serial, parallel);
        assert!(serial[bucket] > 0);
        assert!(serial.iter().filter(|&&count| count > 0).count() > 1);
        assert_eq!(serial.iter().sum::<u32>(), positions.len() as u32);
        for threads in [1, 4] {
            let mut overflow = vec![0; 9];
            overflow[bucket] = u32::MAX;
            assert!(add_sfnn_bucket_counts_from_positions(&mut overflow, &positions, layerstack, 9, threads, Some(&pool)).is_err());
            assert!(add_sfnn_bucket_counts_from_positions(&mut [], &positions, layerstack, 0, threads, Some(&pool)).is_err());
        }
    }
}
