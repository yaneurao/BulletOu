//! Deterministic, independently prefetched PSV streams. Block size and tie
//! order define the checkpoint cursor format; version changes must preserve them.
use super::{DataLoader, DirectSequentialDataLoader as Direct, RawPrefetchDataLoader};
use crate::shogi::PackedSfenValue as Record;
use std::{mem::size_of, sync::{Arc, OnceLock, mpsc}, thread};

const BLOCK: usize = 524288; // 20 MiB, eight batches at 65536 records

#[derive(Clone)]
pub(crate) struct PsvStream {
    single: RawPrefetchDataLoader<Direct>,
    lanes: Vec<Direct>,
    layout: Vec<Lane>,
    // DataLoader::map_chunks has no error return. Publish the error before
    // the outer batcher can interpret a failed read as a short final batch.
    pub(crate) error: Arc<OnceLock<String>>,
    once: bool,
}

fn direct(files: &[String], once: bool) -> Direct {
    Direct::from_paths(files.to_vec()).with_single_epoch(once)
}

impl PsvStream {
    pub(crate) fn new(groups: Vec<Vec<String>>, once: bool, prefetch: bool) -> Result<Self, String> {
        let lanes = if groups.len() > 1 { groups.iter().map(|g| direct(g, once)).collect() } else { Vec::new() };
        let files = groups.into_iter().flatten().collect::<Vec<_>>();
        let single = RawPrefetchDataLoader::new(direct(&files, once), prefetch).with_slots(5);
        let layout = lanes.iter().map(Lane::new).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { single, lanes, layout, error: Arc::default(), once })
    }

    pub(crate) fn parallel_records(&self) -> Option<u64> {
        (!self.layout.is_empty()).then(|| self.layout.iter().map(|l| l.total as u64).sum())
    }

    fn parallel(&self, start: usize, block: usize, mut emit: impl FnMut(&[Record]) -> bool) -> Result<(), String> {
        let mut lanes = self.layout.clone();
        let total: usize = lanes.iter().map(|l| l.total).sum();
        let mut skip = start % total;
        // Replay only block lengths, never the preceding records. Re-read the
        // partial block so the next boundary stays identical after resume.
        while skip > 0 {
            let i = next(&lanes).unwrap();
            let lane = &mut lanes[i];
            let len = lane.len(block);
            if skip < len {
                break;
            }
            skip -= len;
            lane.used += len;
        }
        thread::scope(|scope| {
            let mut queues = Vec::new();
            let mut workers = Vec::new();
            for (source, lane) in self.lanes.iter().zip(&lanes) {
                let (tx, rx) = mpsc::sync_channel(4);
                let (recycle, empty) = mpsc::sync_channel(4);
                for _ in 0..4 {
                    recycle.send(Vec::<Record>::new()).unwrap();
                }
                queues.push((rx, recycle));
                if self.once && lane.used == lane.total {
                    continue;
                }
                let offset = lane.used;
                let ends = lane.ends.clone();
                workers.push(thread::Builder::new().spawn_scoped(scope, move || {
                    source.read_chunks(offset, block * size_of::<Record>(), Some(&ends), |buf, range| {
                        let Ok(mut spare) = empty.recv() else { return true };
                        std::mem::swap(buf, &mut spare);
                        tx.send((spare, range)).is_err()
                    })
                }).map_err(|e| format!("cannot start teacher reader: {e}"))?);
            }
            let mut result = Ok(());
            loop {
                let Some(i) = next(&lanes) else {
                    if self.once {
                        break;
                    }
                    for lane in &mut lanes {
                        lane.used = 0;
                    }
                    continue;
                };
                let (rx, recycle) = &queues[i];
                let Ok((buf, range)) = rx.recv() else {
                    result = Err(format!("parallel teacher reader {i} stopped early"));
                    break;
                };
                if range.len() != lanes[i].len(block) {
                    result = Err(format!("unexpected block length from teacher reader {i}"));
                    break;
                }
                lanes[i].used += range.len();
                if emit(&buf[range][skip..]) {
                    break;
                }
                skip = 0;
                let _ = recycle.send(buf);
            }
            // Unblock both senders and recyclers before joining. Prefer the
            // original I/O failure to a disconnected-channel diagnostic.
            drop(queues);
            for worker in workers {
                if let Err(e) = worker.join().unwrap_or_else(|_| Err("teacher reader panicked".into())) {
                    result = Err(e);
                }
            }
            result
        })
    }
}

#[derive(Clone)]
struct Lane {
    ends: Vec<usize>,
    total: usize,
    used: usize,
}

impl Lane {
    fn new(source: &Direct) -> Result<Self, String> {
        let mut ends = Vec::new();
        let mut total = 0;
        for path in DataLoader::<Record>::data_file_paths(source) {
            let bytes = std::fs::metadata(path).map_err(|e| format!("failed to stat {path}: {e}"))?.len();
            if bytes % size_of::<Record>() as u64 != 0 { return Err(format!("partial record in {path}")); }
            total += bytes as usize / size_of::<Record>();
            ends.push(total);
        }
        if total == 0 { return Err("empty parallel teacher stream".into()); }
        Ok(Self { ends, total, used: 0 })
    }

    fn len(&self, block: usize) -> usize {
        let end = self.ends[self.ends.partition_point(|&n| n <= self.used)];
        block.min(end - self.used)
    }
}

// Pick the least consumed fraction, breaking ties by input order.
fn next(lanes: &[Lane]) -> Option<usize> {
    lanes
        .iter()
        .enumerate()
        .filter(|(_, l)| l.used < l.total)
        .min_by(|(_, a), (_, b)| ((a.used as u128) * b.total as u128).cmp(&((b.used as u128) * a.total as u128)))
        .map(|(i, _)| i)
}

impl DataLoader<Record> for PsvStream {
    fn data_file_paths(&self) -> &[String] {
        DataLoader::<Record>::data_file_paths(&self.single)
    }
    fn count_positions(&self) -> Option<u64> {
        self.parallel_records().or_else(|| DataLoader::<Record>::count_positions(&self.single))
    }
    fn map_chunks<F: FnMut(&[Record]) -> bool>(&self, start: usize, emit: F) {
        if self.lanes.is_empty() {
            self.single.map_chunks(start, emit);
        } else if let Err(e) = self.parallel(start, BLOCK, emit) {
            let _ = self.error.set(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn missing_file_stops_parallel_readers_with_original_path() {
        let root = std::env::temp_dir().join(format!("parallel-lost-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let a = root.join("lost.bin");
        let b = root.join("active.bin");
        for path in [&a, &b] { fs::write(path, [0u8; 80]).unwrap(); }
        let groups = vec![vec![a.display().to_string()], vec![b.display().to_string()]];
        let loader = PsvStream::new(groups, false, true).unwrap();
        fs::remove_file(&a).unwrap();
        loader.map_chunks(0, |_| panic!("no data expected before first missing block"));
        let error = loader.error.get().unwrap();
        assert!(error.contains("lost.bin") && error.contains("failed to stat"), "{error}");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn changed_file_boundaries_fail_even_when_total_is_unchanged() {
        let root = std::env::temp_dir().join(format!("parallel-resize-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let a = root.join("a.bin");
        let b = root.join("b.bin");
        fs::write(&a, [0u8; 80]).unwrap();
        fs::write(&b, [0u8; 160]).unwrap();
        let source = direct(&[a.display().to_string(), b.display().to_string()], true);
        let result = source.read_chunks::<Record, _>(0, 80, Some(&[4, 6]), |_, _| false);
        fs::remove_dir_all(root).unwrap();
        assert!(result.unwrap_err().contains("a.bin"));
    }

    #[test]
    fn parallel_resume_across_blocks_files_and_wrap() {
        let root = std::env::temp_dir().join(format!("parallel-psv-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let file = |name: &str, ids: std::ops::Range<u8>| {
            let path = root.join(name);
            fs::write(&path, ids.flat_map(|id| [id; 40]).collect::<Vec<_>>()).unwrap();
            path.to_str().unwrap().to_owned()
        };
        let a = file("a.bin", 0..3);
        let b = file("b.bin", 3..6);
        let c = file("c.psv", 6..18);
        let groups = vec![vec![a.clone(), b], vec![c]];
        let mut loader = PsvStream::new(groups, true, true).unwrap();
        let mut expected = Vec::new();
        loader.parallel(0, 2, |s| {
            expected.extend(s.iter().map(|x| x.as_bytes()[0]));
            false
        }).unwrap();
        assert_eq!(expected, [0, 1, 6, 7, 8, 9, 2, 10, 11, 3, 4, 12, 13, 14, 15, 5, 16, 17]);
        for start in 0..18 {
            let mut got = Vec::new();
            loader.parallel(start, 2, |s| {
                got.extend(s.iter().map(|x| x.as_bytes()[0]));
                false
            }).unwrap();
            assert_eq!(got, expected[start..]);
        }
        loader.once = false;
        for l in &mut loader.lanes {
            *l = l.clone().with_single_epoch(false);
        }
        let mut got = Vec::new();
        loader.parallel(35, 2, |s| {
            got.extend(s.iter().map(|x| x.as_bytes()[0]));
            got.len() >= 37
        }).unwrap();
        assert_eq!(got, expected.iter().copied().cycle().skip(35).take(37).collect::<Vec<_>>());
        assert!(crate::teacher_path::teacher_groups(&serde_json::json!([a, a]).to_string()).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
