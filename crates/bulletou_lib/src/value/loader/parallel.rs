//! Deterministic, independently prefetched PSV streams. Block size and tie
//! order define the checkpoint cursor format; version changes must preserve them.
use super::{DataLoader, DirectSequentialDataLoader as Direct, RawPrefetchDataLoader};
use crate::shogi::PackedSfenValue as Record;
use std::{mem::size_of, sync::mpsc, thread};

const BLOCK: usize = 524288; // 20 MiB, eight batches at 65536 records

#[derive(Clone)]
pub(crate) struct PsvStream {
    single: RawPrefetchDataLoader<Direct>,
    lanes: Vec<Direct>,
    once: bool,
}

fn direct(files: &[String], once: bool) -> Direct {
    Direct::new(&files.iter().map(String::as_str).collect::<Vec<_>>()).with_single_epoch(once)
}

impl PsvStream {
    pub(crate) fn new(groups: Vec<Vec<String>>, once: bool, prefetch: bool) -> Self {
        let lanes = if groups.len() > 1 { groups.iter().map(|g| direct(g, once)).collect() } else { Vec::new() };
        let files = groups.into_iter().flatten().collect::<Vec<_>>();
        let single = RawPrefetchDataLoader::new(direct(&files, once), prefetch).with_slots(5);
        Self { single, lanes, once }
    }

    fn parallel(&self, start: usize, block: usize, mut emit: impl FnMut(&[Record]) -> bool) {
        let mut lanes: Vec<_> = self.lanes.iter().map(Lane::new).collect();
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
                scope.spawn(move || {
                    source.read_chunks(offset, block * size_of::<Record>(), Some(&ends), |buf, range| {
                        let Ok(mut spare) = empty.recv() else { return true };
                        std::mem::swap(buf, &mut spare);
                        tx.send((spare, range)).is_err()
                    });
                });
            }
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
                let (buf, range) = rx.recv().expect("parallel teacher reader stopped early");
                assert_eq!(range.len(), lanes[i].len(block), "teacher file size changed during training");
                lanes[i].used += range.len();
                if emit(&buf[range][skip..]) {
                    break;
                }
                skip = 0;
                let _ = recycle.send(buf);
            }
            // Drop both channel ends before joining, including on callback stop.
        });
    }
}

struct Lane {
    ends: Vec<usize>,
    total: usize,
    used: usize,
}

impl Lane {
    fn new(source: &Direct) -> Self {
        let mut ends = Vec::new();
        let mut total = 0;
        source.map_file_sizes(|_, bytes| {
            total += bytes as usize / size_of::<Record>();
            ends.push(total);
        });
        assert!(total > 0);
        Self { ends, total, used: 0 }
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
        DataLoader::<Record>::count_positions(&self.single)
    }
    fn map_chunks<F: FnMut(&[Record]) -> bool>(&self, start: usize, emit: F) {
        if self.lanes.is_empty() {
            self.single.map_chunks(start, emit);
        } else {
            self.parallel(start, BLOCK, emit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn changed_file_boundaries_fail_even_when_total_is_unchanged() {
        let root = std::env::temp_dir().join(format!("parallel-resize-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let a = root.join("a.bin");
        let b = root.join("b.bin");
        fs::write(&a, [0u8; 80]).unwrap();
        fs::write(&b, [0u8; 160]).unwrap();
        let source = direct(&[a.display().to_string(), b.display().to_string()], true);
        let result = std::panic::catch_unwind(|| {
            source.read_chunks::<Record, _>(0, 80, Some(&[4, 6]), |_, _| false);
        });
        fs::remove_dir_all(root).unwrap();
        assert!(result.is_err());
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
        let mut loader = PsvStream::new(groups, true, true);
        let mut expected = Vec::new();
        loader.parallel(0, 2, |s| {
            expected.extend(s.iter().map(|x| x.as_bytes()[0]));
            false
        });
        assert_eq!(expected, [0, 1, 6, 7, 8, 9, 2, 10, 11, 3, 4, 12, 13, 14, 15, 5, 16, 17]);
        for start in 0..18 {
            let mut got = Vec::new();
            loader.parallel(start, 2, |s| {
                got.extend(s.iter().map(|x| x.as_bytes()[0]));
                false
            });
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
        });
        assert_eq!(got, expected.iter().copied().cycle().skip(35).take(37).collect::<Vec<_>>());
        assert!(crate::teacher_path::teacher_groups(&serde_json::json!([a, a]).to_string()).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
