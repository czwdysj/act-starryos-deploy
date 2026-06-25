use axerrno::AxResult;
use memory_addr::{MemoryAddr, PAGE_SIZE_4K, PageIter4K, VirtAddr};

use super::ProcessData;

/// Minimal Linux-style process memory statistics for `/proc/[pid]/status`.
#[derive(Debug, Clone, Default)]
pub struct ProcessMemStat {
    /// Total mapped virtual memory in bytes.
    pub vsize: usize,
    /// Resident memory in bytes, counted from mapped page-table entries.
    pub resident: usize,
    /// Peak resident memory in bytes.
    pub high_water: usize,
}

impl ProcessMemStat {
    /// Collect a process memory snapshot from its address space.
    pub fn collect(proc_data: &ProcessData) -> AxResult<Self> {
        let aspace = proc_data.aspace.lock();
        let mut stat = ProcessMemStat::default();

        for area in aspace.areas() {
            stat.vsize += area.size();
            stat.resident += resident_bytes(&aspace, area.start(), area.end());
        }

        stat.high_water = proc_data.update_rss_high_water(stat.resident);
        Ok(stat)
    }
}

fn resident_bytes(aspace: &crate::mm::AddrSpace, start: VirtAddr, end: VirtAddr) -> usize {
    let mut bytes = 0;
    if let Some(iter) = PageIter4K::new(start.align_down_4k(), end.align_up_4k()) {
        for vaddr in iter {
            if aspace.page_table().query(vaddr).is_ok() {
                bytes += PAGE_SIZE_4K;
            }
        }
    }
    bytes
}
