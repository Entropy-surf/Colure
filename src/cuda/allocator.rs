use std::collections::{BTreeMap, HashMap};

use super::ffi::{check_cu, cuMemAlloc_v2, cuMemFree_v2, CUdeviceptr};

const ALIGN: usize = 256;

#[inline]
fn align_up(n: usize) -> usize {
    let n = if n == 0 { ALIGN } else { n };
    (n + ALIGN - 1) & !(ALIGN - 1)
}

/// High-speed caching VRAM allocator with best-fit block reuse and exact telemetry.
pub struct CachingAllocator {
    /// Map from block size -> stack of free device pointers
    free_blocks: BTreeMap<usize, Vec<CUdeviceptr>>,
    /// Map from active device pointer -> allocated block size
    live_blocks: HashMap<CUdeviceptr, usize>,
    pub active_bytes: usize,
    pub peak_active_bytes: usize,
    pub reserved_bytes: usize,
    pub peak_reserved_bytes: usize,
    pub total_allocs: u64,
    pub cache_hits: u64,
}

impl CachingAllocator {
    pub fn new() -> Self {
        Self {
            free_blocks: BTreeMap::new(),
            live_blocks: HashMap::new(),
            active_bytes: 0,
            peak_active_bytes: 0,
            reserved_bytes: 0,
            peak_reserved_bytes: 0,
            total_allocs: 0,
            cache_hits: 0,
        }
    }

    pub fn alloc(&mut self, requested_bytes: usize) -> Result<CUdeviceptr, String> {
        let size = align_up(requested_bytes);
        self.total_allocs += 1;

        // Best-fit reuse within 15% slack to minimize fragmentation and VRAM overhead
        let max_reuse = size + (size / 7).max(4096);
        let candidate_size = self
            .free_blocks
            .range(size..=max_reuse)
            .find(|(_, v)| !v.is_empty())
            .map(|(&sz, _)| sz);

        if let Some(block_sz) = candidate_size {
            let ptr = self.free_blocks.get_mut(&block_sz).unwrap().pop().unwrap();
            if self.free_blocks.get(&block_sz).unwrap().is_empty() {
                self.free_blocks.remove(&block_sz);
            }
            self.live_blocks.insert(ptr, block_sz);
            self.active_bytes += block_sz;
            if self.active_bytes > self.peak_active_bytes {
                self.peak_active_bytes = self.active_bytes;
            }
            self.cache_hits += 1;
            return Ok(ptr);
        }

        // Allocate fresh block from CUDA driver
        let mut ptr: CUdeviceptr = 0;
        let res = unsafe { cuMemAlloc_v2(&mut ptr, size) };
        if res != 0 {
            // Reclaim cached blocks and retry once
            self.empty_cache();
            check_cu(
                unsafe { cuMemAlloc_v2(&mut ptr, size) },
                "cuMemAlloc_v2(retry)",
            )?;
        }

        self.live_blocks.insert(ptr, size);
        self.active_bytes += size;
        self.reserved_bytes += size;
        if self.active_bytes > self.peak_active_bytes {
            self.peak_active_bytes = self.active_bytes;
        }
        if self.reserved_bytes > self.peak_reserved_bytes {
            self.peak_reserved_bytes = self.reserved_bytes;
        }
        Ok(ptr)
    }

    pub fn free(&mut self, ptr: CUdeviceptr) {
        if ptr == 0 {
            return;
        }
        if let Some(block_sz) = self.live_blocks.remove(&ptr) {
            self.active_bytes = self.active_bytes.saturating_sub(block_sz);
            self.free_blocks.entry(block_sz).or_default().push(ptr);
        }
    }

    pub fn empty_cache(&mut self) {
        let blocks = std::mem::take(&mut self.free_blocks);
        for (sz, ptrs) in blocks {
            for ptr in ptrs {
                unsafe {
                    let _ = cuMemFree_v2(ptr);
                }
                self.reserved_bytes = self.reserved_bytes.saturating_sub(sz);
            }
        }
    }

    pub fn reset_peak_stats(&mut self) {
        self.peak_active_bytes = self.active_bytes;
        self.peak_reserved_bytes = self.reserved_bytes;
    }
}
