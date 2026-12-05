//! GPU prefix sum and stable radix sort (ported from brush-scan / brush-sort to WGSL).

use crate::kernel::{shader_module, storage, uniform, Kernel};

pub const SCAN_BLOCK: u32 = 1024;
pub const SORT_BLOCK: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanParams {
    n: u32,
    num_blocks: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SortParams {
    n: u32,
    shift: u32,
    num_blocks: u32,
    _pad: u32,
}

pub struct Primitives {
    scan_blocks: Kernel,
    add_block_sums: Kernel,
    sort_count: Kernel,
    sort_scatter: Kernel,
}

impl Primitives {
    pub fn new(device: &wgpu::Device) -> Self {
        let scan = shader_module(device, "scan", include_str!("shaders/scan.wgsl"));
        let sort = shader_module(device, "sort", include_str!("shaders/sort.wgsl"));
        Self {
            scan_blocks: Kernel::new(device, &scan, "scan_blocks", "scan_blocks"),
            add_block_sums: Kernel::new(device, &scan, "add_block_sums", "add_block_sums"),
            sort_count: Kernel::new(device, &sort, "sort_count", "count"),
            sort_scatter: Kernel::new(device, &sort, "sort_scatter", "scatter"),
        }
    }

    /// In-place exclusive prefix sum of the first `n` u32 of `data`.
    pub fn exclusive_scan(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        data: &wgpu::Buffer,
        n: u32,
    ) {
        if n == 0 {
            return;
        }
        let num_blocks = n.div_ceil(SCAN_BLOCK);
        let sums = storage(device, "scan_block_sums", num_blocks as u64 * 4);
        let params = uniform(
            device,
            "scan_params",
            &ScanParams {
                n,
                num_blocks,
                _pad: [0; 2],
            },
        );
        let b = [(0, data), (1, &sums), (2, &params)];
        self.scan_blocks
            .dispatch_linear(device, encoder, &b, num_blocks);
        if num_blocks > 1 {
            self.exclusive_scan(device, encoder, &sums, num_blocks);
            self.add_block_sums
                .dispatch_linear(device, encoder, &b, num_blocks);
        }
    }

    /// Stable LSD radix sort of `n` (key, value) pairs on the low `bits` bits of the
    /// keys. `keys`/`vals` hold the input; `keys_tmp`/`vals_tmp` are scratch of the
    /// same size. Returns `true` if the sorted result ended in the scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn radix_sort(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        keys: &wgpu::Buffer,
        vals: &wgpu::Buffer,
        keys_tmp: &wgpu::Buffer,
        vals_tmp: &wgpu::Buffer,
        n: u32,
        bits: u32,
    ) -> bool {
        if n <= 1 || bits == 0 {
            return false;
        }
        let num_blocks = n.div_ceil(SORT_BLOCK);
        let hist = storage(device, "sort_hist", 16 * num_blocks as u64 * 4);
        let passes = bits.div_ceil(4);
        let mut src = (keys, vals);
        let mut dst = (keys_tmp, vals_tmp);
        for pass in 0..passes {
            let params = uniform(
                device,
                "sort_params",
                &SortParams {
                    n,
                    shift: pass * 4,
                    num_blocks,
                    _pad: 0,
                },
            );
            self.sort_count.dispatch_linear(
                device,
                encoder,
                &[(0, src.0), (2, &hist), (5, &params)],
                num_blocks,
            );
            self.exclusive_scan(device, encoder, &hist, 16 * num_blocks);
            self.sort_scatter.dispatch_linear(
                device,
                encoder,
                &[
                    (0, src.0),
                    (1, src.1),
                    (2, &hist),
                    (3, dst.0),
                    (4, dst.1),
                    (5, &params),
                ],
                num_blocks,
            );
            std::mem::swap(&mut src, &mut dst);
        }
        passes % 2 == 1
    }
}
