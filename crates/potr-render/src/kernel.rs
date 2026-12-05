//! Small helpers around compute pipelines with auto-derived layouts.

use wgpu::util::DeviceExt;

const COMMON: &str = include_str!("shaders/common.wgsl");

/// Workgroups per grid dimension; larger 1D dispatches wrap into y.
const MAX_GROUPS_X: u32 = 65535;

/// A compute pipeline for one WGSL entry point. Bindings are given as
/// `(binding index, buffer)`; only the bindings the entry point uses may be passed.
pub struct Kernel {
    pub label: &'static str,
    pipeline: wgpu::ComputePipeline,
}

/// Compile a WGSL module with the shared prelude prepended.
pub fn shader_module(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{COMMON}\n{src}").into()),
    })
}

impl Kernel {
    pub fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        label: &'static str,
        entry: &str,
    ) -> Self {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { label, pipeline }
    }

    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        bindings: &[(u32, &wgpu::Buffer)],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bindings
            .iter()
            .map(|(b, buf)| wgpu::BindGroupEntry {
                binding: *b,
                resource: buf.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.label),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Record a dispatch of `groups` workgroups (wrapped into a 2D grid) in its own
    /// compute pass. wgpu inserts the storage-buffer barriers between passes.
    pub fn dispatch_linear(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: u32,
    ) {
        if groups == 0 {
            return;
        }
        let x = groups.min(MAX_GROUPS_X);
        let y = groups.div_ceil(x);
        self.dispatch(device, encoder, bindings, [x, y, 1]);
    }

    pub fn dispatch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) {
        if groups.contains(&0) {
            return;
        }
        let bg = self.bind_group(device, bindings);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }
}

/// Create a small uniform buffer from a POD value.
pub fn uniform<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, value: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(value),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

/// Create a storage buffer of `size` bytes (at least 4).
pub fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Create a storage buffer initialised with `data`.
pub fn storage_init<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
) -> wgpu::Buffer {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    if bytes.len() < 16 {
        let mut padded = bytes.to_vec();
        padded.resize(16, 0);
        return device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

/// Read `size` bytes of a buffer back to the host (blocking).
pub fn read_back(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Vec<u8> {
    read_back_many(device, queue, &[(src, size)]).pop().unwrap()
}

/// Read several buffers back with a single submission.
pub fn read_back_many(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    srcs: &[(&wgpu::Buffer, u64)],
) -> Vec<Vec<u8>> {
    let mut encoder = device.create_command_encoder(&Default::default());
    let stagings: Vec<(wgpu::Buffer, u64)> = srcs
        .iter()
        .map(|(src, size)| {
            let padded = (*size).max(4).next_multiple_of(4);
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: padded,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(src, 0, &staging, 0, padded);
            (staging, *size)
        })
        .collect();
    queue.submit(Some(encoder.finish()));
    for (s, _) in &stagings {
        s.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
    }
    let _ = device.poll(wgpu::PollType::Wait);
    stagings
        .into_iter()
        .map(|(s, size)| {
            let data = s.slice(..).get_mapped_range()[..size as usize].to_vec();
            s.unmap();
            data
        })
        .collect()
}
