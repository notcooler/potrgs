//! Headless wgpu context restricted to the Vulkan backend.
//!
//! No surface is ever created. The high-performance Vulkan adapter is picked and
//! optional features that later milestones can use are requested when the adapter
//! exposes them (never required). What was granted is recorded in [`Capabilities`].

use anyhow::{anyhow, Context, Result};

/// Optional device features that later milestones may use. Each flag is `true` only
/// if the adapter exposes the feature *and* it was enabled on the device.
#[derive(Clone, Copy, Debug, Default)]
pub struct Capabilities {
    /// `wgpu::Features::SHADER_INT64` (64-bit integers in shaders).
    pub shader_int64: bool,
    /// `wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX`.
    pub shader_int64_atomic_min_max: bool,
    /// `wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS` (64-bit atomicAdd etc., see D-ATOM).
    pub shader_int64_atomic_all_ops: bool,
    /// `wgpu::Features::SHADER_FLOAT32_ATOMIC`.
    pub shader_float32_atomic: bool,
    /// `wgpu::Features::SUBGROUP` (subgroup operations in compute shaders).
    pub subgroup: bool,
    /// `wgpu::Features::SUBGROUP_BARRIER`.
    pub subgroup_barrier: bool,
    /// `wgpu::Features::TIMESTAMP_QUERY` (pass-boundary timestamps).
    pub timestamp_query: bool,
    /// `wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    pub timestamp_query_inside_encoders: bool,
    /// `wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES`.
    pub timestamp_query_inside_passes: bool,
}

impl Capabilities {
    fn from_features(f: wgpu::Features) -> Self {
        use wgpu::Features as F;
        Self {
            shader_int64: f.contains(F::SHADER_INT64),
            shader_int64_atomic_min_max: f.contains(F::SHADER_INT64_ATOMIC_MIN_MAX),
            shader_int64_atomic_all_ops: f.contains(F::SHADER_INT64_ATOMIC_ALL_OPS),
            shader_float32_atomic: f.contains(F::SHADER_FLOAT32_ATOMIC),
            subgroup: f.contains(F::SUBGROUP),
            subgroup_barrier: f.contains(F::SUBGROUP_BARRIER),
            timestamp_query: f.contains(F::TIMESTAMP_QUERY),
            timestamp_query_inside_encoders: f.contains(F::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            timestamp_query_inside_passes: f.contains(F::TIMESTAMP_QUERY_INSIDE_PASSES),
        }
    }

    /// (name, enabled) pairs for printing.
    pub fn list(&self) -> Vec<(&'static str, bool)> {
        vec![
            ("SHADER_INT64", self.shader_int64),
            (
                "SHADER_INT64_ATOMIC_MIN_MAX",
                self.shader_int64_atomic_min_max,
            ),
            (
                "SHADER_INT64_ATOMIC_ALL_OPS",
                self.shader_int64_atomic_all_ops,
            ),
            ("SHADER_FLOAT32_ATOMIC", self.shader_float32_atomic),
            ("SUBGROUP", self.subgroup),
            ("SUBGROUP_BARRIER", self.subgroup_barrier),
            ("TIMESTAMP_QUERY", self.timestamp_query),
            (
                "TIMESTAMP_QUERY_INSIDE_ENCODERS",
                self.timestamp_query_inside_encoders,
            ),
            (
                "TIMESTAMP_QUERY_INSIDE_PASSES",
                self.timestamp_query_inside_passes,
            ),
        ]
    }
}

/// The optional features we ask for when available.
fn wanted_features() -> wgpu::Features {
    use wgpu::Features as F;
    F::SHADER_INT64
        | F::SHADER_INT64_ATOMIC_MIN_MAX
        | F::SHADER_INT64_ATOMIC_ALL_OPS
        | F::SHADER_FLOAT32_ATOMIC
        | F::SUBGROUP
        | F::SUBGROUP_BARRIER
        | F::TIMESTAMP_QUERY
        | F::TIMESTAMP_QUERY_INSIDE_ENCODERS
        | F::TIMESTAMP_QUERY_INSIDE_PASSES
}

/// A headless Vulkan device + queue.
pub struct GpuContext {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub caps: Capabilities,
    pub limits: wgpu::Limits,
}

impl GpuContext {
    /// Create the context. Fails if there is no Vulkan adapter.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            flags: wgpu::InstanceFlags::from_env_or_default(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .map_err(|e| anyhow!("no Vulkan adapter found: {e}"))?;
        let adapter_info = adapter.get_info();
        // A software adapter (llvmpipe) is picked silently when the GPU driver is broken
        // (e.g. kernel module / userspace version mismatch after an upgrade). Results
        // would be far slower and may fail on binding limits, so refuse unless asked.
        if adapter_info.device_type == wgpu::DeviceType::Cpu
            && std::env::var_os("POTR_ALLOW_CPU_ADAPTER").is_none()
        {
            return Err(anyhow!(
                "only a CPU Vulkan adapter was found ({}); the GPU driver is probably \
                 broken (check `vulkaninfo --summary` / `nvidia-smi`). Set \
                 POTR_ALLOW_CPU_ADAPTER=1 to run on it anyway",
                adapter_info.name
            ));
        }
        log::info!(
            "Vulkan adapter: {} ({:?}, driver {} {})",
            adapter_info.name,
            adapter_info.device_type,
            adapter_info.driver,
            adapter_info.driver_info
        );

        let features = adapter.features() & wanted_features();
        // Take the adapter's full limits: the scene buffers easily exceed the
        // 128 MiB default storage-binding limit.
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("potr-device"),
                required_features: features,
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("failed to create the Vulkan device")?;
        device.on_uncaptured_error(Box::new(|e| {
            log::error!("wgpu error: {e}");
            panic!("wgpu uncaptured error: {e}");
        }));
        let caps = Capabilities::from_features(device.features());
        Ok(Self {
            adapter,
            device,
            queue,
            adapter_info,
            caps,
            limits,
        })
    }

    /// Block until all submitted work has finished.
    pub fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::Wait);
    }
}
