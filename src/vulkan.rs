//! Experimental Vulkan projections, with attention and normalization on the host.
use crate::{cpu::Projection, model::Model};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use wgpu::*;

struct Kernel {
    pipeline: ComputePipeline,
    bindings: BindGroup,
    input: Buffer,
    output: Buffer,
    readback: Buffer,
    rows: usize,
}
pub struct Vulkan {
    device: Device,
    queue: Queue,
    kernels: Vec<Kernel>,
}
impl Vulkan {
    pub fn new(m: &Model) -> Result<Self> {
        pollster::block_on(Self::init(m))
    }
    async fn init(m: &Model) -> Result<Self> {
        let instance = Instance::new(&InstanceDescriptor {
            backends: Backends::VULKAN,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .await
            .context("Vulkan adapter unavailable")?;
        ensure!(
            adapter.get_info().backend == Backend::Vulkan,
            "expected a Vulkan adapter"
        );
        let caps = adapter.limits();
        let limit = m
            .matrices
            .iter()
            .map(|w| w.words.len() * 4)
            .max()
            .unwrap_or_default();
        ensure!(
            limit <= caps.max_storage_buffer_binding_size as usize
                && limit as u64 <= caps.max_buffer_size,
            "matrix exceeds Vulkan storage buffer limit"
        );
        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                required_limits: Limits {
                    max_storage_buffer_binding_size: caps.max_storage_buffer_binding_size,
                    max_buffer_size: caps.max_buffer_size,
                    ..Limits::default()
                },
                ..Default::default()
            })
            .await?;
        let mut compiled = HashMap::new();
        let mut kernels = vec![];
        device.push_error_scope(ErrorFilter::Validation);
        for w in &m.matrices {
            let pipeline = compiled
                .entry((w.cols, w.bits))
                .or_insert_with(|| {
                    let wgsl = format!(
                        "const COLS:u32={}u; const BITS:u32={}u;\n{}",
                        w.cols,
                        w.bits,
                        include_str!("portable.wgsl")
                    );
                    let module = device.create_shader_module(ShaderModuleDescriptor {
                        label: None,
                        source: ShaderSource::Wgsl(wgsl.into()),
                    });
                    device.create_compute_pipeline(&ComputePipelineDescriptor {
                        label: None,
                        layout: None,
                        module: &module,
                        entry_point: Some("matvec"),
                        // Every lane initializes its own scratch slot before the barrier.
                        compilation_options: PipelineCompilationOptions {
                            zero_initialize_workgroup_memory: false,
                            ..Default::default()
                        },
                        cache: None,
                    })
                })
                .clone();
            let buffer = |n: usize, usage| {
                device.create_buffer(&BufferDescriptor {
                    label: None,
                    size: (n * 4) as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let weights = buffer(
                w.words.len(),
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            );
            if let Some(error) = device.pop_error_scope().await {
                anyhow::bail!("{error}");
            }
            device.push_error_scope(ErrorFilter::Validation);
            queue.write_buffer(&weights, 0, bytemuck::cast_slice(&w.words));
            let input = buffer(w.cols, BufferUsages::STORAGE | BufferUsages::COPY_DST);
            let output = buffer(w.rows, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
            let readback = buffer(w.rows, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
            let bindings = device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[(0, &weights), (1, &input), (2, &output)].map(|(binding, b)| {
                    BindGroupEntry {
                        binding,
                        resource: b.as_entire_binding(),
                    }
                }),
            });
            if let Some(error) = device.pop_error_scope().await {
                anyhow::bail!("{error}");
            }
            device.push_error_scope(ErrorFilter::Validation);
            kernels.push(Kernel {
                pipeline,
                bindings,
                input,
                output,
                readback,
                rows: w.rows,
            });
        }
        if let Some(error) = device.pop_error_scope().await {
            anyhow::bail!("{error}");
        }
        Ok(Self {
            device,
            queue,
            kernels,
        })
    }
}
impl Projection for Vulkan {
    fn project(&self, id: usize, x: &[f32]) -> Result<Vec<f32>> {
        let k = &self.kernels[id];
        self.queue
            .write_buffer(&k.input, 0, bytemuck::cast_slice(x));
        let mut cmd = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = cmd.begin_compute_pass(&Default::default());
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, &k.bindings, &[]);
            pass.dispatch_workgroups(k.rows.div_ceil(8) as u32, 1, 1);
        }
        cmd.copy_buffer_to_buffer(&k.output, 0, &k.readback, 0, (k.rows * 4) as u64);
        self.queue.submit([cmd.finish()]);
        let slice = k.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(PollType::Wait)?;
        rx.recv()??;
        let y = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        k.readback.unmap();
        Ok(y)
    }
}
