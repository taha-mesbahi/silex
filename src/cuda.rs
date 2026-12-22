//! Experimental CUDA driver path. No link-time CUDA installation is required.
use crate::{cpu::Projection, model::Model};
use anyhow::{Result, ensure};
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use std::{collections::HashMap, sync::Arc};

pub struct Cuda {
    stream: Arc<CudaStream>,
    kernels: Vec<(CudaFunction, CudaSlice<u32>, u32, usize)>,
}
impl Cuda {
    pub fn new(m: &Model) -> Result<Self> {
        // Resolve system driver symbols before making any calls through cudarc.
        ensure!(
            unsafe {
                cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
            },
            "CUDA driver and NVRTC are required"
        );
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        let mut compiled = HashMap::new();
        let mut kernels = vec![];
        for w in &m.matrices {
            let key = (w.cols, w.bits);
            if let std::collections::hash_map::Entry::Vacant(slot) = compiled.entry(key) {
                let code = format!(
                    "#define COLS {}u\n#define BITS {}u\n{}",
                    w.cols,
                    w.bits,
                    include_str!("projection.cu")
                );
                let module = ctx.load_module(compile_ptx(code)?)?;
                slot.insert(module.load_function("matvec")?);
            }
            kernels.push((
                compiled[&key].clone(),
                stream.clone_htod(&w.words)?,
                w.rows as u32,
                w.cols,
            ));
        }
        Ok(Self { stream, kernels })
    }
}
impl Projection for Cuda {
    fn project(&self, id: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (kernel, weights, rows, cols) = &self.kernels[id];
        ensure!(x.len() == *cols, "invalid projection input");
        let input = self.stream.clone_htod(x)?;
        let mut out = self.stream.alloc_zeros::<f32>(*rows as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(4), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(kernel);
        launch.arg(weights).arg(&input).arg(&mut out).arg(rows);
        // The kernel guards its last partial block. All four arguments live through launch.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(self.stream.clone_dtoh(&out)?)
    }
}
