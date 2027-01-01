//! # The devices a model can run on
//!
//! What `tenslib.devices()` (python/tenslib/_devices.py) lists: the GPUs this build drives, then the processor. tensmem
//! knows the processor and NVIDIA's GPUs; a Mac's own is asked of Metal. What the Rust side cannot say of a system (a
//! Mac's memory, a processor's name outside Linux) is `None` here, and Python asks the system.

use pyo3::prelude::*;
use tensmem::device::{DeviceKind, list_devices};

/// The oldest NVIDIA GPUs the kernels run on, as CUDA's compute capability: the RTX 20 series.
const OLDEST: (u32, u32) = (7, 5);

/// A device: the name `Model`'s `device` takes, what it is called, its memory and what of it is free, in bytes.
type Device = (String, Option<String>, Option<u64>, Option<u64>);

/// The devices, the one that `device="auto"` takes first, and the processor last.
#[pyfunction]
pub fn devices(py: Python<'_>) -> Vec<Device> {
    py.detach(|| {
        let mut found: Vec<Device> = Vec::new();
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Ok(gpu) = tenslib::kernels::metal::Gpu::open() {
            found.push(("metal".into(), Some(gpu.name()), None, None));
        }
        let listed = list_devices();
        let usable = |capability: Option<(u32, u32)>| capability.is_none_or(|c| c >= OLDEST);
        for gpu in listed.iter().filter(|d| d.id.kind() == DeviceKind::Cuda && usable(d.compute_capability)) {
            found.push((gpu.id.to_string(), Some(gpu.name.clone()), gpu.total_bytes, gpu.free_bytes));
        }
        for cpu in listed.iter().filter(|d| d.id.kind() == DeviceKind::Cpu) {
            // (A container's limit, where there is one, is what a program in it has.)
            let total = cpu.limit.as_ref().map(|l| l.bytes).or(cpu.total_bytes);
            let (total, free) = match (total, cpu.free_bytes) {
                (None, None) => tenslib::host::memory().unzip(),
                known => known,
            };
            // tensmem calls it "CPU" where it does not know.
            let name = Some(cpu.name.clone()).filter(|n| n != "CPU");
            found.push(("cpu".into(), name, total, free));
        }
        found
    })
}
