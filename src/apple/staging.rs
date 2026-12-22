//! Dense spill uses two alternating, preallocated layer slots. Only cold
//! matrices retain a reference to the original immutable shard.
use super::*;
use crate::{memory::dense_ids, weights::Source};

pub(super) fn fill(buffer: &Buffer, offset: usize, source: &Source, m: &Matrix) -> Result<()> {
    let len = m.bytes() / 4;
    assert!(offset + len <= buffer.length() as usize / 4);
    // The slot is new, or its previous Metal command has completed. Callers
    // own the write phase exclusively and never submit before this returns.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u32>().add(offset), len) };
    source.write_split(m.bits, dst)
}

pub(super) fn allocate(d: &DeviceRef, m: &mut Model, first: usize) -> Result<Vec<Buffer>> {
    let first = first.min(m.layers.len());
    let mut max = [0; 7];
    for layer in &m.layers[first..] {
        for (j, id) in dense_ids(layer).into_iter().enumerate() {
            max[j] = max[j].max(m.matrices[id].bytes());
        }
    }
    let mut slots: Vec<_> = (0..m.matrices.len()).map(|_| None).collect();
    if first < m.layers.len() {
        let pool: [_; 2] =
            std::array::from_fn(|_| max.map(|bytes| d.new_buffer(bytes as u64, STORAGE)));
        for (i, layer) in m.layers[first..].iter().enumerate() {
            for (j, id) in dense_ids(layer).into_iter().enumerate() {
                ensure!(
                    m.sources[id].is_some(),
                    "missing mapped shard for streamed layer"
                );
                slots[id] = Some(pool[i % 2][j].clone());
            }
        }
    }
    m.matrices
        .iter_mut()
        .enumerate()
        .map(|(i, mat)| {
            if let Some(buffer) = slots[i].take() {
                return Ok(buffer);
            }
            if let Some(src) = m.sources.get_mut(i).and_then(Option::take) {
                let buffer = d.new_buffer(mat.bytes() as u64, STORAGE);
                fill(&buffer, 0, &src, mat)?;
                Ok(buffer)
            } else {
                // Offline tests can also pass an already packed CPU matrix.
                Ok(upload_matrix(d, mat))
            }
        })
        .collect()
}

pub(super) fn load(m: &Model, buffers: &[Buffer], i: usize) -> Result<()> {
    if let Some(next) = m.layers.get(i + 1) {
        for id in dense_ids(next) {
            m.sources[id].as_ref().unwrap().prefetch();
        }
    }
    for id in dense_ids(&m.layers[i]) {
        fill(
            &buffers[id],
            0,
            m.sources[id].as_ref().unwrap(),
            &m.matrices[id],
        )?;
    }
    Ok(())
}
