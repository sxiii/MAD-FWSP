//! MAD-FWSP: in-place patch of `blk.*.ssm_a` in an existing LFO GGUF: `A_log` → `-exp(A_log)`.
//!
//! The MAD-Engine GDN kernel computes `decay = exp(softplus(α + dt_bias) · ssm_a)` and expects
//! `ssm_a = -exp(A_log)` (the Qwen4 production GGUF convention: all-negative values). oqe_convert
//! copied the raw (bf16) `A_log` instead, so decay reached e^15 and the GDN state exploded to
//! inf/NaN at token 5 of the first prefill. This rewrites the 32 f32s of every `*.ssm_a` tensor
//! in place (128 B each); the file layout, offsets and sizes are unchanged.
//!
//! Usage: `oqe_patch_ssm_a <model.gguf>` — idempotent only in the sense that running it twice
//! would apply -exp twice; it refuses to run when a value is already ≤ 0 (patched or impossible
//! for a raw A_log that exp()s into range… actually A_log can be any sign; the guard is the
//! magnitude: patched values are ≤ 0 by construction, raw A_log of this model is in [-8, 8]).

use anyhow::{bail, Result};
use gguf::Model;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: oqe_patch_ssm_a <model.gguf>");
    let m = Model::open(&path)?;
    let mut f: File = OpenOptions::new().read(true).write(true).open(&path)?;
    let mut patched = 0usize;
    let mut skipped = 0usize;
    for t in m.tensors() {
        if !t.name.ends_with(".ssm_a") {
            continue;
        }
        let d = m.data(t);
        anyhow::ensure!(d.len() == 128, "{}: expected 32 f32, got {} B", t.name, d.len());
        let vals: Vec<f32> = d
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if vals.iter().all(|&x| x <= 0.0) {
            // already patched (or a suspicious file) — leave it alone
            skipped += 1;
            continue;
        }
        let out: Vec<u8> = vals
            .iter()
            .flat_map(|x| (-x.exp()).to_le_bytes())
            .collect();
        let off = m.files[t.shard].data_offset + t.offset;
        f.seek(SeekFrom::Start(off))?;
        f.write_all(&out)?;
        patched += 1;
    }
    f.flush()?;
    drop(f);
    if patched == 0 && skipped == 0 {
        bail!("no *.ssm_a tensors found in {path}");
    }
    // verify through a fresh mapping
    let m2 = Model::open(&path)?;
    let mut bad = 0usize;
    for t in m2.tensors().iter().filter(|t| t.name.ends_with(".ssm_a")) {
        let ok = m2
            .data(t)
            .chunks(4)
            .all(|c| f32::from_le_bytes(c.try_into().unwrap()) <= 0.0);
        if !ok {
            bad += 1;
        }
    }
    println!("patched {patched}, skipped {skipped}, verify-bad {bad}");
    anyhow::ensure!(bad == 0, "verification failed");
    Ok(())
}