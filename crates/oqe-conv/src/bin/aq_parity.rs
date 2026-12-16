//! aq-parity — E2 приёмка: vendored MAD-Engine (gguf+quant) читает
//! сконвертированный LFO-58B-MAD.gguf и деквантит AQ-тензоры побайтово-совместимо
//! с f64-эталонным декодером oqe-conv.
//!
//! Запуск: aq_parity <lfo-mad.gguf> [--rows N] [--seed S]

use anyhow::{Context, Result};
use oqe_conv::{bf16_to_f64, dequant_row, QuantMode, QuantSpec};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = PathBuf::from(args.first().context("usage: aq_parity <gguf> [--rows N] [--seed S]")?);
    let mut rows = 8u64;
    let mut seed = 42u64;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rows" => { rows = args[i + 1].parse()?; i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            _ => i += 1,
        }
    }

    // 1) Открытие через парсер движка: валидирует MFAQ-геометрию всех AQ-тензоров.
    let t0 = std::time::Instant::now();
    let m = gguf::Model::open(&path).context("Model::open")?;
    println!(
        "открыто: {} тензоров, {}.с",
        m.tensors().len(),
        t0.elapsed().as_secs_f32()
    );
    let aq_count = m.tensors().iter().filter(|t| t.aq.is_some()).count();
    println!("AQ-тензоров с MFAQ-метаданными: {aq_count}");

    // Режим генерации LFO-layout-таблицы для verify.rs движка.
    if args.iter().any(|a| a == "--dump-layout") {
        let mut out = String::new();
        for t in m.tensors() {
            out.push_str(&format!(
                "        {:?} => ({:?}, &[{}]),\n",
                t.name,
                t.ty,
                t.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")
            ));
        }
        let mut path2 = PathBuf::from(args.first().unwrap());
        path2.set_extension("layout.rs");
        std::fs::write(&path2, out)?;
        println!("таблица Layout → {}", path2.display());
        return Ok(());
    }
    anyhow::ensure!(aq_count > 600, "ожидалось >600 AQ-тензоров");

    // 2) Выборки, покрывающие все (bits, group_size):
    let mut checked = 0usize;
    let mut combos: std::collections::BTreeSet<(u32, u64)> = Default::default();
    let mut rs = SplitMix64(seed);
    for t in m.tensors() {
        let Some(a) = t.aq else { continue };
        combos.insert((a.bits, a.group_size));
        // каждый 97-й AQ-тензор, максимум покрывающий все комбинации
        if (t.name.len() as u64 + a.row_count) % 97 != 0 && combos.len() < 6 {
            continue;
        }
        check_tensor(&m, t, rows, &mut rs)
            .with_context(|| format!("{}: bits={} gs={}", t.name, a.bits, a.group_size))?;
        checked += 1;
    }
    println!(
        "покрытые (bits, gs): {:?}; проверено тензоров: {}",
        combos, checked
    );
    anyhow::ensure!(
        combos.contains(&(2, 64)) && combos.contains(&(4, 64)) && combos.contains(&(8, 128)),
        "не все ключевые комбинации кванта встречены"
    );
    println!("PARITY OK: vendored quant == oqe-conv f64-эталон (f32 допуск)");
    Ok(())
}

fn check_tensor(
    m: &gguf::Model,
    t: &gguf::TensorInfo,
    rows: u64,
    rs: &mut SplitMix64,
) -> Result<()> {
    let a = t.aq.context("aq")?;
    let n_rows = t.n_rows();
    anyhow::ensure!(n_rows >= rows);
    let spec = QuantSpec {
        bits: a.bits as u8,
        group_size: a.group_size as usize,
        mode: QuantMode::Affine,
    };
    // детерминированные случайные строки
    let mut picks: Vec<u64> = (0..rows).map(|_| rs.next() % n_rows).collect();
    picks.push(0);
    picks.push(n_rows - 1);
    picks.sort_unstable();
    picks.dedup();

    let deq = quant::dequantize_rows(m, t, picks[0], 1);
    let _ = deq;
    for &r0 in &picks {
        let got = quant::dequantize_rows(m, t, r0, 1);
        // эталон: полный blob строки из data(), декод в f64
        let rb = t.row_byte_len() as usize;
        let data = m.data(t);
        let base = 32 + r0 as usize * rb;
        let row = &data[base..base + rb];
        let w_end = a.weight_row_bytes() as usize;
        let words: Vec<u32> = row[..w_end]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let n_groups = a.groups_per_row() as usize;
        let sc: Vec<u16> = row[w_end..w_end + n_groups * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let bi: Vec<u16> = row[w_end + n_groups * 2..w_end + n_groups * 4]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let want = dequant_row(&words, &sc, &bi, &spec);
        anyhow::ensure!(want.len() == got.len());
        let mut max_err = 0f32;
        for (g, w) in got.iter().zip(&want) {
            let wf = *w as f32;
            let err = (g - wf).abs() / wf.abs().max(1e-8);
            max_err = max_err.max(err);
        }
        anyhow::ensure!(
            max_err < 1e-5,
            "{} row {r0}: max rel err {max_err:e}",
            t.name
        );
        let _ = bf16_to_f64(0);
    }
    println!(
        "  OK {} [{} gs={} rows={}×{}] max<1e-5 ({} строк)",
        t.name, a.bits, a.group_size, t.row_len(), n_rows, picks.len()
    );
    Ok(())
}

/// Простой детерминированный PRNG (SplitMix64).
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}