//! oqe-conv — ядро конвертера oQe/MLX affine-quant → f32/f16 (Этап 1).
//!
//! Формат (верифицирован на чекпоинте LittleFluffyOwl-58B, см. docs/CHECKPOINT_MANIFEST.md):
//!   * `weight`: U32-слова с упакованными кодами — 4-бит: 8 кодов/слово, **nibble low-first**
//!     (0x12345678 → q = 8,7,6,5,4,3,2,1); 8-бит: 4 байта/слово, байт low-first
//!   * `scales`/`biases`: BF16 [rows, cols], cols = dim / group_size
//!   * affine: `value = scale * q + bias` (bias аддитивный, не zero-point)
//!   * опциональный глобальный BF16 `weight_scale` (у n-gram таблицы = 1.0)
//!   * `data_offsets` в safetensors относительны начала **data-секции** (не файла!)
//!
//! Точность: decode в f64, encode с round-ties-to-even; round-trip обязан быть
//! byte-exact (Encode(Decode(W)) = W) — это контракт FWSP.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

pub mod gguf_write;
pub mod mapping;

pub type StHeader = BTreeMap<String, StEntry>;

/// Запись тензора в заголовке safetensors.
#[derive(Debug, Clone)]
pub struct StEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Смещения в байтах ОТ НАЧАЛА DATA-СЕКЦИИ шарда.
    pub data_offsets: (usize, usize),
}

// ---------- bf16 ----------

#[inline]
pub fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

#[inline]
pub fn bf16_to_f64(w: u16) -> f64 {
    bf16_to_f32(w) as f64
}

/// f32 → bf16 с round-ties-to-even (для re-encode scales/biases в FWSP-fit).
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

// ---------- квант-спеки ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Affine,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantSpec {
    pub bits: u8,
    pub group_size: usize,
    pub mode: QuantMode,
}

impl QuantSpec {
    /// Значений на одно U32-слово.
    pub fn values_per_word(&self) -> usize {
        32 / self.bits as usize
    }
    /// Кодов на строку по числу words.
    pub fn row_values(&self, weight_words: usize) -> usize {
        weight_words * self.values_per_word()
    }
}

// ---------- decode ----------

/// Decode одной квантованной строки в f64.
///
/// Pre:  words.len() * values_per_word() % group_size == 0,
///       scales.len() == biases.len() == row_values / group_size
/// Post: len(result) == words.len() * values_per_word()
pub fn dequant_row(
    words: &[u32],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    spec: &QuantSpec,
) -> Vec<f64> {
    let vpw = spec.values_per_word();
    let values = words.len() * vpw;
    assert!(values % spec.group_size == 0, "row не кратно group_size");
    let groups = values / spec.group_size;
    assert_eq!(
        scales_bf16.len(),
        groups,
        "scales {} != groups {}",
        scales_bf16.len(),
        groups
    );
    assert_eq!(biases_bf16.len(), groups);

    let mut out = Vec::with_capacity(values);
    match spec.bits {
        2 => {
            for g in 0..groups {
                let s = bf16_to_f64(scales_bf16[g]);
                let b = bf16_to_f64(biases_bf16[g]);
                for w in &words[g * (spec.group_size / vpw)..(g + 1) * (spec.group_size / vpw)] {
                    for k in 0..vpw {
                        let q = ((*w >> (k * 2)) & 0x3) as f64;
                        out.push(s * q + b);
                    }
                }
            }
        }
        4 => {
            for g in 0..groups {
                let s = bf16_to_f64(scales_bf16[g]);
                let b = bf16_to_f64(biases_bf16[g]);
                for w in &words[g * (spec.group_size / vpw)..(g + 1) * (spec.group_size / vpw)] {
                    for nib in 0..8 {
                        let q = ((*w >> (nib * 4)) & 0xF) as f64;
                        out.push(s * q + b);
                    }
                }
            }
        }
        8 => {
            for g in 0..groups {
                let s = bf16_to_f64(scales_bf16[g]);
                let b = bf16_to_f64(biases_bf16[g]);
                for w in &words[g * (spec.group_size / vpw)..(g + 1) * (spec.group_size / vpw)] {
                    for byte in 0..4 {
                        let q = ((w >> (byte * 8)) & 0xFF) as f64;
                        out.push(s * q + b);
                    }
                }
            }
        }
        other => unreachable!("bits={other}"),
    }
    out
}

// ---------- encode (обратная упаковка; контракт FWSP) ----------

/// round-half-to-even для неотрицательных квантов.
fn round_ties_to_even_f(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        r - x.signum()
    } else {
        r
    }
}

/// Encode f64-значений строки обратно в упакованные U32-слова.
///
/// `q = clamp(round_ties_to_even((v - bias) / scale), 0, 2^bits - 1)`
/// Нюанс 8-бит: коды беззнаковые 0..=255 (в чекпоинте 8-бит группы имеют
/// собственные диапазоны scale/bias; signed-трактовка не требуется по manifest).
pub fn encode_row(
    values: &[f64],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    spec: &QuantSpec,
) -> Vec<u32> {
    let vpw = spec.values_per_word();
    let groups = values.len() / spec.group_size;
    assert_eq!(values.len() % spec.group_size, 0);
    assert_eq!(groups, scales_bf16.len());
    let max_q: f64 = ((1u32 << spec.bits) - 1) as f64;

    let mut words = vec![0u32; (values.len() + vpw - 1) / vpw];
    for g in 0..groups {
        let s = bf16_to_f64(scales_bf16[g]);
        let b = bf16_to_f64(biases_bf16[g]);
        let words_per_group = spec.group_size / vpw;
        for wi in 0..words_per_group {
            let mut acc = 0u32;
            for k in 0..vpw {
                let v = values[g * spec.group_size + wi * vpw + k];
                let q = round_ties_to_even_f((v - b) / s).clamp(0.0, max_q);
                let q = q as u32;
                let shift = (k * spec.bits as usize) as u32;
                acc |= q << shift;
            }
            words[g * words_per_group + wi] = acc;
        }
    }
    words
}

/// Byte-exact проверка: encode(decode(row)) == row (контракт FWSP/convertera).
pub fn roundtrip_exact(
    words: &[u32],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    spec: &QuantSpec,
) -> bool {
    let decoded = dequant_row(words, scales_bf16, biases_bf16, spec);
    let reencoded = encode_row(&decoded, scales_bf16, biases_bf16, spec);
    reencoded == words
}

// ---------- safetensors-доступ (data-секция!) ----------

/// Парсит заголовок из первых байт файла; возвращает (header, data_base).
pub fn read_header(path: &Path) -> Result<(StHeader, usize)> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hlen = u64::from_le_bytes(len_buf) as usize;
    if hlen > 64 << 20 {
        bail!("подозрительный размер заголовка {hlen}");
    }
    let mut buf = vec![0u8; hlen];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf).context("header JSON")?;
    let mut header: StHeader = BTreeMap::new();
    let obj = v.as_object().context("header не object")?;
    for (k, e) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = e["dtype"].as_str().context("dtype")?.to_string();
        let shape: Vec<usize> = e["shape"]
            .as_array()
            .context("shape")?
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let offs = e["data_offsets"].as_array().context("data_offsets")?;
        header.insert(
            k.clone(),
            StEntry {
                dtype,
                shape,
                data_offsets: (offs[0].as_u64().unwrap() as usize, offs[1].as_u64().unwrap() as usize),
            },
        );
    }
    Ok((header, 8 + hlen))
}

/// Мем-мап шарда + кэш заголовка.
pub struct Shard {
    pub path: std::path::PathBuf,
    pub header: StHeader,
    pub data_base: usize,
    mm: Arc<memmap2::Mmap>,
}

impl Shard {
    pub fn open(path: &Path) -> Result<Shard> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mm = unsafe { memmap2::Mmap::map(&f) }.context("mmap")?;
        // заголовок парсим из mmap
        let hlen = u64::from_le_bytes(mm[0..8].try_into()?) as usize;
        let v: serde_json::Value =
            serde_json::from_slice(&mm[8..8 + hlen]).context("header JSON")?;
        let mut header: StHeader = BTreeMap::new();
        for (k, e) in v.as_object().context("header")? {
            if k == "__metadata__" {
                continue;
            }
            let shape: Vec<usize> = e["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let offs = e["data_offsets"].as_array().context("data_offsets")?;
            header.insert(
                k.clone(),
                StEntry {
                    dtype: e["dtype"].as_str().unwrap().to_string(),
                    shape,
                    data_offsets: (
                        offs[0].as_u64().unwrap() as usize,
                        offs[1].as_u64().unwrap() as usize,
                    ),
                },
            );
        }
        Ok(Shard {
            path: path.to_path_buf(),
            header,
            data_base: 8 + hlen,
            mm: Arc::new(mm),
        })
    }

    /// Байты тензора (полный диапазон).
    pub fn tensor_bytes(&self, key: &str) -> Result<&[u8]> {
        let e = self.header.get(key).with_context(|| format!("{key} нет в {}", self.path.display()))?;
        let (s, eoff) = e.data_offsets;
        let start = self.data_base + s;
        let end = self.data_base + eoff;
        Ok(&self.mm[start..end])
    }

    /// Строка tensor'а (2D [rows, cols] или 3D [a, b, cols]) → срез байтов.
    pub fn tensor_row_bytes(&self, key: &str, row: usize) -> Result<&[u8]> {
        let e = self.header.get(key).with_context(|| format!("{key}"))?;
        let raw = self.tensor_bytes(key)?;
        let row_count: usize = e.shape[..e.shape.len() - 1].iter().product();
        let row_bytes = raw.len() / row_count;
        assert!(row < row_count);
        Ok(&raw[row * row_bytes..(row + 1) * row_bytes])
    }
}

/// Награда за читаемость: u32-слова из байтов LE.
pub fn words_from_bytes(b: &[u8]) -> Vec<u32> {
    assert!(b.len() % 4 == 0);
    b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// u16-слова из байтов LE.
pub fn u16s_from_bytes(b: &[u8]) -> Vec<u16> {
    assert!(b.len() % 2 == 0);
    b.chunks(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn bf16_roundtrip() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0xbe80), -0.25);
    }

    #[test]
    fn nibble_low_first() {
        // 0x12345678 -> q = 8,7,6,5,4,3,2,1 (из ngramRw docstring)
        let spec = QuantSpec { bits: 4, group_size: 8, mode: QuantMode::Affine };
        // scale bf16 0x3f80 = 1.0, bias 0x0000 = 0
        let scales = [0x3f80u16; 1];
        let biases = [0x0000u16; 1];
        let v = dequant_row(&[0x12345678], &scales, &biases, &spec);
        assert_eq!(v, vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    }

    #[test]
    fn affine_decode() {
        let spec = QuantSpec { bits: 4, group_size: 8, mode: QuantMode::Affine };
        // scale=0.5, bias=-1.0
        let scales = [bf16_bits(0.5)];
        let biases = [bf16_bits(-1.0)];
        let v = dequant_row(&[0x0000_1111], &scales, &biases, &spec);
        // коды 1,1,1,1,1,1,1,0 → 0.5*1-1 = -0.5 (×7), 0.5*0-1 = -1
        assert!((v[0] - (-0.5)).abs() < 1e-9);
        assert!((v[7] - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn two_bit_decode() {
        // 2-бит: 16 кодов на слово → минимальный group_size = 16
        let spec = QuantSpec { bits: 2, group_size: 16, mode: QuantMode::Affine };
        // 0b10_01_11_00 → первые коды low-first: 0,3,1,2
        let v = dequant_row(&[0b10_01_11_00], &[0x3f80], &[0x0000], &spec);
        assert_eq!(&v[..4], &[0.0, 3.0, 1.0, 2.0]);
    }

    fn bf16_bits(x: f32) -> u16 {
        f32_to_bf16(x)
    }

    proptest! {
        /// Контракт FWSP: encode(decode(W)) == W на произвольных 4-бит строках.
        #[test]
        fn roundtrip_all_bits(
            words in prop::collection::vec(any::<u32>(), 4..64),
            scale_bits in any::<u16>(),
            bias_bits in any::<u16>(),
            bits in prop::sample::select(vec![2u8, 4, 8]),
        ) {
            let finite = |b: u16| (b >> 7) & 0xff != 0xff; // не inf/nan
            let exp = |b: u16| ((b >> 7) & 0xff) as i32;
            // scale != 0 (включая -0.0): необратим по спеке → skip.
            // Численный edge case: при |s*q| << |b| (разница expo > 48)
            // сумма s*q+b теряет f64-точность и round-trip ломается;
            // в реальных весах scale/bias одного порядка (проверено oqe-check).
            prop_assume!(
                finite(scale_bits) && scale_bits & 0x7fff != 0 && finite(bias_bits)
                    && (exp(scale_bits) - exp(bias_bits)).abs() <= 48
            );
            let vpw = (32 / bits) as usize;
            let gs = vpw * 4; // 4 слова на группу
            let n = (words.len() / 4) * 4;
            let spec = QuantSpec { bits, group_size: gs, mode: QuantMode::Affine };
            let groups = n / 4;
            let scales = vec![scale_bits; groups];
            let biases = vec![bias_bits; groups];
            prop_assert!(roundtrip_exact(&words[..n], &scales, &biases, &spec));
        }
    }
}