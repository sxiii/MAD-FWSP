//! gguf_write — минимальный writer GGUF v3: KV-секция копируется как raw-байты
//! из эталонной модели, каталог тензоров и данные пишутся заново.
//!
//! Кастомные типы (контракт с патчем MAD-Engine, E2):
//!   AQ2 = 100, AQ4 = 101, AQ8 = 102
//! Composite-блок AQ-тензора (self-describing):
//!   [32 B header] magic "MFAQ" | ver u32=1 | bits u32 | group_size u32 |
//!                 row_words u32 | row_count u64 | pad 8B
//!   [weight]  row_count × row_words × u32 (packed codes, low-first)
//!   [scales]  row_count × groups × bf16
//!   [biases]  row_count × groups × bf16
//!GGUF dims при этом — ЛОГИЧЕСкие value-dims (dims[0] = k, внутреннее).

use anyhow::{Context, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const AQ2: u32 = 100;
pub const AQ4: u32 = 101;
pub const AQ8: u32 = 102;
pub const F32: u32 = 0;
pub const BF16: u32 = 30;

pub fn aq_type_id(quant: &str) -> Result<u32> {
    Ok(match quant {
        "aq2" => AQ2,
        "aq4" => AQ4,
        "aq8" => AQ8,
        "f32" => F32,
        "f16" => 1,
        "bf16" => BF16,
        other => anyhow::bail!("неизвестный квант {other}"),
    })
}

/// Composite AQ header (32 байта).
#[repr(C)]
pub struct AqHeader {
    pub magic: [u8; 4], // "MFAQ"
    pub version: u32,
    pub bits: u32,
    pub group_size: u32,
    pub row_words: u32,
    pub row_count: u64,
    pub _pad: [u8; 8],
}

pub fn aq_header(bits: u32, group_size: u32, row_words: u32, row_count: u64) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[0..4].copy_from_slice(b"MFAQ");
    b[4..8].copy_from_slice(&1u32.to_le_bytes()); // version
    b[8..12].copy_from_slice(&bits.to_le_bytes());
    b[12..16].copy_from_slice(&group_size.to_le_bytes());
    b[16..20].copy_from_slice(&row_words.to_le_bytes());
    b[20..28].copy_from_slice(&row_count.to_le_bytes());
    b
}

pub fn parse_aq_header(b: &[u8]) -> Result<(u32, u32, u32, u64)> {
    anyhow::ensure!(&b[0..4] == b"MFAQ", "не MFAQ");
    let version = u32::from_le_bytes(b[4..8].try_into()?);
    anyhow::ensure!(version == 1, "версия AQ {version}");
    Ok((
        u32::from_le_bytes(b[8..12].try_into()?),
        u32::from_le_bytes(b[12..16].try_into()?),
        u32::from_le_bytes(b[16..20].try_into()?),
        u64::from_le_bytes(b[20..28].try_into()?),
    ))
}

pub struct OutTensor {
    pub name: String,
    ///GGUF-порядок: dims[0] — внутреннее (k).
    pub dims: Vec<u64>,
    pub ty: u32,
    pub data: Vec<u8>,
}

/// Пишет GGUF v3: magic, version, tensor count, kv count, raw KV bytes,
/// tensor directory, выровненные данные.
pub fn write_gguf(
    out_path: &Path,
    ref_model: &Path,
    kv_add: &[(String, String)], // дополнительные строковые KV (name и т.п.)
    tensors: &[OutTensor],
    alignment: usize,
) -> Result<()> {
    // 1) вырезаем raw KV-секцию эталона: от конца заголовка до начала
    //    tensor directory. Позиция directory: парсим заголовок эталона.
    let mut rf = File::open(ref_model)?;
    let mut magic = [0u8; 4];
    rf.read_exact(&mut magic)?;
    anyhow::ensure!(&magic == b"GGUF", "эталон не GGUF");
    let mut ver = [0u8; 4];
    rf.read_exact(&mut ver)?;
    let mut n_t = [0u8; 8];
    rf.read_exact(&mut n_t)?;
    let mut n_kv = [0u8; 8];
    rf.read_exact(&mut n_kv)?;
    let n_tensors_old = u64::from_le_bytes(n_t);
    let n_kv_old = u64::from_le_bytes(n_kv);
    // skip old KV → позиция начала directory
    skip_kv_section(&mut rf, n_kv_old)?;
    let kv_start = 24u64; // magic4+ver4+n_tensors8+n_kv8
    let mut kv_buf = vec![0u8; (rf.seek(SeekFrom::Current(0))?) as usize - kv_start as usize];
    // перечитаем KV байты (seek назад)
    rf.seek(SeekFrom::Start(kv_start))?;
    rf.read_exact(&mut kv_buf)?;
    // 2) additional KV пишем как строковые пары после сырых
    let mut extra = Vec::new();
    for (k, v) in kv_add {
        write_gguf_string(&mut extra, k);
        extra.extend_from_slice(&8u32.to_le_bytes()); // type STRING
        write_gguf_string(&mut extra, v);
    }

    // 3) считаем позиции данных
    let dir_entries_fixed = tensors.len() * 0; // placeholder
    let _ = dir_entries_fixed;
    // размер directory: на тензор = str(name) + u32 ndims + ndims×u64 + u32 ty + u64 off
    let mut dir_size = 0usize;
    for t in tensors {
        dir_size += 8 + t.name.len();
        dir_size += 4 + t.dims.len() * 8 + 4 + 8;
    }
    // выравнивание данных от начала файла
    let header_fixed = 4 + 4 + 8 + 8;
    let data_start_raw = header_fixed + kv_buf.len() + extra.len() + dir_size;
    let pad = (alignment - (data_start_raw % alignment)) % alignment;
    let data_start = data_start_raw + pad;
    let mut offset = data_start;

    let mut wf = File::create(out_path)?;
    wf.write_all(b"GGUF")?;
    wf.write_all(&ver)?;
    wf.write_all(&(tensors.len() as u64).to_le_bytes())?;
    wf.write_all(&((n_kv_old as usize + kv_add.len()) as u64).to_le_bytes())?;
    wf.write_all(&kv_buf)?;
    wf.write_all(&extra)?;

    let mut offsets = Vec::with_capacity(tensors.len());
    // directory: сначала считаем off (нужен в записи), поэтому два прохода
    for t in tensors {
        // запись directory — позиции уже известны
        let mut nb = Vec::new();
        write_gguf_string(&mut nb, &t.name);
        wf.write_all(&nb)?;
        wf.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for d in &t.dims {
            wf.write_all(&d.to_le_bytes())?;
        }
        wf.write_all(&t.ty.to_le_bytes())?;
        // offset в GGUF — ОТ начала секции данных, не от начала файла
        wf.write_all(&((offset - data_start) as u64).to_le_bytes())?;
        offsets.push(offset);
        offset += t.data.len();
    }
    wf.write_all(&vec![0u8; pad])?;
    for (t, off) in tensors.iter().zip(&offsets) {
        wf.seek(SeekFrom::Start(*off as u64))?;
        wf.write_all(&t.data)?;
    }
    wf.flush()?;
    Ok(())
}

fn skip_kv_section(f: &mut File, n_kv: u64) -> Result<()> {
    for _ in 0..n_kv {
        // key
        let mut len = [0u8; 8];
        f.read_exact(&mut len)?;
        let mut s = vec![0u8; u64::from_le_bytes(len) as usize];
        f.read_exact(&mut s)?;
        // type
        let mut t = [0u8; 4];
        f.read_exact(&mut t)?;
        skip_value(f, u32::from_le_bytes(t))?;
    }
    Ok(())
}

fn skip_value(f: &mut File, t: u32) -> Result<()> {
    match t {
        0 | 1 | 7 => {
            let mut b = [0u8; 1];
            f.read_exact(&mut b)?;
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
        }
        4 | 5 | 6 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
        }
        10 | 11 | 12 => {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
        }
        8 => {
            let mut len = [0u8; 8];
            f.read_exact(&mut len)?;
            let mut s = vec![0u8; u64::from_le_bytes(len) as usize];
            f.read_exact(&mut s)?;
        }
        9 => {
            let mut at = [0u8; 4];
            f.read_exact(&mut at)?;
            let mut n = [0u8; 8];
            f.read_exact(&mut n)?;
            for _ in 0..u64::from_le_bytes(n) {
                skip_value(f, u32::from_le_bytes(at))?;
            }
        }
        other => anyhow::bail!("неизвестный тип KV {other}"),
    }
    Ok(())
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aq_header_roundtrip() {
        let h = aq_header(2, 64, 128, 131072);
        let (bits, gs, rw, rc) = parse_aq_header(&h).unwrap();
        assert_eq!((bits, gs, rw, rc), (2, 64, 128, 131072));
    }
}