//! gguf_write — минимальный writer GGUF v3: KV-секция копируется как raw-байты
//! из эталонной модели, каталог тензоров и данные пишутся заново.
//!
//! Кастомные типы (контракт с патчем MAD-Engine, E2):
//!   AQ2 = 100, AQ4 = 101, AQ8 = 102
//! Composite-блок AQ-тензора (self-describing):
//!   [32 B header] magic "MFAQ" | ver u32=1 | bits u32 | group_size u32 |
//!                 row_words u32 | row_count u64 | pad 8B
//!   далее row_count строк, каждая построчно интерлизована:
//!     [weight]  row_words × u32 (packed codes, low-first)
//!     [scales]  groups × bf16
//!     [biases]  groups × bf16
//!   (row_bytes = row_words·4 + 2·groups·2; так читают gguf::Model::rows,
//!    ядра w16_aq/unit_aq и CPU deq_aq в MAD-Engine)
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

/// KV-правка (MAD-FWSP E2 ч.3): замещает PLE-параметры базовой модели на
/// параметры LFO и добавляет отсутствующие ключи (global scale таблицы).
pub enum KvPatch {
    I64Array(String, Vec<i64>),
    F32(String, f32),
}

impl KvPatch {
    fn key(&self) -> &str {
        match self {
            Self::I64Array(k, _) | Self::F32(k, _) => k,
        }
    }
}

fn gguf_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn read_kv_str(b: &[u8], pos: &mut usize) -> Result<String> {
    let n = u64::from_le_bytes(b[*pos..*pos + 8].try_into()?) as usize;
    *pos += 8;
    let s = String::from_utf8(b[*pos..*pos + n].to_vec())?;
    *pos += n;
    Ok(s)
}

/// Длина значения KV-типа `ty`, начинающегося в `*pos` (двигает `*pos`).
fn kv_value_len(b: &[u8], pos: &mut usize, ty: u32) -> Result<usize> {
    let start = *pos;
    match ty {
        0 | 1 | 7 => *pos += 1,
        2 | 3 => *pos += 2,
        4 | 5 | 6 => *pos += 4,
        8 => {
            read_kv_str(b, pos)?;
        }
        9 => {
            let elem = u32::from_le_bytes(b[*pos..*pos + 4].try_into()?);
            *pos += 4;
            let n = u64::from_le_bytes(b[*pos..*pos + 8].try_into()?);
            *pos += 8;
            if elem == 8 {
                // массив строк: каждая — u64-длина + байты
                for _ in 0..n {
                    read_kv_str(b, pos)?;
                }
            } else {
                *pos += n as usize * elem_size(elem)?;
            }
        }
        10 | 11 | 12 => *pos += 8,
        other => anyhow::bail!("неизвестный тип KV {other}"),
    }
    Ok(*pos - start)
}

fn elem_size(ty: u32) -> Result<usize> {
    Ok(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        8 => anyhow::bail!("строковый массив не поддерживается"),
        10 | 11 | 12 => 8,
        other => anyhow::bail!("неизвестный тип элемента {other}"),
    })
}

fn encode_i64_array(key: &str, vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    gguf_str(&mut out, key);
    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    out.extend_from_slice(&11u32.to_le_bytes()); // элемент I64
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_f32(key: &str, v: f32) -> Vec<u8> {
    let mut out = Vec::new();
    gguf_str(&mut out, key);
    out.extend_from_slice(&6u32.to_le_bytes()); // F32
    out.extend_from_slice(&v.to_le_bytes());
    out
}

/// Проходит по raw-KV эталона, замещает/добавляет ключи из `patches`.
/// Возвращает новые байты и число ДОБАВЛЕННЫХ ключей (для счётчика n_kv).
pub fn patch_kv(kv: &[u8], patches: &[KvPatch]) -> Result<(Vec<u8>, usize)> {
    let mut out = Vec::with_capacity(kv.len() + 1024);
    let mut pos = 0usize;
    let mut matched = vec![false; patches.len()];
    while pos < kv.len() {
        let name = read_kv_str(kv, &mut pos)?;
        let ty = u32::from_le_bytes(kv[pos..pos + 4].try_into()?);
        pos += 4;
        let vstart = pos;
        if std::env::var_os("KVWALK").is_some() {
            eprintln!("kvwalk: pos={pos} key={name:?} ty={ty}");
        }
        kv_value_len(kv, &mut pos, ty)?;
        let raw = &kv[vstart..pos];
        // первый unmatched-патч с этим ключом
        let hit = patches
            .iter()
            .enumerate()
            .find(|(i, p)| p.key() == name && !matched[*i]);
        if let Some((i, p)) = hit {
            matched[i] = true;
            match p {
                KvPatch::I64Array(_, vals) => {
                    anyhow::ensure!(ty == 9, "{name}: в эталоне не ARRAY (тип {ty})");
                    out.extend_from_slice(&encode_i64_array(&name, vals));
                }
                KvPatch::F32(_, v) => {
                    out.extend_from_slice(&encode_f32(&name, *v));
                }
            }
        } else {
            gguf_str(&mut out, &name);
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(raw);
        }
    }
    let mut added = 0usize;
    for (i, p) in patches.iter().enumerate() {
        if matched[i] {
            continue;
        }
        added += 1;
        match p {
            KvPatch::I64Array(k, vals) => out.extend_from_slice(&encode_i64_array(k, vals)),
            KvPatch::F32(k, v) => out.extend_from_slice(&encode_f32(k, *v)),
        }
    }
    Ok((out, added))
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
    kv_patch: &[KvPatch],        // правки/добавления не-строковых KV (MAD-FWSP)
    tensors: &[OutTensor],
    alignment: usize,
    // MAD-FWSP: запись в directory без данных в этом проходе — данные
    // дописываются стримом по возвращённому смещению (n-gram 12.8 GB).
    extra_tensor: Option<(&str, Vec<u64>, u32, u64)>,
) -> Result<u64> {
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
    // 1b) правим raw KV: PLE-параметры LFO + global scale
    if std::env::var_os("KVWALK").is_some() {
        eprintln!("kv_buf len={} head={:02x?}", kv_buf.len(), &kv_buf[..32.min(kv_buf.len())]);
    }
    let (kv_buf, kv_added) = patch_kv(&kv_buf, kv_patch)?;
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
    if let Some((name, dims, _, _)) = &extra_tensor {
        dir_size += 8 + name.len();
        dir_size += 4 + dims.len() * 8 + 4 + 8;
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
    let n_dir = tensors.len() + usize::from(extra_tensor.is_some());
    wf.write_all(&(n_dir as u64).to_le_bytes())?;
    wf.write_all(&((n_kv_old as usize + kv_add.len() + kv_added) as u64).to_le_bytes())?;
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
    if let Some((name, dims, ty, len)) = &extra_tensor {
        let mut nb = Vec::new();
        write_gguf_string(&mut nb, name);
        wf.write_all(&nb)?;
        wf.write_all(&(dims.len() as u32).to_le_bytes())?;
        for d in dims {
            wf.write_all(&d.to_le_bytes())?;
        }
        wf.write_all(&ty.to_le_bytes())?;
        wf.write_all(&((offset - data_start) as u64).to_le_bytes())?;
    }
    wf.write_all(&vec![0u8; pad])?;
    for (t, off) in tensors.iter().zip(&offsets) {
        wf.seek(SeekFrom::Start(*off as u64))?;
        wf.write_all(&t.data)?;
    }
    wf.flush()?;
    // позиция, куда вызывающий допишет данные extra-записи
    Ok(offset as u64)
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