//! plegg — sidecar-зеркало PLE n-gram таблицы (`per_layer_token_embd.weight`)
//! для FWSP (E3).
//!
//! Зачем: GGUF остаётся нетронутым (pristine baseline), FWSP pwrite'ит
//! строки в зеркало `*.plegg`; движок переключается на зеркало через
//! `AMD_ENGINE_NGRAM`. Формат: 4096-байтный заголовок + плотные строки
//! по 80 B (`[codes 64][scales 8][biases 8]`, AQ4 gs=32, 4 группы по 32 —
//! тот же побайтовый срез, что и в GGUF, поэтому pwrite-совместимо).
//!
//! Загрузка: mmap + LRU-кэш раскодированных горячих строк; холодные
//! строкe come со SSD через page cache (как expert-offload plumbing).

use anyhow::{Context, Result};
use memmap2::Mmap;
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Имя тензора-источника в GGUF (как в MAD-Engine model/src/ngram.rs).
pub const TENSOR: &str = "per_layer_token_embd.weight";
/// Число строк таблицы LFO-58B.
pub const ROWS: u64 = 160_003_584;
/// Размер строки: 64 codes + 8 scales + 8 biases (AQ4, gs=32, 4 группы).
pub const ROW_BYTES: u64 = 80;
/// MFAQ-заголовок перед строками AQ-тензора в GGUF.
const MFAQ_HEADER: u64 = 32;
/// Размер заголовка sidecar (выровнен на 4K).
pub const HEADER_BYTES: u64 = 4096;
const MAGIC: &[u8; 8] = b"PLEGG001";

/// Заголовок sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub version: u32,
    pub row_bytes: u32,
    pub row_count: u64,
    /// Смещение первой строки внутри исходного GGUF (data_offset+t.offset+MFAQ).
    pub src_row_offset: u64,
    /// Длина байтовой области строк в источнике (row_count * row_bytes).
    pub src_region_bytes: u64,
    /// Путь исходного GGUF (для манифеста/аудита).
    pub source: String,
}

impl Header {
    pub fn to_bytes(&self) -> anyhow::Result<Vec<u8>> {
        let mut b = vec![0u8; HEADER_BYTES as usize];
        b[0..8].copy_from_slice(MAGIC);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.row_bytes.to_le_bytes());
        b[16..24].copy_from_slice(&self.row_count.to_le_bytes());
        b[24..32].copy_from_slice(&self.src_row_offset.to_le_bytes());
        b[32..40].copy_from_slice(&self.src_region_bytes.to_le_bytes());
        let src = self.source.as_bytes();
        anyhow::ensure!(src.len() < 1024, "путь к источнику длиннее 1023 байт");
        b[40..44].copy_from_slice(&(src.len() as u32).to_le_bytes());
        b[44..44 + src.len()].copy_from_slice(src);
        Ok(b)
    }

    fn from_bytes(b: &[u8]) -> Result<Header> {
        anyhow::ensure!(&b[0..8] == MAGIC, "не plegg-файл (magic)");
        let u = |r: std::ops::Range<usize>| -> Result<u64> {
            Ok(u64::from_le_bytes(b[r.start..r.end].try_into().unwrap()))
        };
        let src_len = u32::from_le_bytes(b[40..44].try_into().unwrap()) as usize;
        anyhow::ensure!(44 + src_len <= b.len(), "заголовок обрезан");
        Ok(Header {
            version: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            row_bytes: u32::from_le_bytes(b[12..16].try_into().unwrap()) as u32,
            row_count: u(16..24)?,
            src_row_offset: u(24..32)?,
            src_region_bytes: u(32..40)?,
            source: String::from_utf8(b[44..44 + src_len].to_vec())?,
        })
    }
}

/// Извлечь строки PLE-таблицы из GGUF в sidecar (disk-only, потоково).
///
/// Чтение — mmap GGUF (page cache), запись — последовательный поток в
/// `out`; пиковая память ~chunk.GGUF уже должен содержать таблицу
/// `TENSOR` формата AQ4 gs=32 `[128, ROWS]` (иначе ошибка).
pub fn extract(gguf: &Path, out: &Path, chunk_mb: u64) -> Result<Header> {
    let model = gguf::Model::open(gguf).context("открыть GGUF")?;
    let t = model
        .tensor(TENSOR)
        .ok_or_else(|| anyhow::anyhow!("в GGUF нет тензора {TENSOR}"))?;
    anyhow::ensure!(
        t.dims == vec![128, ROWS] && t.row_byte_len() == ROW_BYTES,
        "{TENSOR}: {:?} row_bytes={} — ожидалось [128, {ROWS}] × {ROW_BYTES}",
        t.dims,
        t.row_byte_len()
    );
    let a = t
        .aq
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("{TENSOR}: не AQ-тензор"))?;
    anyhow::ensure!(a.bits == 4 && a.group_size == 32, "{TENSOR}: aq bits={} gs={}", a.bits, a.group_size);

    let f = &model.files[t.shard];
    let start = f.data_offset + t.offset + MFAQ_HEADER;
    let region = t.n_rows() * t.row_byte_len();
    let header = Header {
        version: 1,
        row_bytes: ROW_BYTES as u32,
        row_count: t.n_rows(),
        src_row_offset: start,
        src_region_bytes: region,
        source: f.path.to_string_lossy().into(),
    };

    let mut dst = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out)?;
    dst.write_all(&header.to_bytes()?)?;
    let chunk = (chunk_mb.max(1)) << 20;
    let mut off = 0u64;
    let map = &f.mmap;
    while off < region {
        let n = chunk.min(region - off) as usize;
        // mmap GGUF — read-only вход, который никто не меняет; Mmap::get границы проверяет сам
        let src = map
            .get(start as usize + off as usize..start as usize + off as usize + n)
            .context("mmap-срез таблицы")?;
        dst.write_all(src)?;
        off += n as u64;
    }
    dst.sync_all()?;
    Ok(header)
}

/// Открытое sidecar-зеркало: mmap строк + доступ к строкам.
pub struct Sidecar {
    mmap: Mmap,
    pub header: Header,
}

impl Sidecar {
    pub fn open(path: impl AsRef<Path>) -> Result<Sidecar> {
        let f = File::open(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        let want = HEADER_BYTES + Sidecar::expected_rows(path.as_ref(), &f)?;
        let md = f.metadata()?;
        anyhow::ensure!(
            md.len() >= want,
            "файл {} меньше ожидаемого {} байт",
            path.as_ref().display(),
            want
        );
        // SAFETY: sidecar — вход FWSP, меняется только офлайн (fwsp pwrite).
        let mmap = unsafe { Mmap::map(&f) }?;
        let header = Header::from_bytes(&mmap[..HEADER_BYTES as usize])?;
        Ok(Sidecar { mmap, header })
    }

    fn expected_rows(_path: &Path, f: &File) -> Result<u64> {
        // предварительное чтение заголовка для размера
        let mut buf = [0u8; HEADER_BYTES as usize];
        let mut f2 = f.try_clone()?;
        f2.read_exact(&mut buf)?;
        let h = Header::from_bytes(&buf)?;
        Ok(h.row_count * h.row_bytes as u64)
    }

    /// Строка `id` — побайтовый срез `[codes|scales|biases]`.
    pub fn row(&self, id: u64) -> Result<&[u8]> {
        anyhow::ensure!(id < self.header.row_count, "row {id} >= {}", self.header.row_count);
        let s = (HEADER_BYTES + id * self.header.row_bytes as u64) as usize;
        Ok(&self.mmap[s..s + self.header.row_bytes as usize])
    }

    /// Записать строку по открытому пути (pwrite-совместимо + fsync).
    pub fn write_row_at(path: &Path, id: u64, row_bytes: u32, row_count: u64, bytes: &[u8]) -> Result<()> {
        anyhow::ensure!(id < row_count, "row {id} >= {row_count}");
        anyhow::ensure!(
            bytes.len() == row_bytes as usize,
            "строка {} байт, ожидалось {row_bytes}",
            bytes.len()
        );
        let mut f = OpenOptions::new().write(true).open(path)?;
        f.seek(SeekFrom::Start(HEADER_BYTES + id * row_bytes as u64))?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    }
}

/// Раскодировать одну строку sidecar в f32 (128 значений, affine
/// `v = s·q + b`, 4 группы по 32; порядок в строке: codes, scales, biases —
/// тот же, что aq_interleave в конвертере).
pub fn dequant_row(row: &[u8]) -> Vec<f32> {
    debug_assert_eq!(row.len(), 80, "строка не 80 байт");
    let mut out = Vec::with_capacity(128);
    for g in 0..4 {
        let s = u16::from_le_bytes([row[64 + g * 2], row[64 + g * 2 + 1]]);
        let b = u16::from_le_bytes([row[72 + g * 2], row[72 + g * 2 + 1]]);
        let s = bf16_to_f32(s);
        let b = bf16_to_f32(b);
        for k in 0..32 {
            let byte = row[g * 16 + k / 2];
            let q = if k % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
            out.push(s * q + b);
        }
    }
    out
}

fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

/// LRU-кэш раскодированных строк: горячие строки в RAM, холодные come
/// с SSD через mmap. При fwsp-pwrite вызывающий обязан `invalidate(id)`.
pub struct RowCache {
    cap: usize,
    map: HashMap<u64, Vec<f32>>,
    order: VecDeque<u64>,
}

impl RowCache {
    pub fn new(cap: usize) -> RowCache {
        RowCache {
            cap: cap.max(1),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Инвалидация одной строки (после fwsp pwrite) — контракт reload.
    pub fn invalidate(&mut self, id: u64) {
        if self.map.remove(&id).is_some() {
            self.order.retain(|&x| x != id);
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    /// Строка `id`: из кэша либо decode из sidecar с LRU-вытеснением.
    pub fn get(&mut self, sc: &Sidecar, id: u64) -> Result<Vec<f32>> {
        if let Some(v) = self.map.get(&id) {
            // refresh LRU
            if let Some(pos) = self.order.iter().position(|&x| x == id) {
                self.order.remove(pos);
            }
            self.order.push_back(id);
            return Ok(v.clone());
        }
        let v = dequant_row(sc.row(id)?);
        if self.map.len() == self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.map.insert(id, v.clone());
        self.order.push_back(id);
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_row(scales: [f32; 4], biases: [f32; 4], codes: [u8; 128]) -> Vec<u8> {
        let f2b = |x: f32| ((x.to_bits() >> 16) as u16).to_le_bytes().to_vec();
        let mut row = vec![0u8; 80];
        for (i, &q) in codes.iter().enumerate() {
            if i % 2 == 0 {
                row[i / 2] |= q;
            } else {
                row[i / 2] |= q << 4;
            }
        }
        for g in 0..4 {
            row[64 + g * 2..66 + g * 2].copy_from_slice(&f2b(scales[g]));
            row[72 + g * 2..74 + g * 2].copy_from_slice(&f2b(biases[g]));
        }
        row
    }

    fn tempfile(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("plegg-test-{name}-{}", std::process::id()))
    }

    #[test]
    fn header_roundtrip() {
        let h = Header {
            version: 1,
            row_bytes: 80,
            row_count: ROWS,
            src_row_offset: 12345,
            src_region_bytes: ROWS * 80,
            source: "/some/model.gguf".into(),
        };
        let b = h.to_bytes().unwrap();
        assert_eq!(Header::from_bytes(&b).unwrap(), h);
        assert_eq!(b.len(), 4096);
    }

    #[test]
    fn dequant_matches_layout() {
        // коды 0..=15 по группам (группа g начинается с кода g)
        let codes: Vec<u8> = (0..128u8).map(|i| (i % 16) as u8).collect();
        let row = synth_row([2.0, 1.0, 0.5, 4.0], [-1.0, 0.0, 1.0, -2.0], codes.clone().try_into().unwrap());
        let v = dequant_row(&row);
        assert_eq!(v.len(), 128);
        assert_eq!(v[0], -1.0); // q=0
        assert_eq!(v[1], 1.0); // q=1 -> 2*1-1
        assert_eq!(v[15], 2.0 * 15.0 - 1.0); // последний код группы 0
        // группа 1: первый код = 32%16 = 0 -> 1.0*0 + 0.0
        assert_eq!(v[32], 0.0);
        // код 33 = 1 -> 1.0*1 + 0.0
        assert_eq!(v[33], 1.0);
    }

    #[test]
    fn sidecar_mmap_and_lru() {
        let path = tempfile("mmap.bin");
        // ручной sidecar: заголовок + 3 строки
        let h = Header {
            version: 1,
            row_bytes: 80,
            row_count: 3,
            src_row_offset: 0,
            src_region_bytes: 240,
            source: "synth".into(),
        };
        let mut buf = h.to_bytes().unwrap();
        let row = synth_row([1.0; 4], [0.5; 4], [7; 128]);
        for _ in 0..3 {
            buf.extend_from_slice(&row);
        }
        std::fs::write(&path, &buf).unwrap();
        let sc = Sidecar::open(&path).unwrap();
        assert_eq!(sc.header.row_count, 3);
        assert_eq!(sc.row(2).unwrap(), &row[..]);
        assert!(sc.row(3).is_err());

        let mut cache = RowCache::new(2);
        let a = cache.get(&sc, 0).unwrap();
        assert_eq!(a.len(), 128);
        assert_eq!(a[0], 7.5); // 1.0*7 + 0.5
        let _ = cache.get(&sc, 1).unwrap();
        let _ = cache.get(&sc, 2).unwrap(); // вытесняет 0
        assert_eq!(cache.len(), 2);
        assert!(cache.map.get(&0).is_none() || !cache.order.contains(&0));
        // invalidate после "pwrite"
        cache.invalidate(2);
        assert_eq!(cache.len(), 1);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn write_row_at_pwrite() {
        let path = tempfile("pwrite.bin");
        let h = Header {
            version: 1,
            row_bytes: 80,
            row_count: 2,
            src_row_offset: 0,
            src_region_bytes: 160,
            source: "synth".into(),
        };
        let mut buf = h.to_bytes().unwrap();
        buf.extend_from_slice(&synth_row([1.0; 4], [0.0; 4], [1; 128]));
        buf.extend_from_slice(&synth_row([1.0; 4], [0.0; 4], [2; 128]));
        std::fs::write(&path, &buf).unwrap();

        let new_row = synth_row([1.0; 4], [0.0; 4], [9; 128]);
        Sidecar::write_row_at(&path, 1, 80, 2, &new_row).unwrap();
        let sc = Sidecar::open(&path).unwrap();
        assert_eq!(sc.row(1).unwrap(), &new_row[..]);
        assert_eq!(dequant_row(sc.row(0).unwrap())[0], 1.0); // код 1, s=1, b=0
        std::fs::remove_file(&path).unwrap();
    }
}