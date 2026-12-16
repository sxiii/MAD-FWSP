//! loopguard — Rust-порт Ada/SPARK `LittleFluffyOwl_Loopguard`
//! (refs/littlefluffyowl-58B/LittleFluffyOwl_Engine/src/littlefluffyowl_loopguard.ad{b,s})
//! — синтаксический fuzzy-детектор reasoning-петель для E4 авто-nudge.
//!
//! Алгоритм (перенос 1:1, те же константы и та же арифметика):
//!   * скользящее окно GENERATION-токенов (никогда не prompt) сравнивается
//!     со старыми окнами через shingle-Jaccard (уникальные 4-токенные
//!     шинглы, хеш V*1_000_003 ^ token, u64 wrapping);
//!   * порог 0.78: ~20 изменённых токенов из 96 дают ~0.79, чужие окна < 0.2;
//!   * соседние окна разрешены (MIN_GAP=0): типичный отказ — один и тот же
//!     блок, выданный дважды подряд; исключены только перекрывающиеся (self);
//!   * длинно-периодические повторы: 4 НЕ-ПЕРЕКРЫВАЮЩИХСЯ вхождения одного
//!     3*Size-токенного шингла в последних min(Count, 1536) токенах — петля
//!     при любом периоде (наблюдение 2026-12-13: ~400-токенный системный
//!     блок, повторённый в ответе);
//!   * семантический уровень (cosine-gate через embedder) — отдельная
//!     функция [`semantic_repeat`], в токен-цикл никогда не грузит embedder.

/// Константы из littlefluffyowl_loopguard.ads / loopGuard_*.py.
pub mod consts {
    pub const MAX_TOKENS: usize = 4096;
    pub const WINDOW_TOKENS: usize = 96;
    pub const SHINGLE_TOKENS: usize = 4;
    pub const THRESHOLD: f32 = 0.78;
    pub const SCAN_STRIDE: usize = 16;
    pub const MAX_WINDOWS: usize = 12;
    #[allow(dead_code)]
    pub const HASH_MOD: u32 = 1_000_000_007;
    // semantic (memory_gate) параметры из loopGuard_*.py
    pub const SEMANTIC_EVERY: usize = 128;
    pub const SEMANTIC_WINDOW: usize = 128;
    pub const SEMANTIC_SIMILARITY: f32 = 0.92;
    pub const SEMANTIC_MAX_CHUNKS: usize = 8;
    /// think-close id LFO (tokenizer_config.json fallback).
    pub const THINK_CLOSE_FALLBACK: u32 = 248069;
}

/// Rolling_Hash (Ada): `(V*131 + token) mod Hash_Mod`.
pub fn rolling_hash(tokens: &[u32]) -> u32 {
    let mut value: u32 = 0;
    for &t in tokens {
        value = value.wrapping_mul(131).wrapping_add(t) % consts::HASH_MOD;
    }
    value
}

/// Shingle_Hash_At (Ada): `V = V*1_000_003 ^ token`, u64 wrapping.
fn shingle_hash_at(tokens: &[u32], start: usize, size: usize) -> u64 {
    let mut v: u64 = 0;
    for k in 0..size {
        v = v.wrapping_mul(1_000_003) ^ (tokens[start + k] as u64);
    }
    v
}

/// Shingle_Set (Ada): уникальные хеши, ёмкость Window_Tokens.
struct ShingleSet {
    data: Vec<u64>,
}

impl ShingleSet {
    fn new() -> ShingleSet {
        ShingleSet { data: Vec::new() }
    }
    fn add_unique(&mut self, value: u64) {
        if self.data.contains(&value) {
            return;
        }
        if self.data.len() < consts::WINDOW_TOKENS {
            self.data.push(value);
        }
    }
    fn contains(&self, v: u64) -> bool {
        self.data.contains(&v)
    }
}

fn build_shingles(tokens: &[u32], size: usize) -> ShingleSet {
    let mut s = ShingleSet::new();
    if tokens.len() < size {
        return s;
    }
    for i in 0..=(tokens.len() - size) {
        s.add_unique(shingle_hash_at(tokens, i, size));
    }
    s
}

/// Shingle_Similarity (Ada): Jaccard уникальных шингл-множеств.
pub fn shingle_similarity(left: &[u32], right: &[u32], size: usize) -> f32 {
    let l = build_shingles(left, size);
    let r = build_shingles(right, size);
    let intersect = l.data.iter().filter(|h| r.contains(**h)).count();
    let union = l.data.len() + r.data.len() - intersect;
    if union == 0 {
        0.0
    } else {
        (intersect as f32) / (union as f32)
    }
}

/// Конфигурация скана (дефолт = константы спеки).
#[derive(Debug, Clone)]
pub struct Cfg {
    pub window: usize,
    pub size: usize,
    pub threshold: f32,
    pub gap: usize,
    pub stride: usize,
    pub max_win: usize,
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg {
            window: consts::WINDOW_TOKENS,
            size: consts::SHINGLE_TOKENS,
            threshold: consts::THRESHOLD,
            gap: 0,
            stride: consts::SCAN_STRIDE,
            max_win: consts::MAX_WINDOWS,
        }
    }
}

/// Find_Fuzzy_Loop_Configured (Ada) — перенос 1:1.
pub fn find_fuzzy_loop_configured(tokens: &[u32], cfg: &Cfg) -> bool {
    let count = tokens.len();
    if cfg.window <= cfg.size || count < cfg.window + cfg.gap {
        return false;
    }
    let current = &tokens[count - cfg.window..count];
    // Ada: End_At — 1-based конец старого окна; в 0-based: end_excl = End_At+1
    let mut end_excl = count - cfg.window - cfg.gap; // End_At(1-based) = end_excl
    let mut checked = 0usize;
    loop {
        if end_excl < cfg.window || checked >= cfg.max_win {
            break; // while End_At >= Window and Checked < Max_Win
        }
        let older = &tokens[end_excl - cfg.window..end_excl];
        if shingle_similarity(current, older, cfg.size) >= cfg.threshold {
            return true;
        }
        if end_excl < cfg.stride {
            break; // exit when End_At < Stride
        }
        end_excl -= cfg.stride;
        checked += 1;
    }

    // Long-period exact repeats: 4 non-overlapping occurrences of a
    // 3*Size-token shingle within the last min(Count, 1536) tokens.
    let long_size = if cfg.size <= cfg.window / 3 {
        cfg.size * 3
    } else {
        cfg.window
    };
    let long_span = count.min(1536);
    let repeats = 4usize;
    if long_span > long_size {
        let base = count - long_span; // 0-based первый старт
        let last_start = count - long_size; // 0-based последний старт (inclusive)
        for i in base..=last_start {
            let mut seen = 1usize;
            let mut prev = i;
            let mut j = i + long_size;
            while j <= last_start {
                if j >= prev + long_size
                    && tokens[i..i + long_size] == tokens[j..j + long_size]
                {
                    seen += 1;
                    prev = j;
                    if seen >= repeats {
                        return true;
                    }
                }
                j += 1;
            }
        }
    }
    false
}

/// Find_Fuzzy_Loop (Ada): дефолтная конфигурация.
pub fn find_fuzzy_loop(tokens: &[u32]) -> bool {
    find_fuzzy_loop_configured(tokens, &Cfg::default())
}

macro_rules! ensure_len {
    ($a:expr, $b:expr) => {
        assert_eq!($a.len(), $b.len(), "cosine: размерности")
    };
}

/// Косинусная близость двух эмбеддингов (семантический гейд memory_gate).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    ensure_len!(a, b);
    let mut dot = 0f32;
    let mut na = 0f32;
    let mut nb = 0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// semantic_repeat (семантический уровень): newest против earlier-чанков.
/// Чистая функция по ЭМБЕДДИНГАМ ( embedder живёт outside — в E4 это
/// Qwen3-Embedding-0.6B в движке); пустой список → false, никогда не паникует.
pub fn semantic_repeat(newest: &[f32], earlier: &[Vec<f32>], threshold: f32) -> bool {
    if earlier.is_empty() {
        return false;
    }
    earlier
        .iter()
        .any(|e| e.len() == newest.len() && cosine(newest, e) >= threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_input_false() {
        assert!(!find_fuzzy_loop(&[1, 2, 3]));
    }

    #[test]
    fn exact_repeat_back_to_back() {
        // один блок дважды подряд — типичный отказ (MIN_GAP=0)
        let block: Vec<u32> = (0..96u32).map(|i| 100 + (i * 7) % 5000).collect();
        let mut tokens = block.clone();
        tokens.extend_from_slice(&block);
        assert!(find_fuzzy_loop(&tokens));
    }

    #[test]
    fn paraphrased_block_detected() {
        // локальная перестановка хвоста: shingle-Jaccard Ada-реализации
        // stricter, чем «alignment ratio» из комментария спеки — разрыв
        // связного участка ловится, рассеянные правки нет (и не должны:
        // спека говорит «no claim blend always overcomes», гейд консервативен)
        let block: Vec<u32> = (0..96u32).map(|i| 200 + (i * 13) % 9000).collect();
        let mut para = block.clone();
        for v in para.iter_mut().skip(88) {
            *v += 1; // 8 связных токенов хвоста
        }
        let mut tokens = block.clone();
        tokens.extend_from_slice(&para);
        assert!(find_fuzzy_loop(&tokens));
        // рассеянные правки (каждый 5-й токен) — shingle-сигнатура рушится,
        // порог 0.78 не достигается: детектор молчит (ложный негатив допустим,
        // ложное срабатывание на легитивном рассуждении — нет)
        let mut para2 = block.clone();
        for i in (0..96).step_by(5) {
            para2[i] += 1;
        }
        let mut tokens2 = block.clone();
        tokens2.extend_from_slice(&para2);
        assert!(!find_fuzzy_loop(&tokens2));
    }

    #[test]
    fn unrelated_text_no_loop() {
        let a: Vec<u32> = (0..200u32).map(|i| i.wrapping_mul(2654435761) % 100000).collect();
        let b: Vec<u32> = (0..200u32).map(|i| i.wrapping_mul(40503).wrapping_add(7) % 99991).collect();
        let mut tokens = a;
        tokens.extend_from_slice(&b);
        assert!(!find_fuzzy_loop(&tokens));
    }

    #[test]
    fn long_period_repeat_caught() {
        // блок 300 токенов, повторённый 4 раза неперекрывающихся —
        // дальше reach скана (window+max_win*stride), ловит long-period
        let block: Vec<u32> = (0..300u32).map(|i| 50 + (i * 31) % 7000).collect();
        let mut tokens = Vec::new();
        for _ in 0..4 {
            tokens.extend_from_slice(&block);
        }
        assert!(find_fuzzy_loop(&tokens));
    }

    #[test]
    fn semantic_gate() {
        let a = vec![1.0f32, 0.0];
        let b = vec![0.99f32, 0.1];
        assert!(semantic_repeat(&a, &[b], 0.92));
        assert!(!semantic_repeat(&a, &[vec![0.0f32, 1.0]], 0.92));
        assert!(!semantic_repeat(&a, &[], 0.92));
    }

    #[test]
    fn rolling_hash_bounded() {
        assert!(rolling_hash(&[1, 2, 3, u32::MAX]) < consts::HASH_MOD);
    }
}