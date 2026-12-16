//! Порт `LittleFluffyOwl_Context_Memory` — чистые решения slot/context-
//! аллокации из `treemem_LittleFluffyOwl_Qwen4Adpt.py` (SQLite/JSONL/FFI
//! остаются за границей, как и в оригинале).
//!
//! Замечание по точности: Ada `Float` — 64-битный на целевых платформах;
//! здесь f64. Все насыщающие клампы оригинала сохранены (в exercised-домене
//! они инертны, но дают явные границы).

///Ada `Slot_Address is mod 2**32`.
pub type SlotAddress = u32;

pub const DEFAULT_ACTIVE_CAP: usize = 128_000;
pub const SWAP_START: usize = 100_000;
pub const SWAP_END: usize = 128_000;
pub const MAX_SLOTS: usize = 64;
pub const SWAP_PER_INFERENCE: usize = 3;
pub const CHUNK_TOKENS: usize = 1_024;
pub const CHUNK_OVERLAP: usize = 256;
pub const RESERVED_PREFIX_TOKENS: usize = 1_024;
pub const MAX_WINDOWS: usize = 4_096;
pub const MAX_WORDS: usize = 128;
pub const MAX_WORD_LEN: usize = 64;
///Ada `Natural` на целевых платформах: 0 ..= 2^31−1.
pub const NATURAL_MAX: usize = i32::MAX as usize;
///Виртуальная ширина 2^64−1 (как Float-константа оригинала).
const VIRTUAL_WIDTH_F: f64 = 1.844_674_407_370_955_2e19;

///Slot_For: 32-битный digest всегда ниже виртуальной ширины — identity.
pub fn slot_for(digest: SlotAddress) -> SlotAddress {
    digest
}

///Active_Cap: override 0 → default 128k; кламп в [1, advertised].
pub fn active_cap(override_: usize, advertised: usize) -> usize {
    let requested = if override_ == 0 { DEFAULT_ACTIVE_CAP } else { override_ };
    let capped = requested.min(advertised);
    if capped == 0 { 1 } else { capped }
}

///Alternate_Law_Anchor: центр активного окна над виртуальным спэном.
///Порт 1:1 включая насыщающие клампы и краевые ветки.
pub fn alternate_law_anchor(virtual_tokens: i64, cap: usize, system_prefix: usize) -> usize {
    let vt = (virtual_tokens as f64).clamp(0.0, 1.0e19);
    let ln2 = 2.0f64.ln().clamp(0.5, 1.0e6);
    let ln_cap = (cap as f64).ln().clamp(0.5, 1.0e6);
    let ratio = (vt / cap as f64).max(1.0);
    let log_ratio = ratio.ln().clamp(-1.0e6, 1.0e6);
    let s = (log_ratio / ln2).clamp(-1.0e6, 1.0e6);
    let log_width = (VIRTUAL_WIDTH_F / cap as f64).max(1.0).ln().clamp(-1.0e6, 1.0e6);
    let s_max = (log_width / ln2).clamp(-1.0e6, 1.0e6);

    let s_b = s.clamp(-1.0e6, 1.0e6);
    let sm_b = s_max.clamp(-1.0e6, 1.0e6);
    let lc_b = ln_cap.max(0.5);
    let arg_max = 1.0 + (sm_b * ln2 / lc_b).clamp(-1.0e12, 1.0e12);
    let log_arg_max = if arg_max <= 0.0 {
        0.0
    } else {
        arg_max.ln().clamp(-1.0e6, 1.0e6)
    };
    let denom = if arg_max <= 0.0 { 1.0 } else { log_arg_max.max(0.5) };
    let arg = 1.0 + (s_b * ln2 / lc_b).clamp(-1.0e12, 1.0e12);
    let log_arg = if arg <= 0.0 {
        0.0
    } else {
        arg.ln().clamp(-1.0e6, 1.0e6)
    };
    let frac_raw = 0.5 * (1.0 - if arg <= 0.0 || denom <= 0.0 {
        0.0
    } else {
        log_arg / denom
    });
    let frac = frac_raw.clamp(0.0, 1.0);
    let half = cap as f64 / 2.0;
    let lo = system_prefix as f64 + half;
    let hi = vt - half;
    let center = if hi < lo {
        vt / 2.0
    } else {
        (frac * vt).clamp(lo, hi)
    };

    if virtual_tokens == cap as i64 {
        cap / 2
    } else if center <= 0.0 {
        0
    } else if center >= 2_000_000_000.0 {
        NATURAL_MAX
    } else {
        center as usize
    }
}

///Estimate_Tokens: chars/4 fallback до KV-аллокации.
pub fn estimate_tokens(chars: usize) -> usize {
    chars / 4
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

fn lower_char(c: char) -> char {
    c.to_ascii_lowercase()
}

///Извлечьdistinct-слова: ASCII-буквы/цифры, lower-case, min_len, ≤MAX_WORDS,
///слова длиннее MAX_WORD_LEN обрезаются на 64 символах (порт Insert_Word/
///Extract_Words 1:1).
fn extract_words(source: &str, min_len: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::with_capacity(MAX_WORD_LEN);
    for c in source.chars() {
        if is_word_char(c) {
            if cur.len() < MAX_WORD_LEN {
                cur.push(lower_char(c));
            }
        } else if !cur.is_empty() {
            if cur.len() >= min_len {
                if out.len() < MAX_WORDS && !out.contains(&cur) {
                    out.push(std::mem::take(&mut cur));
                }
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.len() >= min_len && out.len() < MAX_WORDS && !out.contains(&cur) {
        out.push(cur);
    }
    out
}

///Relevance: доля distinct-длинных (≥3) слов запроса, найденных в тексте.
///Счёт в [0, 1]. Пустой список слов запроса → 0.
pub fn relevance(text: &str, query: &str) -> f64 {
    let q = extract_words(query, 3);
    if q.is_empty() {
        return 0.0;
    }
    let t = extract_words(text, 3);
    let found = q.iter().filter(|w| t.contains(w)).count();
    (found as f64 / q.len() as f64).clamp(0.0, 1.0)
}

///Окно [first, last) (Ada `Window`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub first: usize,
    pub last: usize,
}

///Chunk_Windows: перекрывающиеся окна [Start, min(Start+Size, Total)) с
///шагом Size−Overlap; ≤MAX_WINDOWS; при Stop==Total — выход.
pub fn chunk_windows(total: usize, size: usize, overlap: usize) -> Vec<Window> {
    let mut out = Vec::new();
    if total == 0 {
        return out;
    }
    let mut start = 0usize;
    while start < total && out.len() < MAX_WINDOWS {
        let stop = (start + size).min(total);
        out.push(Window { first: start, last: stop });
        if stop == total {
            break;
        }
        start += size - overlap;
    }
    out
}

///Статистика слота (Ada `Slot_Stat`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SlotStat {
    pub last_used: usize,
    pub hits: usize,
}

///LRU_Victim: минимальный last_used, при равенстве — меньше hits.
///Возвращает 1-based позицию или 0 для пустого массива.
pub fn lru_victim(slots: &[SlotStat]) -> usize {
    let mut best = 0usize;
    let mut best_used = 0usize;
    let mut best_hits = 0usize;
    for (i, s) in slots.iter().enumerate() {
        if best == 0 || s.last_used < best_used || (s.last_used == best_used && s.hits < best_hits) {
            best = i + 1;
            best_used = s.last_used;
            best_hits = s.hits;
        }
    }
    best
}

///Reclaim_Count: сколько строк сверх лимита (0, если не превышает).
pub fn reclaim_count(count: usize, limit: usize) -> usize {
    count.saturating_sub(limit)
}

///Swap_Budget: остаток бюджета подкачки на инференс (≤SWAP_PER_INFERENCE).
pub fn swap_budget(chosen: usize) -> usize {
    SWAP_PER_INFERENCE.saturating_sub(chosen)
}

///Is_Duplicate: кандидат среди первых `count` адресов.
pub fn is_duplicate(seen: &[SlotAddress], count: usize, candidate: SlotAddress) -> bool {
    seen.iter().take(count).any(|&a| a == candidate)
}

///In_Swap_Window: тотал в [SWAP_START, SWAP_END].
pub fn in_swap_window(total_tokens: usize) -> bool {
    total_tokens >= SWAP_START && total_tokens <= SWAP_END
}

///Is_Protected: префикс или последний индекс.
pub fn is_protected(index: usize, prefix_end: usize, last_index: usize) -> bool {
    index < prefix_end || index == last_index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_and_cap() {
        assert_eq!(slot_for(0xDEAD_BEEF), 0xDEAD_BEEF);
        assert_eq!(active_cap(0, 200_000), DEFAULT_ACTIVE_CAP);
        assert_eq!(active_cap(50, 200_000), 50);
        assert_eq!(active_cap(500_000, 200_000), 200_000); // кламп сверху
        assert_eq!(active_cap(500_000, 0), 1); // кламп снизу
        assert_eq!(estimate_tokens(1023), 255);
        assert_eq!(estimate_tokens(3), 0);
    }

    #[test]
    fn anchor_edges_and_monotonic() {
        // краевая ветка: VT == Cap → Cap/2
        assert_eq!(alternate_law_anchor(128_000, 128_000, 0), 64_000);
        // больше VT → anchor растёт (монотонность в домене)
        let a1 = alternate_law_anchor(200_000, 128_000, 1_024);
        let a2 = alternate_law_anchor(400_000, 128_000, 1_024);
        assert!(a2 > a1, "{a1} vs {a2}");
        // внутри окна: anchor в [prefix+cap/2, VT-cap/2] или краевая ветка
        let a = alternate_law_anchor(130_000, 128_000, 1_024);
        assert!(a >= 1_024 + 64_000 || a == 64_000, "{a}");
        assert!(a <= 130_000 - 64_000, "{a}");
    }

    #[test]
    fn relevance_case_and_minlen() {
        // регистронезависимо, min_len=3, distinct
        let text = "The Cat and the Dog sat on the Mat";
        assert!((relevance(text, "the cat dog") - 1.0).abs() < 1e-9);
        // короткие слова (<3) игнорируются → пустой запрос → 0
        assert_eq!(relevance(text, "a an of"), 0.0);
        // "a the of": только "the" проходит min_len и оно найдено → 1.0
        assert!((relevance(text, "a the of") - 1.0).abs() < 1e-9);
        // частичное совпадение: 1 из 2
        let r = relevance("the cat sat", "cat dog");
        assert!((r - 0.5).abs() < 1e-9, "{r}");
        // не-ASCII-буквы не слово-символы (ASCII-only в оригинале)
        assert_eq!(relevance("привет мир", "прив"), 0.0);
    }

    #[test]
    fn chunk_windows_overlap_math() {
        // total=2500, size=1024, overlap=256 → шаг 768: [0,1024) [768,1792) [1536,2500)
        let w = chunk_windows(2500, 1024, 256);
        assert_eq!(w.len(), 3);
        assert_eq!(w[0], Window { first: 0, last: 1024 });
        assert_eq!(w[1], Window { first: 768, last: 1792 });
        assert_eq!(w[2], Window { first: 1536, last: 2500 });
        assert!(chunk_windows(0, 1024, 256).is_empty());
        // точное покрытие без хвоста
        let w2 = chunk_windows(1024, 1024, 256);
        assert_eq!(w2.len(), 1);
    }

    #[test]
    fn lru_and_budgets() {
        assert_eq!(lru_victim(&[]), 0);
        let slots = vec![
            SlotStat { last_used: 5, hits: 2 },
            SlotStat { last_used: 3, hits: 9 }, // минимальный last_used → жертва
            SlotStat { last_used: 3, hits: 1 }, // то же last_used, меньше hits → жертва
        ];
        assert_eq!(lru_victim(&slots), 3);
        assert_eq!(reclaim_count(10, 4), 6);
        assert_eq!(reclaim_count(3, 4), 0);
        assert_eq!(swap_budget(0), SWAP_PER_INFERENCE);
        assert_eq!(swap_budget(2), 1);
        assert_eq!(swap_budget(5), 0);
        assert!(is_duplicate(&[7, 8, 9], 2, 8));
        assert!(!is_duplicate(&[7, 8, 9], 2, 9)); // 9 за пределами count
        assert!(!is_duplicate(&[7, 8, 9], 2, 10));
        assert!(in_swap_window(SWAP_START));
        assert!(in_swap_window(SWAP_END));
        assert!(!in_swap_window(SWAP_END + 1));
        assert!(!in_swap_window(SWAP_START - 1));
        assert!(is_protected(0, 100, 999));
        assert!(is_protected(999, 100, 999));
        assert!(!is_protected(500, 100, 999));
    }
}