//! Отображение строк PLE-таблицы: какие строки движок собирает (gather)
//! для данного контекста токенов.
//!
//! Дословный порт `vendor/MAD-Engine/crates/model/src/ple.rs`
//! (`mixes`/`group_rows`/`rows`): контекст c0 = токен, c1/c2 = два
//! предыдущих токена (начало последовательности или `ple.eos_token_id`
//! обрезает окно — сл и все более старые читаются как EOS);
//! bigram = c0·m0 ^ c1·m1 (головы 0..7), trigram = bigram ^ c2·m2
//! (головы 8..15); row[h] = mixed % ple_head_vocab[h] + ple_head_offsets[h]
//! (u64 wrapping-умножение, остаток от non-negative).
//!
//! Зачем: легаси-путь `ple-turn` брал номер строки = id токена, но таблица
//! — хеш n-gram-контекстов (160 млн строк), и такие строки с токеном не
//! связаны: nudge попадал мимо строк, которые декодер реально собирает
//! (демо 2026-12-17: 14 ops → побайтово идентичный вывод). `--model <gguf>`
//! в `ple-turn` включает это отображение.
use anyhow::{Context, Result};
use std::path::Path;

pub const N_HEADS: usize = 16;
const GROUP: usize = N_HEADS / 2;

#[derive(Debug, Clone)]
pub struct PleCfg {
    pub eos: u32,
    pub multipliers: [u64; 3],
    pub head_offsets: [u64; 16],
    pub head_vocab: [u64; 16],
}

fn ints(m: &gguf::Model, k: &str) -> Result<Vec<u64>> {
    m.kv(k)
        .and_then(|v| v.as_array())
        .with_context(|| format!("GGUF: нет массива {k}"))?
        .iter()
        .map(|v| v.as_u64().with_context(|| format!("{k}: не целое")))
        .collect()
}

impl PleCfg {
    /// PLE-конфиг из GGUF модели — те же ключи, что читает движок
    /// (`model::Config::from_gguf`: префикс `qwen4exp.`):
    /// `qwen4exp.ple.eos_token_id`,
    /// `qwen4exp.ple.layer_multipliers` (3), `qwen4exp.ple.head_offsets`
    /// (16), `qwen4exp.ple.head_vocab_sizes` (16).
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let m = gguf::Model::open(path).with_context(|| format!("gguf {:?}", path))?;
        let mult = ints(&m, "qwen4exp.ple.layer_multipliers")?;
        let offs = ints(&m, "qwen4exp.ple.head_offsets")?;
        let voc = ints(&m, "qwen4exp.ple.head_vocab_sizes")?;
        anyhow::ensure!(mult.len() == 3, "layer_multipliers: нужно 3, получено {}", mult.len());
        anyhow::ensure!(
            offs.len() == N_HEADS && voc.len() == N_HEADS,
            "head_offsets/head_vocab_sizes: нужно по {N_HEADS}"
        );
        let eos = m
            .kv("qwen4exp.ple.eos_token_id")
            .and_then(|v| v.as_u64())
            .context("GGUF: нет qwen4exp.ple.eos_token_id")?;
        Ok(PleCfg {
            eos: eos as u32,
            multipliers: [mult[0], mult[1], mult[2]],
            head_offsets: offs[..N_HEADS].try_into().unwrap(),
            head_vocab: voc[..N_HEADS].try_into().unwrap(),
        })
    }
}

/// Индексы строк таблицы для одной позиции. `prev[0]` = токен на p-1,
/// `prev[1]` = на p-2; `None` = до начала последовательности.
/// Дословный порт `model::ple::rows`.
pub fn rows(cfg: &PleCfg, tok: u32, prev: [Option<u32>; 2]) -> [u64; N_HEADS] {
    let eos = cfg.eos as u64;
    let mut ctx = [tok as u64, 0, 0];
    let mut cut = false;
    for s in 1..3 {
        let t = if cut { None } else { prev[s - 1] };
        cut = cut || t.is_none() || t == Some(cfg.eos);
        ctx[s] = if cut { eos } else { t.unwrap() as u64 };
    }
    let m = &cfg.multipliers;
    let bigram = ctx[0].wrapping_mul(m[0]) ^ ctx[1].wrapping_mul(m[1]);
    let mut out = [0u64; N_HEADS];
    for (group, mixed) in [bigram, bigram ^ ctx[2].wrapping_mul(m[2])].into_iter().enumerate() {
        for i in 0..GROUP {
            let h = GROUP * group + i;
            out[h] = mixed % cfg.head_vocab[h] + cfg.head_offsets[h];
        }
    }
    out
}

/// Строки для всех позиций последовательности, начинающейся с начала
/// sequence. Порт `model::ple::rows_for_sequence`.
pub fn rows_for_sequence(cfg: &PleCfg, toks: &[u32]) -> Vec<[u64; N_HEADS]> {
    (0..toks.len())
        .map(|p| {
            let prev = [
                p.checked_sub(1).map(|i| toks[i]),
                p.checked_sub(2).map(|i| toks[i]),
            ];
            rows(cfg, toks[p], prev)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_cfg() -> PleCfg {
        PleCfg {
            eos: 248044,
            multipliers: [
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
            ],
            head_offsets: (0..16).map(|h| h as u64 * 1_000_000).collect::<Vec<_>>()[..]
                .try_into()
                .unwrap(),
            head_vocab: (0..16).map(|h| 500_000 + h as u64).collect::<Vec<_>>()[..]
                .try_into()
                .unwrap(),
        }
    }

    #[test]
    fn deterministic_and_in_range() {
        let cfg = fake_cfg();
        let a = rows(&cfg, 42, [Some(7), Some(3)]);
        let b = rows(&cfg, 42, [Some(7), Some(3)]);
        assert_eq!(a, b, "детерминизм");
        for h in 0..N_HEADS {
            assert!(a[h] >= cfg.head_offsets[h]);
            assert!(a[h] < cfg.head_offsets[h] + cfg.head_vocab[h], "голова {h} вне диапазона");
        }
    }

    #[test]
    fn bigram_heads_ignore_trigram_context() {
        // prev[1] влияет только на trigram-головы (8..15); bigram (0..7) — нет
        let cfg = fake_cfg();
        let a = rows(&cfg, 42, [Some(7), Some(3)]);
        let b = rows(&cfg, 42, [Some(7), Some(999)]);
        assert_eq!(a[..GROUP], b[..GROUP], "bigram-головы должны совпадать");
        assert_ne!(a[GROUP..], b[GROUP..], "trigram-головы должны отличаться");
    }

    #[test]
    fn eos_cuts_the_window() {
        // prev содержит EOS → все старые слоты читаются как EOS:
        // rows(tok, [EOS, x]) == rows(tok, [EOS, None]) == rows(tok, [EOS, EOS])
        let cfg = fake_cfg();
        let e = Some(cfg.eos);
        assert_eq!(rows(&cfg, 42, [e, Some(5)]), rows(&cfg, 42, [e, None]));
        assert_eq!(rows(&cfg, 42, [e, None]), rows(&cfg, 42, [e, e]));
        // а seq-start (None без EOS) тоже обрезает
        assert_eq!(rows(&cfg, 42, [None, None]), rows(&cfg, 42, [None, Some(1)]));
    }

    #[test]
    fn real_gguf_config() {
        // Интеграционный: настоящий GGUF LFO-58B (пропуск, если файла нет).
        let path = std::env::var("LFO_GGUF").unwrap_or_else(|_| {
            format!("{}/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf", std::env::var("HOME").unwrap())
        });
        if !Path::new(&path).exists() {
            eprintln!("пропуск: нет {path}");
            return;
        }
        let cfg = PleCfg::from_gguf(Path::new(&path)).expect("PLE-конфиг из GGUF");
        assert_eq!(cfg.eos, 248044, "ple.eos_token_id");
        // строки должны попадать в таблицу 160 003 584 × 80 B
        const ROW_COUNT: u64 = 160_003_584;
        let seq = [1, 2, 3, 248044, 42, 7];
        for pos in rows_for_sequence(&cfg, &seq) {
            for r in pos {
                assert!(r < ROW_COUNT, "строка {r} вне таблицы");
            }
        }
    }
}