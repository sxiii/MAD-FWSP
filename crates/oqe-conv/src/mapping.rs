//! mapping — карта LFO(HF/safetensors) → MAD-Engine(GGUF qwen4exp).
//!
//! Полная таблица и обоснования: docs/TENSOR_MAPPING.md.
//! Модуль порождает **план конверсии**: для каждого целевого GGUF-тензора —
//! источник(и) в LFO, преобразование (transpose / fuse / de-fuse), квант-спек.

use serde_json::{json, Value};

/// Преобразование источника → цели.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transform {
    /// 1:1 (rename; при необходимости транспонирование матрицы).
    Direct { transpose: bool },
    /// -exp(x) по каждому элементу (A_log → ssm_a: ядро MAD-Engine считает
    /// decay = exp(softplus(α + dt_bias)·ssm_a), референс — exp(-exp(A_log)·softplus(α+dt_bias)),
    /// значит в GGUF должно лежать -exp(A_log); сырой A_log взрывает decay в e^15).
    NegExp,
    /// RMS-gamma: bf16 → f32 и +1.0 по каждому элементу. Все HF-нормы LFO
    /// (hc_norm, q/k_norm, ple_norm_*, indexer layernorm, nextn enorm/hnorm)
    /// zero-centred: HF-форвард считает x·(1+w), ядро MAD-Engine умножает на
    /// gamma напрямую → в GGUF должно лежать w+1. ЕДИНСТВЕННОЕ исключение —
    /// linear_attn.norm.weight (= ssm_norm): он NOT zero-centred (≈1.0) и
    /// копируется как есть. Референс: conversion/qwen.py Qwen3Next modify_tensors
    /// ("norm.weight + 1, кроме linear_attn.norm") + gemma-центрированные
    /// ple/indexer-нормы в conversion/qwen4exp.py; MAD-Engine
    /// research/01-model-spec.md §2.6.
    Norm,
    /// Конкатенация N источников по строкам (в перечисленном порядке).
    FuseRows { sources: Vec<String> },
    /// Разрез одного источника по строкам на N целей.
    Defuse { source: String, parts: Vec<(String, usize)> },
}

/// Одна запись плана конверсии.
#[derive(Debug, Clone)]
pub struct PlanEntry {
    /// Целевое имя в GGUF.
    pub target: String,
    /// Источники в LFO (HF-имена в safetensors).
    pub sources: Vec<String>,
    pub transform: Transform,
    /// Квант-требуемая информация: "aq2" | "aq4" | "aq8" | "bf16" | "f32" | "sidecar".
    pub quant: &'static str,
    /// Целевые dims в GGUF-порядке (dims[0] — внутреннее).
    pub dims: Vec<usize>,
}

const N_LAYERS: usize = 40;
const HF_PREFIX: &str = "language_model.model.layers";

/// Генерация полного плана для тронка (40 слоёв), MTP, глобальных тензоров.
///
/// `is_full_attention(i)`: full-attn каждые 4 слоя (3, 7, …, 39); layer_types
/// из config.json: 3×linear + 1×full.
pub fn is_full_attention(i: usize) -> bool {
    i % 4 == 3
}

fn hf_layer(i: usize, suffix: &str) -> String {
    format!("{HF_PREFIX}.{i}.{suffix}")
}

/// План для одного слоя (i < 40) → blk.{i}.*
pub fn plan_layer(i: usize) -> Vec<PlanEntry> {
    let full = is_full_attention(i);
    let mut out = Vec::new();
    let gdn = !full;

    // --- MoE ---
    for (role, target, _k_words, n, k) in [
        ("gate", "ffn_gate_exps", 128usize, 512usize, 2048usize),
        ("up", "ffn_up_exps", 128, 512, 2048),
        ("down", "ffn_down_exps", 32, 2048, 512),
    ] {
        out.push(PlanEntry {
            target: format!("blk.{i}.{target}.weight"),
            sources: vec![hf_layer(i, &format!("mlp.switch_mlp.{role}_proj.weight"))],
            // LFO [e, n, k_words] → GGUF [k, n, e]
            transform: Transform::Direct { transpose: true },
            quant: "aq2",
            dims: vec![k, n, 256],
        });
    }
    for (role, target) in [
        ("gate", "ffn_gate_shexp"),
        ("up", "ffn_up_shexp"),
        ("down", "ffn_down_shexp"),
    ] {
        let (n, k) = if role == "down" { (2048, 512) } else { (512, 2048) };
        out.push(PlanEntry {
            target: format!("blk.{i}.{target}.weight"),
            sources: vec![hf_layer(i, &format!("mlp.shared_expert.{role}_proj.weight"))],
            transform: Transform::Direct { transpose: true },
            quant: "aq8",
            dims: vec![k, n],
        });
    }
    out.push(PlanEntry {
        target: format!("blk.{i}.ffn_gate_inp_shexp.weight"),
        sources: vec![hf_layer(i, "mlp.shared_expert_gate.weight")],
        transform: Transform::Direct { transpose: false },
        quant: "aq8",
        dims: vec![2048],
    });
    out.push(PlanEntry {
        target: format!("blk.{i}.ffn_gate_inp.weight"),
        sources: vec![hf_layer(i, "mlp.gate.weight")],
        transform: Transform::Direct { transpose: true },
        quant: "f32",
        dims: vec![2048, 256],
    });

    // --- GDN (linear attention) ---
    if gdn {
        out.push(PlanEntry {
            target: format!("blk.{i}.attn_qkv_gate.weight"),
            sources: vec![
                hf_layer(i, "linear_attn.in_proj_qkv.weight"),
                hf_layer(i, "linear_attn.in_proj_z.weight"),
            ],
            transform: Transform::FuseRows { sources: vec![] }, // порядок в sources
            quant: "aq8",
            dims: vec![2048, 12288],
        });
        // Порядок СТРОГО [b | a]: ядро читает ba[0..31] = beta-logits,
        // ba[32..63] = вход затвора (g = -exp(A_log)·softplus(a + dt_bias)).
        // in_proj_b → beta = sigmoid(b), in_proj_a → затвор (референс
        // transformers modular_qwen3_next:566-568; MAD research/04 §194-197;
        // conversion/qwen.py _SHARED_INPUT_MERGES: SSM_BETA_ALPHA=(SSM_BETA,SSM_ALPHA)).
        // Прежний порядок [a|b] переставлял beta↔alpha: beta≡0.5, decay≈e^-238≈0 —
        // состояние GDN обнулялось каждый токен (root cause #3 gibberish в ktrace22).
        out.push(PlanEntry {
            target: format!("blk.{i}.ssm_beta_alpha.weight"),
            sources: vec![
                hf_layer(i, "linear_attn.in_proj_b.weight"),
                hf_layer(i, "linear_attn.in_proj_a.weight"),
            ],
            transform: Transform::FuseRows { sources: vec![] },
            quant: "aq8",
            dims: vec![2048, 64],
        });
        // ssm_a — отдельной записью: трансформ -exp(A_log) (см. Transform::NegExp)
        out.push(PlanEntry {
            target: format!("blk.{i}.ssm_a"),
            sources: vec![hf_layer(i, "linear_attn.A_log")],
            transform: Transform::NegExp,
            quant: "f32",
            dims: vec![32usize],
        });
        for (target, suffix, quant, dims) in [
            ("ssm_conv1d.weight", "linear_attn.conv1d.weight", "f32", vec![4, 8192]),
            ("ssm_dt.bias", "linear_attn.dt_bias", "f32", vec![32]),
            ("ssm_norm.weight", "linear_attn.norm.weight", "f32", vec![128]),
            ("ssm_out.weight", "linear_attn.out_proj.weight", "aq8", vec![4096, 2048]),
        ] {
            out.push(PlanEntry {
                target: format!("blk.{i}.{target}"),
                sources: vec![hf_layer(i, suffix)],
                transform: Transform::Direct { transpose: target == "ssm_out" },
                quant,
                dims,
            });
        }
    } else {
        // --- Full attention ---
        for (target, suffix, dims) in [
            ("attn_q", "self_attn.q_proj.weight", vec![2048, 8192]),
            ("attn_k", "self_attn.k_proj.weight", vec![2048, 512]),
            ("attn_v", "self_attn.v_proj.weight", vec![2048, 512]),
            ("attn_output", "self_attn.o_proj.weight", vec![4096, 2048]),
        ] {
            out.push(PlanEntry {
                target: format!("blk.{i}.{target}.weight"),
                sources: vec![hf_layer(i, suffix)],
                transform: Transform::Direct { transpose: true },
                quant: "aq8",
                dims,
            });
        }
        for (target, suffix) in [
            ("attn_q_norm", "self_attn.q_norm.weight"),
            ("attn_k_norm", "self_attn.k_norm.weight"),
        ] {
            out.push(PlanEntry {
                target: format!("blk.{i}.{target}.weight"),
                sources: vec![hf_layer(i, suffix)],
                // +1.0: zero-centred gamma (Transform::Norm)
                transform: Transform::Norm,
                quant: "f32",
                dims: vec![256],
            });
        }
        // indexer: de-fuse index_qk_proj [640] → q [512] + k [128]
        let src = hf_layer(i, "self_attn.indexer.index_qk_proj.weight");
        out.push(PlanEntry {
            target: format!("blk.{i}.indexer.q_proj.weight"),
            sources: vec![src.clone()],
            transform: Transform::Defuse {
                source: src.clone(),
                parts: vec![("q".into(), 512)],
            },
            quant: "aq8",
            dims: vec![2048, 512],
        });
        out.push(PlanEntry {
            target: format!("blk.{i}.indexer.k_proj.weight"),
            sources: vec![src],
            transform: Transform::Defuse {
                source: String::new(),
                parts: vec![("k".into(), 128)],
            },
            quant: "aq8",
            dims: vec![2048, 128],
        });
        for (target, suffix) in [
            ("indexer.q_norm", "self_attn.indexer.q_layernorm.weight"),
            ("indexer.k_norm", "self_attn.indexer.k_layernorm.weight"),
        ] {
            out.push(PlanEntry {
                target: format!("blk.{i}.{target}.weight"),
                sources: vec![hf_layer(i, suffix)],
                // gemma-zero-centred → +1.0 (Transform::Norm)
                transform: Transform::Norm,
                quant: "f32",
                dims: vec![128],
            });
        }
    }

    // --- Hyper-connections (attn + ffn) ---
    for which in ["attn", "ffn"] {
        // HF-имя: attn_hyper_connection / mlp_hyper_connection (не ffn_!)
        let hf_which = if which == "ffn" { "mlp" } else { "attn" };
        let p = format!("{hf_which}_hyper_connection");
        out.push(PlanEntry {
            target: format!("blk.{i}.hc_{which}_up.weight"),
            sources: vec![hf_layer(i, &format!("{p}.input_mix_weight_up.weight"))],
            transform: Transform::Direct { transpose: true },
            quant: "aq8",
            dims: vec![256, 8192],
        });
        out.push(PlanEntry {
            target: format!("blk.{i}.hc_{which}_down_inject.weight"),
            sources: vec![
                hf_layer(i, &format!("{p}.input_mix_weight_down.weight")),
                hf_layer(i, &format!("{p}.block_inject_weight.weight")),
            ],
            transform: Transform::FuseRows { sources: vec![] },
            quant: "aq8",
            dims: vec![8192, 260],
        });
        out.push(PlanEntry {
            target: format!("blk.{i}.hc_{which}_norm.weight"),
            sources: vec![hf_layer(i, &format!("{p}.hc_norm.weight"))],
            // hc_norm zero-centred (среднее ≈ -0.06…-0.39) → +1.0 (Transform::Norm)
            transform: Transform::Norm,
            quant: "f32",
            dims: vec![8192],
        });
    }

    // --- PLE (layer 1) ---
    if i == 1 {
        for (target, suffix, dims, transpose) in [
            ("ple_key", "ple.key_proj.weight", vec![2048, 8192], true),
            ("ple_value", "ple.value_proj.weight", vec![2048, 2048], true),
        ] {
            out.push(PlanEntry {
                target: format!("blk.{i}.{target}.weight"),
                sources: vec![hf_layer(1, suffix)],
                transform: Transform::Direct { transpose },
                quant: "aq8",
                dims,
            });
        }
        for (target, suffix) in [
            ("ple_norm_key", "ple.norm_key.weight"),
            ("ple_norm_query", "ple.norm_query.weight"),
            ("ple_norm_conv", "ple.norm_conv.weight"),
        ] {
            out.push(PlanEntry {
                target: format!("blk.{i}.{target}.weight"),
                sources: vec![hf_layer(1, suffix)],
                // gemma-zero-centred → +1.0 (Transform::Norm)
                transform: Transform::Norm,
                quant: "f32",
                dims: vec![8192],
            });
        }
        out.push(PlanEntry {
            target: format!("blk.{i}.ple_conv1d.weight"),
            sources: vec![hf_layer(1, "ple.conv1d.weight")],
            transform: Transform::Direct { transpose: true },
            // Движок требует F16 [4, 8192] (assert в PleW::from_weights).
            quant: "f16",
            dims: vec![4, 8192],
        });
    }

    out
}

/// План MTP: `mtp.*` → `blk.40.*` (тронк-блок) + `blk.40.nextn.*`.
/// Квант-метки информационны; точные спеки берутся из config при конверсии
/// (MTP: switch 4/64, attn 4/64, shared 8/128, hc — defaults).
pub fn plan_mtp() -> Vec<PlanEntry> {
    let m = |suffix: &str| format!("mtp.layers.0.{suffix}");
    let mut out = Vec::new();

    // full attention (MTP-блок — full_attention по config mtp.layer_types)
    for (target, suffix, dims) in [
        ("attn_q", "self_attn.q_proj.weight", vec![2048, 8192]),
        ("attn_k", "self_attn.k_proj.weight", vec![2048, 512]),
        ("attn_v", "self_attn.v_proj.weight", vec![2048, 512]),
        ("attn_output", "self_attn.o_proj.weight", vec![4096, 2048]),
    ] {
        out.push(PlanEntry {
            target: format!("blk.40.{target}.weight"),
            sources: vec![m(suffix)],
            transform: Transform::Direct { transpose: true },
            quant: "aq4",
            dims,
        });
    }
    for (target, suffix) in [
        ("attn_q_norm", "self_attn.q_norm.weight"),
        ("attn_k_norm", "self_attn.k_norm.weight"),
    ] {
        out.push(PlanEntry {
            target: format!("blk.40.{target}.weight"),
            sources: vec![m(suffix)],
            transform: Transform::Norm,
            quant: "f32",
            dims: vec![256],
        });
    }
    // indexer de-fuse
    let src = m("self_attn.indexer.index_qk_proj.weight");
    for (target, rows, dims) in [
        ("indexer.q_proj.weight", 512usize, vec![2048, 512]),
        ("indexer.k_proj.weight", 128, vec![2048, 128]),
    ] {
        out.push(PlanEntry {
            target: format!("blk.40.{target}"),
            sources: vec![src.clone()],
            transform: Transform::Defuse { source: src.clone(), parts: vec![("p".into(), rows)] },
            quant: "aq4",
            dims,
        });
    }
    for (target, suffix) in [
        ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"),
        ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"),
    ] {
        out.push(PlanEntry {
            target: format!("blk.40.{target}"),
            sources: vec![m(suffix)],
            transform: Transform::Norm,
            quant: "f32",
            dims: vec![128],
        });
    }

    // MoE
    for (role, target, k, n) in [
        ("gate", "ffn_gate_exps", 2048usize, 512usize),
        ("up", "ffn_up_exps", 2048, 512),
        ("down", "ffn_down_exps", 512, 2048),
    ] {
        out.push(PlanEntry {
            target: format!("blk.40.{target}.weight"),
            sources: vec![m(&format!("mlp.switch_mlp.{role}_proj.weight"))],
            transform: Transform::Direct { transpose: true },
            quant: "aq4",
            dims: vec![k, n, 256],
        });
    }
    for (role, target) in [("gate", "ffn_gate_shexp"), ("up", "ffn_up_shexp"), ("down", "ffn_down_shexp")] {
        let (n, k) = if role == "down" { (2048, 512) } else { (512, 2048) };
        out.push(PlanEntry {
            target: format!("blk.40.{target}.weight"),
            sources: vec![m(&format!("mlp.shared_expert.{role}_proj.weight"))],
            transform: Transform::Direct { transpose: true },
            quant: "aq8",
            dims: vec![k, n],
        });
    }
    out.push(PlanEntry {
        target: "blk.40.ffn_gate_inp_shexp.weight".into(),
        sources: vec![m("mlp.shared_expert_gate.weight")],
        transform: Transform::Direct { transpose: false },
        quant: "aq8",
        dims: vec![2048],
    });
    out.push(PlanEntry {
        target: "blk.40.ffn_gate_inp.weight".into(),
        sources: vec![m("mlp.gate.weight")],
        transform: Transform::Direct { transpose: true },
        quant: "f32",
        dims: vec![2048, 256],
    });

    // hyper-connections
    for which in ["attn", "ffn"] {
        let hf_which = if which == "ffn" { "mlp" } else { "attn" };
        let p = format!("{hf_which}_hyper_connection");
        out.push(PlanEntry {
            target: format!("blk.40.hc_{which}_up.weight"),
            sources: vec![m(&format!("{p}.input_mix_weight_up.weight"))],
            transform: Transform::Direct { transpose: true },
            quant: "aq4",
            dims: vec![256, 8192],
        });
        out.push(PlanEntry {
            target: format!("blk.40.hc_{which}_down_inject.weight"),
            sources: vec![
                m(&format!("{p}.input_mix_weight_down.weight")),
                m(&format!("{p}.block_inject_weight.weight")),
            ],
            transform: Transform::FuseRows { sources: vec![] },
            quant: "aq4",
            dims: vec![8192, 260],
        });
        out.push(PlanEntry {
            target: format!("blk.40.hc_{which}_norm.weight"),
            sources: vec![m(&format!("{p}.hc_norm.weight"))],
            transform: Transform::Norm,
            quant: "f32",
            dims: vec![8192],
        });
    }

    // nextn (MTP head)
    out.push(PlanEntry {
        target: "blk.40.nextn.eh_proj.weight".into(),
        sources: vec!["mtp.fc_embedding.weight".into(), "mtp.fc_hidden.weight".into()],
        // fusion по k (внутреннему) измерению: [4096, 2048], k = emb|hidden
        transform: Transform::FuseRows { sources: vec![] },
        quant: "aq4",
        dims: vec![4096, 2048],
    });
    for (target, src) in [
        ("blk.40.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"),
        ("blk.40.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
        ("blk.40.nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight"),
    ] {
        out.push(PlanEntry {
            target: target.into(),
            sources: vec![src.into()],
            transform: Transform::Norm,
            quant: "f32",
            dims: vec![if target.contains("enorm") { 2048 } else { 8192 }],
        });
    }
    out.push(PlanEntry {
        target: "blk.40.nextn.hc_head_up.weight".into(),
        sources: vec!["mtp.hyper_connection_mixer.input_mix_weight_up.weight".into()],
        transform: Transform::Direct { transpose: true },
        quant: "aq4",
        dims: vec![256, 8192],
    });
    out.push(PlanEntry {
        target: "blk.40.nextn.hc_head_down.weight".into(),
        sources: vec!["mtp.hyper_connection_mixer.input_mix_weight_down.weight".into()],
        transform: Transform::Direct { transpose: true },
        quant: "aq4",
        dims: vec![8192, 256],
    });

    out
}

pub fn plan_all() -> Vec<PlanEntry> {
    let mut out = Vec::new();
    for i in 0..N_LAYERS {
        out.extend(plan_layer(i));
    }
    out.extend(plan_mtp());
    // глобальные тензоры
    let glob = [
        ("token_embd.weight", "language_model.model.embed_tokens.weight", "aq8", vec![2048, 248320]),
        ("output.weight", "language_model.lm_head.weight", "aq8", vec![2048, 248320]),
        ("output_hc_up.weight", "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight", "aq8", vec![256, 8192]),
        ("output_hc_down.weight", "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight", "aq8", vec![8192, 256]),
        ("output_hc_norm.weight", "language_model.model.hyper_connection_mixer.hc_norm.weight", "f32", vec![8192]),
    ];
    for (target, src, quant, dims) in glob {
        // output_hc_norm — zero-centred hc-gamma → +1.0 (Transform::Norm)
        let transform = if target == "output_hc_norm.weight" {
            Transform::Norm
        } else {
            Transform::Direct { transpose: target != "output_hc_norm.weight" && target != "token_embd.weight" && target != "output.weight" }
        };
        out.push(PlanEntry {
            target: target.into(),
            sources: vec![src.into()],
            transform,
            quant,
            dims,
        });
    }
    out
}

/// JSON-план для отчёта/конвертера.
pub fn plan_json(entries: &[PlanEntry]) -> Value {
    json!({
        "entries": entries.iter().map(|e| json!({
            "target": e.target,
            "sources": e.sources,
            "transform": match &e.transform {
                Transform::Direct { transpose } => json!({"kind": "direct", "transpose": transpose}),
                Transform::NegExp => json!({"kind": "neg_exp"}),
                Transform::Norm => json!({"kind": "norm_plus_one"}),
                Transform::FuseRows { .. } => json!({"kind": "fuse_rows"}),
                Transform::Defuse { parts, .. } => json!({"kind": "defuse", "parts": parts}),
            },
            "quant": e.quant,
            "dims": e.dims,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_pattern() {
        assert!(!is_full_attention(0));
        assert!(is_full_attention(3));
        assert!(is_full_attention(39));
        assert!(!is_full_attention(38));
    }

    #[test]
    fn plan_covers_expected_counts() {
        let all = plan_all();
        // GDN-слой: 3 exps + 3 shexp + 2 gate_inp + 5 gdn + 6 hc + 1 ple?(layer1)
        let gdn_count = plan_layer(0).len();
        let full_count = plan_layer(3).len();
        // GDN-слой: 3 exps + 3 shexp + 2 inp + 6 gdn (ssm_a/conv/dt/norm/out + qkvz/ba) + 6 hc + 1? → факт
        assert_eq!(gdn_count, 21, "GDN-слой");
        assert_eq!(full_count, 24, "full-attn слой: 4 attn + 2 norm + 2 indexer + 2 idx_norm + 3 exps + 3 shexp + 2 inp + 6 hc");
        // layer 1 = GDN + 6 PLE
        assert_eq!(plan_layer(1).len(), gdn_count + 6);
        // план = 40 слоёв + MTP + 5 глобальных
        let layers_total: usize = (0..N_LAYERS).map(|i| plan_layer(i).len()).sum();
        let mtp_total = plan_mtp().len();
        assert_eq!(all.len(), layers_total + mtp_total + 5);
        println!("итого: {layers_total} тронк + {mtp_total} mtp + 5 glob = {}", all.len());
    }

    #[test]
    fn no_duplicate_targets() {
        let all = plan_all();
        let mut seen = std::collections::HashSet::new();
        for e in &all {
            assert!(seen.insert(e.target.clone()), "дубль: {}", e.target);
        }
    }
}