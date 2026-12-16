// repetition — n-gram-метрика повторений для A/B-оценки FWSP (Этап 4).
//
// Читает текст (аргумент — файл, или stdin), считает word-level n-граммы
// (по умолчанию n=8, нижний регистр, разделители — пробел/пунктуация) и
// печатает долю повторённых н-грамм:
//
//   rep_rate = 1 − unique / total
//
// 0.0 — повторений нет; → 1.0 — полный цикл. Скрипты харнессов парсят
// --json; человек читает обычную строку.
use std::collections::HashMap;
use std::io::Read;

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json_out = args.iter().any(|a| a == "--json");
    let mut n: usize = 8;
    let mut files: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {}
            "--n" => {
                n = args.get(i + 1).and_then(|v| v.parse().ok()).expect("--n <число>");
                i += 1;
            }
            f => files.push(f.to_owned()),
        }
        i += 1;
    }
    assert!(n >= 2, "--n должен быть ≥ 2");
    let text = if files.is_empty() {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).expect("stdin");
        s
    } else {
        files
            .iter()
            .map(|f| std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{f}: {e}")))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let w = words(&text);
    if w.len() < n {
        eprintln!("repetition: текст короче n-граммы ({} слов < {})", w.len(), n);
        std::process::exit(2);
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total = 0usize;
    for i in 0..=(w.len() - n) {
        let g = w[i..i + n].join(" ");
        *counts.entry(g).or_default() += 1;
        total += 1;
    }
    let unique = counts.len();
    let rep = 1.0 - unique as f64 / total as f64;
    let top = counts
        .iter()
        .max_by_key(|(_, c)| *c)
        .map(|(g, c)| (g.clone(), *c));
    if json_out {
        println!(
            "{{\"n\":{},\"words\":{},\"total\":{},\"unique\":{},\"rep_rate\":{:.6},\"top\":{}}}",
            n,
            w.len(),
            total,
            unique,
            rep,
            top.map(|(g, c)| serde_json::json!({"gram": g, "count": c}))
                .unwrap_or(serde_json::Value::Null)
        );
    } else {
        println!(
            "n={n}: words={} ngrams={total} unique={unique} rep_rate={rep:.4}",
            w.len()
        );
        if let Some((g, c)) = top {
            println!("top n-gram (x{c}): {}", if g.len() > 60 { &g[..60] } else { &g });
        }
    }
}