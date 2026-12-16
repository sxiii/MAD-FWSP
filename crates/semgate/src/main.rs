//! semgate CLI — E4b.3.
//!
//!   semgate check [ТЕКСТ] --server http://127.0.0.1:18093 [--state ФАЙЛ]
//!              [--threshold 0.92] [--update]
//!
//! ТЕКСТ — аргумент или stdin (если аргумента нет и stdin не tty).
//! Вывод — JSON-отчёт; exit 2 при semantic_repeat (для пайплайнов),
//! dry-run по умолчанию: --update явно добавляет эмбеддинг в состояние.

use std::io::Read;
use std::path::PathBuf;

use anyhow::{Context, Result};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let action = args.first().cloned().unwrap_or_default();
    if action != "check" {
        eprintln!("использование: semgate check [ТЕКСТ] --server URL [--state ФАЙЛ] [--threshold T] [--update]");
        std::process::exit(2 + 10); // отличим usage-ошибку от repeat
    }

    let arg = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
    };
    let has = |name: &str| args.iter().any(|a| a == name);

    let server = arg("--server").unwrap_or_else(|| "http://127.0.0.1:18093".into());
    let state_path = PathBuf::from(
        arg("--state").unwrap_or_else(|| "semgate-state.json".into()),
    );
    let threshold: f32 = match arg("--threshold") {
        Some(s) => s.parse().context("threshold не число")?,
        None => semgate::DEFAULT_THRESHOLD,
    };

    // текст: positional или stdin
    let text = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| {
            let mut buf = String::new();
            std::io::stdin().read_to_string(&mut buf).ok();
            buf
        });
    if text.trim().is_empty() {
        eprintln!("semgate: пустой текст");
        std::process::exit(1);
    }

    let emb = semgate::embed(&server, &text)
        .with_context(|| format!("embedder {server} не ответил"))?;
    let mut state = semgate::GateState::load(&state_path)?;
    let report = semgate::check(&state, &emb, threshold);
    if has("--update") {
        state.push(emb);
        state.save(&state_path)?;
    }

    println!("{}", serde_json::to_string_pretty(&report)?);
    if report.semantic_repeat {
        std::process::exit(2);
    }
    Ok(())
}