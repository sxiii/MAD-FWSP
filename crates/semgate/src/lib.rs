//! semgate — E4b.3: серверный хелпер вокруг `POST /v1/embeddings`
//! (llama-server с Qwen3-Embedding-0.6B, порт 18093) + семантический гейт
//! `semantic_repeat` (cosine ≥ 0.92, константы loopguard).
//!
//! Дизайн:
//!   * HTTP — raw TCP (localhost, без TLS), ноль сетевых зависимостей;
//!   * состояние — JSON-файл с последними `MAX_STORED` эмбеддингами (FIFO);
//!   * гейт — [`loopguard::semantic_repeat`] (чистая функция);
//!   * CLI: dry-run по умолчанию (состояние НЕ мутируется), `--update`
//!     добавляет текущий эмбеддинг в хвост; kill-switch не нужен —
//!     semgate ничего не мутирует на диске моделей.
//!
//! Exit-коды: 0 = повтор не-detected, 2 = semantic_repeat, 1 = ошибка.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Сколько эмбеддингов храним в состоянии (对齐 loopguard SEMANTIC_MAX_CHUNKS).
pub const MAX_STORED: usize = 8;
/// Gейт по умолчанию (loopguard::consts::SEMANTIC_SIMILARITY).
pub const DEFAULT_THRESHOLD: f32 = 0.92;
/// Таймаут запроса к embedder-серверу.
pub const TIMEOUT: Duration = Duration::from_secs(60);

// ---------- HTTP (raw TCP) ----------

/// POST json-тела на `host:port` + path, читаем весь ответ.
/// Только для localhost-llama.cpp — никакого TLS/редиректов.
pub fn http_post(server: &str, path: &str, body: &str) -> Result<String> {
    // server вида http://127.0.0.1:18093 — отрезаем схему
    let authority = server
        .strip_prefix("http://")
        .or_else(|| server.strip_prefix("https://"))
        .with_context(|| format!("server: ожидался http://-префикс: {server}"))?;
    let (host, port) = authority
        .rsplit_once(':')
        .with_context(|| format!("server: нет порта в {authority}"))?;
    let port: u16 = port.parse().context("server: порт не распарсен")?;

    let mut stream = TcpStream::connect((host, port))
        .with_context(|| format!("embedder-сервер недоступен: {host}:{port}"))?;
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;

    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).into_owned();

    // Отделяем заголовки от тела по пустой строке
    let split = text
        .find("\r\n\r\n")
        .context("HTTP-ответ без конца заголовков")?;
    let head = &text[..split];
    let body_resp = &text[split + 4..];
    let status: i32 = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .context("HTTP-статус не распарсен")?;
    if status != 200 {
        bail!("embedder HTTP {status}: {}", head.lines().nth(0).unwrap_or(""));
    }
    // Chunked? llama-server на localhost отдаёт Content-Length; но подстрахуемся:
    // если тело начинается с hex-длина-строки (chunked), раскомментируем парсер ниже.
    Ok(body_resp.to_string())
}

// ---------- API ----------

/// Тело запроса OpenAI-совместимого /v1/embeddings.
pub fn embed_request(text: &str) -> String {
    serde_json::json!({ "input": text }).to_string()
}

/// Из ответа /v1/embeddings вынуть первый вектор.
pub fn parse_embedding(json: &str) -> Result<Vec<f32>> {
    let v: serde_json::Value = serde_json::from_str(json).context("ответ embedder — не JSON")?;
    let data = v["data"].as_array().context("ответ embedder: нет data[]")?;
    let emb = data
        .first()
        .and_then(|d| d["embedding"].as_array())
        .context("ответ embedder: нет data[0].embedding")?;
    let mut out = Vec::with_capacity(emb.len());
    for x in emb {
        out.push(x.as_f64().context("embedding: не число")? as f32);
    }
    if out.is_empty() {
        bail!("embedding пуст");
    }
    Ok(out)
}

/// Запросить эмбеддинг текста у сервера.
pub fn embed(server: &str, text: &str) -> Result<Vec<f32>> {
    let resp = http_post(server, "/v1/embeddings", &embed_request(text))?;
    parse_embedding(&resp)
}

// ---------- Состояние гейта ----------

#[derive(Serialize, Deserialize, Default, Clone)]
pub struct GateState {
    /// Последние эмбеддинги (старые → новые), FIFO ≤ MAX_STORED.
    pub embeddings: Vec<Vec<f32>>,
}

impl GateState {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(GateState::default());
        }
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("state: {}", path.display()))?;
        Ok(serde_json::from_str(&s)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let s = serde_json::to_string(self)?;
        std::fs::write(path, s).with_context(|| format!("state: {}", path.display()))?;
        Ok(())
    }
    /// Добавить новый эмбеддинг, обрезать до MAX_STORED (мутирует).
    pub fn push(&mut self, emb: Vec<f32>) {
        self.embeddings.push(emb);
        let n = self.embeddings.len();
        if n > MAX_STORED {
            self.embeddings.drain(..n - MAX_STORED);
        }
    }
}

#[derive(Serialize)]
pub struct GateReport {
    pub semantic_repeat: bool,
    pub cosine_best: f32,
    pub threshold: f32,
    pub stored: usize,
    pub dim: usize,
}

/// Проверка: newest против всех хранимых (loopguard::semantic_repeat),
/// состояние НЕ мутируется (dry-run). `newest` — свежий эмбеддинг.
pub fn check(state: &GateState, newest: &[f32], threshold: f32) -> GateReport {
    let earlier: Vec<Vec<f32>> = state.embeddings.clone();
    let mut cosine_best = f32::NEG_INFINITY;
    for e in &earlier {
        if e.len() == newest.len() {
            let c = loopguard::cosine(newest, e);
            if c > cosine_best {
                cosine_best = c;
            }
        }
    }
    if cosine_best == f32::NEG_INFINITY {
        cosine_best = 0.0;
    }
    GateReport {
        semantic_repeat: loopguard::semantic_repeat(newest, &earlier, threshold),
        cosine_best,
        threshold,
        stored: earlier.len(),
        dim: newest.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embed_request_shape() {
        let r = embed_request("привет");
        let v: serde_json::Value = serde_json::from_str(&r).unwrap();
        assert_eq!(v["input"], "привет");
    }

    #[test]
    fn parse_embedding_ok() {
        let j = r#"{"data":[{"embedding":[0.1,0.2,0.3],"index":0}],"model":"x"}"#;
        let e = parse_embedding(j).unwrap();
        assert_eq!(e.len(), 3);
        assert!((e[0] - 0.1f32).abs() < 1e-6);
    }

    #[test]
    fn parse_embedding_error() {
        assert!(parse_embedding(r#"{"error":"x"}"#).is_err());
        assert!(parse_embedding("not json").is_err());
    }

    #[test]
    fn gate_dry_run_and_fifo() {
        let mut st = GateState::default();
        let a = vec![1.0f32, 0.0];
        let a2 = vec![0.99f32, 0.01f32]; // почти тот же вектор
        let b = vec![0.0f32, 1.0];
        st.push(a.clone());
        let rep = check(&st, &a2, 0.92);
        assert!(rep.semantic_repeat, "почти тот же вектор должен ловиться");
        assert!(rep.cosine_best > 0.99);
        assert_eq!(st.embeddings.len(), 1); // dry-run: check не мутирует

        let rep2 = check(&st, &b, 0.92);
        assert!(!rep2.semantic_repeat);

        // FIFO: 10 push → MAX_STORED
        for i in 0..10 {
            st.push(vec![i as f32, 1.0]);
        }
        assert_eq!(st.embeddings.len(), MAX_STORED);
        assert_eq!(st.embeddings[0][0], 2.0); // самые старые вытеснены
    }

    #[test]
    fn state_roundtrip() {
        let dir = std::env::temp_dir().join("semgate-test-state.json");
        let mut st = GateState::default();
        st.push(vec![0.5f32, 0.25]);
        st.save(&dir).unwrap();
        let st2 = GateState::load(&dir).unwrap();
        assert_eq!(st2.embeddings.len(), 1);
        assert!((st2.embeddings[0][0] - 0.5).abs() < 1e-6);
        std::fs::remove_file(&dir).ok();
    }
}