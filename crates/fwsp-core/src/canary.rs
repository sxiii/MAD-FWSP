//! Canary-проверка (E3): контрольные промпты до и после FWSP-записей.
//!
//! Спека: «после N записей — контрольный промпт-канарейка, сравнение с
//! baseline». Живая часть ходит в сервер сырым HTTP (TcpStream, без
//! зависимостей): greedy-чат (temperature 0) по списку промптов. Сравнение —
//! точное совпадение текста либо первая позиция расхождения.

use anyhow::{Context, Result};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Один промпт → greedy-ответ сервера (content, не reasoning).
pub fn greedy(url: &str, prompt: &str, max_tokens: u32) -> Result<String> {
    let (host, port, path) = split_url(url)?;
    let body = serde_json::json!({
        "model": "lfo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": false,
    })
    .to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut sock = TcpStream::connect((host.as_str(), port))
        .with_context(|| format!("connect {host}:{port}"))?;
    sock.set_read_timeout(Some(Duration::from_secs(600)))?;
    sock.write_all(req.as_bytes())?;
    let mut raw = Vec::new();
    sock.read_to_end(&mut raw)?;
    // отделить заголовки от тела
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("нет конца заголовков HTTP-ответа")?;
    let status = String::from_utf8_lossy(&raw[..sep]).lines().next().unwrap_or("").to_string();
    let code: u16 = status
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .context("неResponseStatus строка")?;
    anyhow::ensure!(code == 200, "HTTP {code}: {status}");
    let v: serde_json::Value = serde_json::from_slice(&raw[sep + 4..]).context("JSON-ответ")?;
    let msg = &v["choices"][0]["message"];
    Ok(msg["content"].as_str().unwrap_or("").to_string())
}

fn split_url(url: &str) -> Result<(String, u16, String)> {
    let rest = url
        .strip_prefix("http://")
        .context("только http:// (localhost)")?;
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (host, port) = authority.rsplit_once(':').context("host:port")?;
    Ok((
        host.to_string(),
        port.parse()?,
        if path.is_empty() { "/v1/chat/completions".into() } else { format!("/{path}") },
    ))
}

/// Срез всего списка промптов → ответы (baseline или текущее состояние).
pub fn snapshot(url: &str, prompts: &[String], max_tokens: u32) -> Result<Vec<String>> {
    prompts
        .iter()
        .map(|p| greedy(url, p, max_tokens))
        .collect()
}

/// Расхождение по промптам: (index, совпал_ли, первая_позиция_разницы_в_символах).
pub fn compare(baseline: &[String], current: &[String]) -> Vec<(usize, bool, Option<usize>)> {
    baseline
        .iter()
        .zip(current)
        .enumerate()
        .map(|(i, (b, c))| {
            let diff = b
                .chars()
                .zip(c.chars())
                .position(|(x, y)| x != y)
                .or((b.len() != c.len()).then_some(b.chars().count().min(c.chars().count())));
            (i, b == c, diff)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_finds_first_diff() {
        let b = vec!["hello world".to_string(), "abc".into()];
        let c = vec!["hello wörld".to_string(), "abc".into()];
        let d = compare(&b, &c);
        assert!(!d[0].1);
        assert_eq!(d[0].2, Some(7)); // 'w'->'w' совпал? 'h','e','l','l','o',' ','w' — 7-й символ 'ö'
        assert!(d[1].1);
        assert_eq!(d[1].2, None);
    }

    #[test]
    fn split_url_forms() {
        assert_eq!(split_url("http://127.0.0.1:18091/v1/chat/completions").unwrap(), ("127.0.0.1".into(), 18091, "/v1/chat/completions".into()));
        assert_eq!(split_url("http://localhost:1/").unwrap(), ("localhost".into(), 1, "/v1/chat/completions".into()));
        // пустой путь по умолчанию — chat-completions, не корень (иначе 405)
        assert_eq!(split_url("http://127.0.0.1:18093").unwrap(), ("127.0.0.1".into(), 18093, "/v1/chat/completions".into()));
    }
}