//! fwsp-core — ядро Forward Weight-Space Programming (E3).
//!
//! Порт `refs/littlefluffyowl-58B/ATOMICTUNING.md` на Rust: bounded
//! reversible nudge упакованных oQe-строк — requantize с round-ties-to-even,
//! blend/repel, journal-first crash-safe запись, dry-run/apply/revert,
//! явный re-fit режим. Disk-only: только seek+write выбранных диапазонов.
//!
//! Слои:
//!   * [`nudge`] — математика (precheck, nudge_row, run_turn_fit, blend/repel);
//!   * [`journal`] — append-only событийный лог (pending → applied → reverted);
//!   * [`apply`] — turn-исполнение, revert, audit, лимиты, kill-switch.

pub mod apply;
pub mod aux;
pub mod auxturn;
pub mod canary;
pub mod inter;
pub mod journal;
pub mod nudge;
pub mod plemap;

/// UTC-метка времени для журнала: `YYYY-MM-DDTHH:MM:SSZ`.
pub fn now_utc() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, mo, d, h, mi, se) = civil_from_unix(s as i64);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}Z")
}

/// Unix seconds → (year, month, day, hour, min, sec) — без зависимостей.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let h = (rem / 3600) as u32;
    let mi = ((rem % 3600) / 60) as u32;
    let se = (rem % 60) as u32;
    // civil_from_days (Howard Hinnant algorithm)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d, h, mi, se)
}

#[cfg(test)]
mod tests {
    #[test]
    fn civil_epoch() {
        assert_eq!(super::civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(super::civil_from_unix(1_709_164_800), (2024, 2, 29, 0, 0, 0));
        assert_eq!(super::civil_from_unix(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(super::civil_from_unix(1_765_926_000), (2025, 12, 16, 23, 0, 0));
    }
}