//! FWSP journal — append-only event log + fold в состояние записей.
//!
//! Порт SQLite-журнала ATOMICTUNING.md на простой формат «лог + манифест»
//! (событийный JSONL): каждый record — строка JSON, файлы событий НЕ
//! переписываются. Состояния: `pending → applied → reverted`.
//!
//! Crash-safe контракт (journal-first):
//!   1. `begin()` пишет Pending-событие и fsync-ит файл ДО записи байтов;
//!   2. запись байтов строки; verify read-back;
//!   3. `finish()` пишет Applied-событие + fsync.
//! Падение между 1 и 3 оставляет Pending — при загрузке он считается
//! НЕ применённым (байты на диске не тронуты), `audit` это ловит.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Scope записи: только коды или коды+scales+biases (Run_Turn_Fit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scope {
    Weight,
    WeightScalesBiases,
}

/// Статус записи (фолдится из событий).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Pending,
    Applied,
    Reverted,
}

/// Одна запись журнала (байты в hex, lowercase).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Record {
    pub id: u64,
    pub file: String,
    pub row: u64,
    /// Смещения секций внутри файла и построчные stride'ы.
    pub weight_offset: u64,
    pub weight_stride: u64,
    pub scales_offset: u64,
    pub scales_stride: u64,
    pub biases_offset: u64,
    pub biases_stride: u64,
    pub scope: Scope,
    pub turn_id: String,
    pub blend: f64,
    pub created_at: String,
    pub old_weight: String,
    pub new_weight: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_scales: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_scales: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_biases: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_biases: Option<String>,
}

/// Pending-событие: несёт саму запись.
#[derive(serde::Serialize)]
struct PendingEvent<'a> {
    ev: &'static str,
    id: u64,
    at: &'a str,
    rec: &'a Record,
}

/// Applied/Reverted-событие: только id + время.
#[derive(serde::Serialize)]
struct StatusEvent<'a> {
    ev: &'static str,
    id: u64,
    at: &'a str,
}

pub struct Journal {
    path: PathBuf,
}

/// Загруженное состояние: записи по id + число битых строк.
pub struct Loaded {
    pub records: BTreeMap<u64, (Record, Status)>,
    pub bad_lines: usize,
}

impl Journal {
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Journal> {
        Ok(Journal {
            path: path.as_ref().to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Загрузить и схлопнуть события. Битые строки считаются, но не роняют;
    /// вызывающий код обязан при bad_lines>0 уйти в CORRUPT-refusal
    /// (спека: `.malformed.<UTC>`).
    pub fn load(&self) -> anyhow::Result<Loaded> {
        let mut records: BTreeMap<u64, (Record, Status)> = BTreeMap::new();
        let mut bad_lines = 0usize;
        let f = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Loaded {
                    records,
                    bad_lines,
                })
            }
            Err(e) => return Err(e.into()),
        };
        for line in BufReader::new(f).lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => {
                    bad_lines += 1;
                    continue;
                }
            };
            if line.trim().is_empty() {
                continue;
            }
            #[derive(serde::Deserialize)]
            struct Ev {
                ev: String,
                id: u64,
                #[serde(default)]
                #[allow(dead_code)]
                rec: Option<serde_json::Value>,
            }
            let ev: Ev = match serde_json::from_str(&line) {
                Ok(e) => e,
                Err(_) => {
                    bad_lines += 1;
                    continue;
                }
            };
            match ev.ev.as_str() {
                "pending" => {
                    let v = ev.rec.unwrap_or(serde_json::Value::Null);
                    let rec: Record = serde_json::from_value(v)?;
                    records.insert(rec.id, (rec, Status::Pending));
                }
                "applied" => {
                    if let Some(slot) = records.get_mut(&ev.id) {
                        if slot.1 == Status::Pending {
                            slot.1 = Status::Applied;
                        } else {
                            bad_lines += 1; // applied без pending
                        }
                    } else {
                        bad_lines += 1;
                    }
                }
                "reverted" => {
                    if let Some(slot) = records.get_mut(&ev.id) {
                        if slot.1 == Status::Applied {
                            slot.1 = Status::Reverted;
                        } else {
                            bad_lines += 1; // revert не-applied/pending
                        }
                    } else {
                        bad_lines += 1;
                    }
                }
                _ => bad_lines += 1,
            }
        }
        Ok(Loaded { records, bad_lines })
    }

    /// Следующий id = max(существующие)+1.
    pub fn next_id(&self) -> anyhow::Result<u64> {
        Ok(self.load()?.records.keys().max().copied().unwrap_or(0) + 1)
    }

    fn append(&self, line: &str) -> anyhow::Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{line}")?;
        f.sync_all()?; // journal-first: fsync до записи байтов
        Ok(())
    }

    /// Pending-событие (шаг 1). Вызывать ДО записи байтов.
    pub fn begin(&self, rec: &Record) -> anyhow::Result<()> {
        let at = crate::now_utc();
        let ev = PendingEvent {
            ev: "pending",
            id: rec.id,
            at: &at,
            rec,
        };
        self.append(&serde_json::to_string(&ev)?)
    }

    /// Applied-событие (шаг 3), после записи и verify байтов.
    pub fn finish(&self, id: u64) -> anyhow::Result<()> {
        let at = crate::now_utc();
        let ev = StatusEvent {
            ev: "applied",
            id,
            at: &at,
        };
        self.append(&serde_json::to_string(&ev)?)
    }

    /// Reverted-событие после восстановления old-байт.
    pub fn reverted(&self, id: u64) -> anyhow::Result<()> {
        let at = crate::now_utc();
        let ev = StatusEvent {
            ev: "reverted",
            id,
            at: &at,
        };
        self.append(&serde_json::to_string(&ev)?)
    }

    /// QUARANTINE: переименовать журнал в `.malformed.<UTC>` (CORRUPT-refusal).
    pub fn quarantine_malformed(&self) -> anyhow::Result<PathBuf> {
        let dst = self.path.with_extension(format!("jsonl.malformed.{}", crate::now_utc()));
        std::fs::rename(&self.path, &dst)?;
        Ok(dst)
    }
}

