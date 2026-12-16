//! guard — E4 guard-слои: Rust-порты Ada-модулей
//!   * `LittleFluffyOwl_Embed_Memo`  — ограниченная memo-таблица эмбеддингов;
//!   * `LittleFluffyOwl_Context_Memory` — чистые решения slot/context-аллокации.
//!
//! Оба слоя — чистая логика без I/O; SQLite/FFI-границы остаются снаружи
//! (по спецификации Ada-оригиналов).

pub mod context_memory;
pub mod embed_memo;