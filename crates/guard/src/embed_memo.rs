//! Порт `LittleFluffyOwl_Embed_Memo` (Spark_Mode On).
//!
//! АКСИОМЫ (оригинал):
//!   A1 повторное эмбеддингание того же текста детерминированно → hit всегда верен;
//!   A2 RAG-прогон посылает идентичные чанки в ходах — каждый пропущенный
//!      вызов эмбеддера чистая экономия;
//!   A3 память ограничена: фиксированное число фиксированных записей.
//!
//! ТЕОРИИ:
//!   T1 hash-filtered scan находит ключ ТОЧНО (полное сравнение строк, не hash-only);
//!   T2 FIFO-вытеснение хранит последние Max_Entries различных ключей
//!      (lookup НЕ освежает позицию — чистый FIFO).
//!
//! Структура: BTreeMap<seq, (key, value)> — порядок FIFO по возрастающему
//! seq (никаких сдвигов позиций, в отличие от VecDeque+pop_front);
//! HashMap<key, seq> — lookup за O(1) с проверкой полного ключа.

use std::collections::{BTreeMap, HashMap};

pub const MAX_ENTRIES: usize = 1024;
pub const MAX_KEY: usize = 4096;
pub const DIMS: usize = 1024;

/// Результат lookup (Ada `Memo_Result`).
#[derive(Debug, Clone)]
pub struct MemoResult<'a> {
    pub hit: bool,
    pub value: &'a [f32],
}

/// Ограниченная memo-таблица: ключ ≤ MAX_KEY байт, записей ≤ максимума.
#[derive(Debug)]
pub struct EmbedMemo {
    max_entries: usize,
    next_seq: usize,
    entries: BTreeMap<usize, (String, Vec<f32>)>,
    index: HashMap<String, usize>,
}

impl Default for EmbedMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbedMemo {
    pub fn new() -> Self {
        Self::with_capacity(MAX_ENTRIES)
    }

    /// С настраиваемым максимумом (тесты вытеснения; прод — MAX_ENTRIES).
    pub fn with_capacity(max_entries: usize) -> Self {
        EmbedMemo {
            max_entries,
            next_seq: 0,
            entries: BTreeMap::new(),
            index: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Lookup: полное сравнение ключа (T1). Ключи длиннее MAX_KEY — всегда miss.
    pub fn lookup(&self, key: &str) -> MemoResult<'_> {
        if key.len() > MAX_KEY {
            return MemoResult { hit: false, value: &[] };
        }
        match self.index.get(key).and_then(|&seq| self.entries.get(&seq)) {
            Some((k, v)) if k == key => MemoResult { hit: true, value: v },
            _ => MemoResult { hit: false, value: &[] },
        }
    }

    /// Store: новый ключ → в хвост FIFO (вытесняя самый старый при переполнении);
    /// существующий ключ → значение обновляется, позиция FIFO НЕ меняется (T2).
    /// Ключи длиннее MAX_KEY — no-op (пре-условие оригинала).
    pub fn store(&mut self, key: &str, value: Vec<f32>) {
        if key.len() > MAX_KEY {
            return;
        }
        if let Some(&seq) = self.index.get(key) {
            if let Some((_, v)) = self.entries.get_mut(&seq) {
                *v = value;
            }
            return;
        }
        if self.entries.len() == self.max_entries {
            // FIFO-вытеснение: самый старый seq + его обратная ссылка
            if let Some((&old_seq, _)) = self.entries.iter().next() {
                self.entries.remove(&old_seq);
                self.index.retain(|_, v| *v != old_seq);
            }
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.insert(seq, (key.to_string(), value));
        self.index.insert(key.to_string(), seq);
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_after_store_full_key_comparison() {
        let mut m = EmbedMemo::new();
        m.store("привет мир", vec![0.1; DIMS]);
        let r = m.lookup("привет мир");
        assert!(r.hit);
        assert_eq!(r.value.len(), DIMS);
        // полное сравнение: другие ключи — miss
        assert!(!m.lookup("приветMir").hit);
        assert!(!m.lookup("").hit);
        assert!(!m.lookup("привет  мир").hit);
    }

    #[test]
    fn fifo_eviction_keeps_newest() {
        let mut m = EmbedMemo::with_capacity(MAX_ENTRIES);
        for i in 0..MAX_ENTRIES {
            m.store(&format!("key-{i:04}"), vec![i as f32; 4]);
        }
        assert_eq!(m.len(), MAX_ENTRIES);
        // переполнение: key-0000 (самый старый) вытесняется
        m.store("overflow", vec![9.0; 4]);
        assert_eq!(m.len(), MAX_ENTRIES);
        assert!(!m.lookup("key-0000").hit, "самый старый должен вытесниться");
        assert!(m.lookup("overflow").hit);
        assert!(m.lookup(&format!("key-{:04}", MAX_ENTRIES - 1)).hit);
        // ещё 100 вставок — индексы не ломаются; вытеснено key-0000..key-0110
        for i in 0..100 {
            m.store(&format!("more-{i:03}"), vec![i as f32; 2]);
        }
        assert!(m.lookup("more-099").hit);
        assert!(!m.lookup("key-0000").hit);
        assert!(!m.lookup("key-0100").hit);
        assert!(m.lookup("key-0111").hit); // живой хвост
    }

    #[test]
    fn lookup_does_not_refresh_fifo_position() {
        let mut m = EmbedMemo::with_capacity(3);
        m.store("a", vec![1.0; 2]);
        m.store("b", vec![2.0; 2]);
        assert!(m.lookup("a").hit); // hit не освежает
        m.store("c", vec![3.0; 2]);
        m.store("d", vec![4.0; 2]); // вытесняет 'a' (самый старый), не 'b'
        assert!(!m.lookup("a").hit);
        assert!(m.lookup("b").hit);
        assert!(m.lookup("c").hit);
        assert!(m.lookup("d").hit);
    }

    #[test]
    fn restore_existing_updates_value_keeps_position() {
        let mut m = EmbedMemo::with_capacity(3);
        m.store("a", vec![1.0; 2]);
        m.store("b", vec![2.0; 2]);
        m.store("a", vec![5.0; 2]); // update, позиция FIFO та же
        assert_eq!(m.len(), 2);
        assert_eq!(m.lookup("a").value[0], 5.0);
        // 'a' всё ещё старейший: вставка c, d вытеснит a, затем b
        m.store("c", vec![3.0; 2]); // len 3 = cap, ещё без вытеснения
        assert!(m.lookup("a").hit);
        m.store("d", vec![4.0; 2]); // вытесняет 'a'
        assert!(!m.lookup("a").hit);
        assert!(m.lookup("b").hit);
    }

    #[test]
    fn long_key_ignored() {
        let mut m = EmbedMemo::new();
        let long = "x".repeat(MAX_KEY + 1);
        m.store(&long, vec![1.0; 2]);
        assert!(m.is_empty());
        assert!(!m.lookup(&long).hit);
    }
}