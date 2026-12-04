//! BERT WordPiece tokenizer with character offsets.
//!
//! Pure Rust and WASM-friendly. Offsets are tracked in `char` indices of the
//! original text so spans can be mapped back exactly.

use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    pub lowercase: bool,
    pub cls_id: u32,
    pub sep_id: u32,
    pub pad_id: u32,
    pub unk_id: u32,
    max_chars_per_word: usize,
}

/// A pre-tokenized word in the original text.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    /// Char index (inclusive) in the original text.
    pub start: usize,
    /// Char index (exclusive) in the original text.
    pub end: usize,
}

#[derive(Debug, Clone)]
pub struct Encoding {
    /// Token ids including `[CLS]` and `[SEP]`.
    pub ids: Vec<u32>,
    /// For each token, the index of the word it belongs to (None for special tokens).
    pub word_of_token: Vec<Option<usize>>,
    /// Words (only those that fit inside the truncated sequence).
    pub words: Vec<Word>,
    /// Index of the first token of each word.
    pub word_first_token: Vec<usize>,
    /// Index of the last token of each word.
    pub word_last_token: Vec<usize>,
    /// True if the input was truncated.
    pub truncated: bool,
}

fn is_punct(c: char) -> bool {
    let cp = c as u32;
    if (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
    {
        return true;
    }
    c.is_ascii_punctuation()
        || (!c.is_alphanumeric() && !c.is_whitespace() && !c.is_control() && is_unicode_punct(c))
}

fn is_unicode_punct(c: char) -> bool {
    // General punctuation, CJK symbols and punctuation, fullwidth forms.
    matches!(c as u32, 0x2000..=0x206F | 0x3000..=0x303F | 0xFF00..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65 | 0x00A1..=0x00BF)
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F |
        0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

fn is_control(c: char) -> bool {
    if c == '\t' || c == '\n' || c == '\r' {
        return false;
    }
    c.is_control()
}

impl Tokenizer {
    pub fn from_vocab_text(vocab: &str, lowercase: bool) -> Self {
        let vocab: HashMap<String, u32> = vocab
            .lines()
            .enumerate()
            .map(|(i, l)| (l.trim_end_matches('\r').to_string(), i as u32))
            .collect();
        let get = |t: &str| *vocab.get(t).unwrap_or(&0);
        Self {
            cls_id: get("[CLS]"),
            sep_id: get("[SEP]"),
            pad_id: get("[PAD]"),
            unk_id: get("[UNK]"),
            vocab,
            lowercase,
            max_chars_per_word: 100,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Split text into words (whitespace and punctuation), keeping char offsets.
    pub fn pre_tokenize(&self, text: &str) -> Vec<Word> {
        let mut words = Vec::new();
        let mut cur: Option<usize> = None;
        for (i, c) in text.chars().enumerate() {
            let ws = c.is_whitespace();
            let ctrl = is_control(c) || c == '\u{0}' || c == '\u{FFFD}';
            let single = is_punct(c) || is_cjk(c);
            if ws || ctrl || single {
                if let Some(s) = cur.take() {
                    words.push(Word { start: s, end: i });
                }
                if single {
                    words.push(Word {
                        start: i,
                        end: i + 1,
                    });
                }
            } else if cur.is_none() {
                cur = Some(i);
            }
        }
        if let Some(s) = cur {
            words.push(Word {
                start: s,
                end: text.chars().count(),
            });
        }
        words
    }

    fn normalize_word(&self, w: &str) -> String {
        if self.lowercase {
            w.to_lowercase()
                .nfd()
                .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
                .collect()
        } else {
            w.to_string()
        }
    }

    fn wordpiece(&self, word: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > self.max_chars_per_word {
            out.push(self.unk_id);
            return;
        }
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let mut s: String = chars[start..end].iter().collect();
                if start > 0 {
                    s = format!("##{s}");
                }
                if let Some(&id) = self.vocab.get(&s) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    pieces.push(id);
                    start = end;
                }
                None => {
                    out.push(self.unk_id);
                    return;
                }
            }
        }
        out.extend(pieces);
    }

    /// Encode text into `[CLS] ... [SEP]`, truncating to `max_len` tokens.
    pub fn encode(&self, text: &str, max_len: usize) -> Encoding {
        let chars: Vec<char> = text.chars().collect();
        let all_words = self.pre_tokenize(text);
        let mut ids = vec![self.cls_id];
        let mut word_of_token = vec![None];
        let mut words = Vec::new();
        let mut word_first_token = Vec::new();
        let mut word_last_token = Vec::new();
        let mut truncated = false;
        let budget = max_len.saturating_sub(1); // room for [SEP]
        let mut buf = Vec::new();
        for w in all_words {
            let s: String = chars[w.start..w.end].iter().collect();
            let norm = self.normalize_word(&s);
            if norm.is_empty() {
                continue;
            }
            buf.clear();
            // Lowercasing/NFD can introduce punctuation splits; keep BERT behaviour simple.
            self.wordpiece(&norm, &mut buf);
            if ids.len() + buf.len() > budget {
                truncated = true;
                break;
            }
            let wi = words.len();
            word_first_token.push(ids.len());
            for &id in &buf {
                ids.push(id);
                word_of_token.push(Some(wi));
            }
            word_last_token.push(ids.len() - 1);
            words.push(w);
        }
        ids.push(self.sep_id);
        word_of_token.push(None);
        Encoding {
            ids,
            word_of_token,
            words,
            word_first_token,
            word_last_token,
            truncated,
        }
    }

    /// Number of tokens text would use (without truncation), including specials.
    pub fn count_tokens(&self, text: &str) -> usize {
        self.encode(text, usize::MAX).ids.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tokenizer {
        let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\n,\n!\nun\n##aff\n##able\nana\norder\n-\n123\nord";
        Tokenizer::from_vocab_text(vocab, true)
    }

    #[test]
    fn splits_and_offsets() {
        let t = tok();
        let e = t.encode("Hello, World!", 32);
        assert_eq!(e.ids, vec![2, 4, 6, 5, 7, 3]);
        assert_eq!(e.words[0], Word { start: 0, end: 5 });
        assert_eq!(e.words[2], Word { start: 7, end: 12 });
    }

    #[test]
    fn wordpiece_subwords() {
        let t = tok();
        let e = t.encode("unaffable", 32);
        assert_eq!(e.ids, vec![2, 8, 9, 10, 3]);
        assert_eq!(e.word_first_token, vec![1]);
        assert_eq!(e.word_last_token, vec![3]);
    }

    #[test]
    fn truncates() {
        let t = tok();
        let e = t.encode("hello world hello world", 4);
        assert!(e.truncated);
        assert_eq!(e.ids.len(), 4);
    }
}
