//! SentencePiece BPE tokenizer for Needle 3, reading `tokenizer.model` directly.
//!
//! Needle's model uses: identity normalisation, spaces escaped to `▁`, no dummy prefix,
//! score-ordered BPE merges, byte fallback (`<0xNN>`), and user-defined symbols (the chat
//! markers) that are matched whole and never merged. Parity with the `sentencepiece` library is
//! tested in `tests/tokenizer.rs`.

use crate::error::{Error, Result};
use std::collections::{BinaryHeap, HashMap};

pub const PAD_ID: u32 = 0;
pub const EOS_ID: u32 = 1;
pub const BOS_ID: u32 = 2;
pub const UNK_ID: u32 = 3;

const SPACE: char = '\u{2581}';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pieces: Vec<(String, f32, PieceKind)>,
    /// Mergeable pieces (normal, user-defined, unused) -> id.
    lookup: HashMap<String, u32>,
    /// User-defined symbols, longest first, matched whole before BPE.
    user: Vec<(String, u32)>,
    /// Byte value -> id of `<0xNN>`.
    bytes: [u32; 256],
}

impl Tokenizer {
    /// Parse a SentencePiece `ModelProto` (only the pieces are needed).
    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut r = Proto(bytes);
        while let Some((field, value)) = r.next()? {
            if let (1, Value::Bytes(p)) = (field, value) {
                pieces.push(parse_piece(p)?);
            }
        }
        if pieces.is_empty() {
            return Err(Error::Format("tokenizer model has no pieces".into()));
        }
        let mut lookup = HashMap::new();
        let mut user = Vec::new();
        let mut byte_ids = [u32::MAX; 256];
        for (i, (p, _, kind)) in pieces.iter().enumerate() {
            let id = i as u32;
            match kind {
                PieceKind::Normal | PieceKind::Unused => {
                    lookup.insert(p.clone(), id);
                }
                PieceKind::UserDefined => {
                    lookup.insert(p.clone(), id);
                    user.push((p.clone(), id));
                }
                PieceKind::Byte => {
                    let hex = p.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'));
                    let b = hex.and_then(|h| u8::from_str_radix(h, 16).ok());
                    let b = b.ok_or_else(|| Error::Format(format!("bad byte piece {p}")))?;
                    byte_ids[b as usize] = id;
                }
                _ => {}
            }
        }
        if byte_ids.contains(&u32::MAX) {
            return Err(Error::Format("tokenizer lacks byte-fallback pieces".into()));
        }
        user.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Self { pieces, lookup, user, bytes: byte_ids })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.0.as_str())
    }

    pub fn id(&self, piece: &str) -> Option<u32> {
        self.lookup.get(piece).copied()
    }

    pub fn kind(&self, id: u32) -> Option<PieceKind> {
        self.pieces.get(id as usize).map(|p| p.2)
    }

    /// Encode text to ids (no BOS/EOS).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let norm: String = text.chars().map(|c| if c == ' ' { SPACE } else { c }).collect();

        // Initial symbols: user-defined symbols whole (frozen), otherwise single characters.
        struct Sym {
            start: usize,
            end: usize,
            frozen: bool,
            prev: Option<usize>,
            next: Option<usize>,
        }
        let mut syms: Vec<Sym> = Vec::new();
        let mut i = 0;
        while i < norm.len() {
            let rest = &norm[i..];
            let (len, frozen) = match self.user.iter().find(|(u, _)| rest.starts_with(u.as_str())) {
                Some((u, _)) => (u.len(), true),
                None => (rest.chars().next().unwrap().len_utf8(), false),
            };
            let idx = syms.len();
            syms.push(Sym { start: i, end: i + len, frozen, prev: idx.checked_sub(1), next: None });
            if idx > 0 {
                syms[idx - 1].next = Some(idx);
            }
            i += len;
        }

        // Agenda of candidate merges: highest score first, then leftmost.
        #[derive(PartialEq)]
        struct Cand {
            score: f32,
            left: usize,
            right: usize,
            len: usize,
        }
        impl Eq for Cand {}
        impl Ord for Cand {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                self.score.partial_cmp(&o.score).unwrap().then(o.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Cand {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        let mut agenda = BinaryHeap::new();
        let push = |agenda: &mut BinaryHeap<Cand>, syms: &[Sym], l: usize, r: usize| {
            if syms[l].frozen || syms[r].frozen {
                return;
            }
            let piece = &norm[syms[l].start..syms[r].end];
            if let Some(&id) = self.lookup.get(piece) {
                let score = self.pieces[id as usize].1;
                agenda.push(Cand { score, left: l, right: r, len: piece.len() });
            }
        };
        for k in 1..syms.len() {
            push(&mut agenda, &syms, k - 1, k);
        }
        while let Some(c) = agenda.pop() {
            let (l, r) = (c.left, c.right);
            // Stale if either side was merged away or changed since this pair was queued.
            if syms[l].end == syms[l].start || syms[r].end == syms[r].start {
                continue;
            }
            if syms[l].next != Some(r) || syms[r].end - syms[l].start != c.len {
                continue;
            }
            syms[l].end = syms[r].end;
            syms[l].next = syms[r].next;
            if let Some(n) = syms[r].next {
                syms[n].prev = Some(l);
            }
            syms[r].start = syms[r].end; // mark dead
            if let Some(p) = syms[l].prev {
                push(&mut agenda, &syms, p, l);
            }
            if let Some(n) = syms[l].next {
                push(&mut agenda, &syms, l, n);
            }
        }

        let mut out = Vec::new();
        let mut cur = if syms.is_empty() { None } else { Some(0) };
        while let Some(k) = cur {
            let piece = &norm[syms[k].start..syms[k].end];
            match self.lookup.get(piece) {
                Some(&id) => out.push(id),
                None => out.extend(piece.bytes().map(|b| self.bytes[b as usize])),
            }
            cur = syms[k].next;
        }
        out
    }

    /// Decode ids to text. Control pieces decode to nothing; byte pieces are reassembled.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some((p, _, kind)) = self.pieces.get(id as usize) else { continue };
            match kind {
                PieceKind::Control => {}
                PieceKind::Unknown => bytes.extend(" \u{2047} ".as_bytes()),
                PieceKind::Byte => bytes.push(u8::from_str_radix(&p[3..5], 16).unwrap_or(b'?')),
                _ => bytes.extend(p.replace(SPACE, " ").as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The UTF-8 bytes a single token contributes to decoded text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        match self.pieces.get(id as usize) {
            Some((p, _, PieceKind::Byte)) => vec![u8::from_str_radix(&p[3..5], 16).unwrap_or(b'?')],
            Some((_, _, PieceKind::Control)) | None => vec![],
            Some((p, _, _)) => p.replace(SPACE, " ").into_bytes(),
        }
    }
}

fn parse_piece(bytes: &[u8]) -> Result<(String, f32, PieceKind)> {
    let mut piece = String::new();
    let mut score = 0.0;
    let mut kind = PieceKind::Normal;
    let mut r = Proto(bytes);
    while let Some((field, value)) = r.next()? {
        match (field, value) {
            (1, Value::Bytes(b)) => piece = String::from_utf8_lossy(b).into_owned(),
            (2, Value::Fixed32(v)) => score = f32::from_bits(v),
            (3, Value::Varint(v)) => {
                kind = match v {
                    2 => PieceKind::Unknown,
                    3 => PieceKind::Control,
                    4 => PieceKind::UserDefined,
                    5 => PieceKind::Unused,
                    6 => PieceKind::Byte,
                    _ => PieceKind::Normal,
                }
            }
            _ => {}
        }
    }
    Ok((piece, score, kind))
}

/// Minimal protobuf wire-format reader.
struct Proto<'a>(&'a [u8]);

enum Value<'a> {
    Varint(u64),
    #[allow(dead_code)]
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> Proto<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first().ok_or_else(|| Error::Format("truncated varint".into()))?;
            self.0 = rest;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(Error::Format("varint too long".into()))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(Error::Format("truncated field".into()));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }

    fn next(&mut self) -> Result<Option<(u64, Value<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => Value::Fixed64(u64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            2 => {
                let n = self.varint()? as usize;
                Value::Bytes(self.take(n)?)
            }
            5 => Value::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            w => return Err(Error::Format(format!("unsupported protobuf wire type {w}"))),
        };
        Ok(Some((key >> 3, value)))
    }
}
