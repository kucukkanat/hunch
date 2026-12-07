//! Byte-level grammar for Needle's answer JSON, compiled from tool / task schemas.
//!
//! The answer is a compact JSON array of calls, `[{"name":"tool","arguments":{...}}]`. The
//! [`Matcher`] is a small pushdown automaton over bytes: keys come in schema order (optional
//! ones may be skipped), values are typed, enums and booleans are closed sets, strings can be
//! required to quote the input ("grounded"), and arrays and numbers are bounded. No whitespace.
//!
//! Containers push their next child as soon as it is determined, so when a value is a closed
//! set its options are visible ([`Matcher::branch`]) before its first byte: the decoder scores
//! them there. [`TokenTrie`] turns a matcher state into the vocabulary tokens that keep it valid.

use serde_json::Value;
use std::rc::Rc;

/// Value types the grammar understands.
#[derive(Debug, Clone, PartialEq)]
pub enum Ty {
    /// Free string, at most `max` bytes of JSON-escaped content.
    Str { max: usize },
    /// Non-empty string that must be a substring of `source` (its JSON-escaped form).
    Grounded { source: Rc<Vec<u8>>, max: usize },
    /// Closed set of JSON literals (`"a"`, `1`, `true`, ...), as compact JSON text.
    Enum(Rc<Vec<Vec<u8>>>),
    Integer,
    Number,
    Bool,
    Null,
    Array { item: Rc<Ty>, min: usize, max: usize },
    Object(Rc<Vec<Prop>>),
    /// One call `{"name":..,"arguments":{..}}` to one of these tools.
    Call(Rc<Vec<ToolSpec>>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Prop {
    pub name: String,
    pub ty: Ty,
    pub required: bool,
}

/// One tool the model may call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub args: Ty,
}

pub const MAX_STRING: usize = 512;
pub const MAX_ITEMS: usize = 64;
const MAX_NUMBER: usize = 20;

impl Ty {
    /// Compile a JSON-schema property (canonical or raw) into a grammar type.
    pub fn from_schema(v: &Value) -> Ty {
        if let Some(e) = v.get("enum").and_then(Value::as_array) {
            return Ty::Enum(Rc::new(e.iter().map(|x| serde_json::to_vec(x).unwrap()).collect()));
        }
        if let Some(c) = v.get("const") {
            return Ty::Enum(Rc::new(vec![serde_json::to_vec(c).unwrap()]));
        }
        let ty = match v.get("type") {
            Some(Value::String(s)) => s.as_str(),
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).find(|s| *s != "null").unwrap_or("string"),
            _ if v.get("properties").is_some() => "object",
            _ => "string",
        };
        let usize_of = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        match ty {
            "integer" => Ty::Integer,
            "number" => Ty::Number,
            "boolean" => Ty::Bool,
            "null" => Ty::Null,
            "array" => Ty::Array {
                item: Rc::new(v.get("items").map(Ty::from_schema).unwrap_or(Ty::Str { max: MAX_STRING })),
                min: usize_of("minItems").unwrap_or(0),
                max: usize_of("maxItems").unwrap_or(MAX_ITEMS).min(MAX_ITEMS),
            },
            "object" | "dict" => Ty::object_from_schema(v),
            _ => Ty::Str { max: usize_of("maxLength").unwrap_or(MAX_STRING).min(MAX_STRING) },
        }
    }

    /// An object type from a schema with `properties` / `required`.
    pub fn object_from_schema(v: &Value) -> Ty {
        let required: Vec<&str> = v
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let props = v
            .get("properties")
            .and_then(Value::as_object)
            .map(|p| {
                p.iter()
                    .map(|(k, s)| Prop { name: k.clone(), ty: Ty::from_schema(s), required: required.contains(&k.as_str()) })
                    .collect()
            })
            .unwrap_or_default();
        Ty::Object(Rc::new(props))
    }

    /// The calls array for these tools: `[call, ...]` with `min..=max` calls.
    pub fn calls(tools: &[Value], min: usize, max: usize) -> Ty {
        let specs = tools
            .iter()
            .map(|t| {
                let t = t.get("function").unwrap_or(t);
                ToolSpec {
                    name: t.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                    args: t.get("parameters").map(Ty::object_from_schema).unwrap_or(Ty::Object(Rc::new(vec![]))),
                }
            })
            .collect();
        Ty::Array { item: Rc::new(Ty::Call(Rc::new(specs))), min, max }
    }
}

/// What a closed set of options is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnumRole {
    /// A value: an enum, boolean or const.
    Value,
    /// Which optional key comes next.
    Key,
    /// Which tool a call names.
    ToolName,
}

#[derive(Debug, Clone)]
enum Frame {
    Lit { bytes: Rc<Vec<u8>>, pos: usize },
    Enum { opts: Rc<Vec<Vec<u8>>>, alive: Vec<usize>, pos: usize, done: Option<usize>, role: EnumRole },
    Str { open: bool, len: usize, max: usize, esc: u8, ground: Option<(Rc<Vec<u8>>, Vec<usize>)> },
    Num { int: bool, buf: Vec<u8> },
    Array { item: Rc<Ty>, min: usize, max: usize, count: usize, stage: Arr, running: bool },
    Object { props: Rc<Vec<Prop>>, next: usize, cur: usize, stage: Obj, running: bool },
    Call { tools: Rc<Vec<ToolSpec>>, stage: u8, chosen: usize, running: bool },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arr {
    Open,
    First,
    NeedItem,
    After,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Obj {
    Open,
    First,
    Key,
    Value,
    After,
}

enum Act {
    Consume,
    ConsumePop(Option<usize>),
    Reprocess(Option<usize>),
    Push(Frame),
    Reject,
}

/// Incremental byte matcher. Cheap to clone: frames share their schema data.
#[derive(Debug, Clone)]
pub struct Matcher {
    stack: Vec<(u64, Frame)>,
    serial: u64,
    /// Object keys (and tool names) down to the current value, for labelling decisions.
    path: Vec<String>,
}

impl Matcher {
    pub fn new(ty: &Ty) -> Self {
        let mut m = Matcher { stack: vec![], serial: 0, path: vec![] };
        m.push(frame_for(ty));
        m.eager();
        m
    }

    fn push(&mut self, f: Frame) {
        self.serial += 1;
        self.stack.push((self.serial, f));
    }

    /// The whole value has been matched.
    pub fn is_complete(&self) -> bool {
        self.stack.is_empty()
    }

    /// When the next bytes choose among several options: the choosing frame's id, its role and
    /// the options still possible (compact JSON text, key literals for [`EnumRole::Key`]). A
    /// frame may already have consumed a shared prefix (a token can run past a value's end into
    /// the next one's opening quote).
    pub fn branch(&self) -> Option<(u64, EnumRole, Vec<Vec<u8>>)> {
        match self.stack.last() {
            Some((id, Frame::Enum { opts, alive, role, .. })) if alive.len() > 1 => {
                Some((*id, *role, alive.iter().map(|&i| opts[i].clone()).collect()))
            }
            _ => None,
        }
    }

    /// Restrict the branching frame to its `k`-th option (as listed by [`Matcher::branch`]).
    pub fn restrict(&mut self, k: usize) {
        if let Some((_, Frame::Enum { alive, .. })) = self.stack.last_mut() {
            let keep = alive[k];
            alive.retain(|&i| i == keep);
        }
    }

    /// Whether the frame with this id is still being matched.
    pub fn alive(&self, id: u64) -> bool {
        self.stack.iter().any(|(s, _)| *s == id)
    }

    /// Keys down to the value being matched.
    pub fn path(&self) -> &[String] {
        &self.path
    }

    /// Feed bytes; false if any byte is rejected (the matcher is then unspecified).
    pub fn feed_all(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.feed(b))
    }

    pub fn feed(&mut self, b: u8) -> bool {
        loop {
            let Some((_, top)) = self.stack.last_mut() else { return false };
            match step(top, b) {
                Act::Consume => {
                    self.eager();
                    return true;
                }
                Act::Reject => return false,
                Act::Push(f) => {
                    self.push(f);
                    self.eager();
                }
                Act::ConsumePop(choice) => {
                    self.pop(choice);
                    return true;
                }
                Act::Reprocess(choice) => self.pop(choice),
            }
        }
    }

    fn pop(&mut self, mut choice: Option<usize>) {
        loop {
            self.stack.pop();
            let Some((_, parent)) = self.stack.last_mut() else { return };
            if !child_done(parent, choice, &mut self.path) {
                break;
            }
            // The parent finished with this child: pop it too.
            choice = None;
        }
        self.eager();
    }

    fn eager(&mut self) {
        loop {
            let Some((_, top)) = self.stack.last_mut() else { return };
            match eager_child(top, &mut self.path) {
                Some(f) => self.push(f),
                None => return,
            }
        }
    }

    /// Room left in a free (non-grounded) string being matched, if that is the state.
    fn plain_string_room(&self) -> Option<usize> {
        match self.stack.last() {
            Some((_, Frame::Str { open: true, len, max, esc: 0, ground: None })) => Some(max - len),
            _ => None,
        }
    }
}

fn frame_for(ty: &Ty) -> Frame {
    match ty {
        Ty::Str { max } => Frame::Str { open: false, len: 0, max: *max, esc: 0, ground: None },
        Ty::Grounded { source, max } => {
            Frame::Str { open: false, len: 0, max: *max, esc: 0, ground: Some((source.clone(), (0..source.len()).collect())) }
        }
        Ty::Enum(opts) => enum_frame(opts.clone(), EnumRole::Value),
        Ty::Integer => Frame::Num { int: true, buf: vec![] },
        Ty::Number => Frame::Num { int: false, buf: vec![] },
        Ty::Bool => enum_frame(Rc::new(vec![b"true".to_vec(), b"false".to_vec()]), EnumRole::Value),
        Ty::Null => lit("null"),
        Ty::Array { item, min, max } => {
            Frame::Array { item: item.clone(), min: *min, max: *max, count: 0, stage: Arr::Open, running: false }
        }
        Ty::Object(props) => Frame::Object { props: props.clone(), next: 0, cur: 0, stage: Obj::Open, running: false },
        Ty::Call(tools) => Frame::Call { tools: tools.clone(), stage: 0, chosen: 0, running: false },
    }
}

fn enum_frame(opts: Rc<Vec<Vec<u8>>>, role: EnumRole) -> Frame {
    let alive = (0..opts.len()).collect();
    Frame::Enum { opts, alive, pos: 0, done: None, role }
}

fn lit(s: &str) -> Frame {
    Frame::Lit { bytes: Rc::new(s.as_bytes().to_vec()), pos: 0 }
}

/// Candidate property indices for the next key: from `next` through the first required one.
fn key_candidates(props: &[Prop], next: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, p) in props.iter().enumerate().skip(next) {
        out.push(i);
        if p.required {
            break;
        }
    }
    out
}

fn required_left(props: &[Prop], next: usize) -> bool {
    props[next.min(props.len())..].iter().any(|p| p.required)
}

/// Enum of key literals `"name":` for the next property.
fn key_frame(props: &[Prop], next: usize) -> Frame {
    let opts = key_candidates(props, next)
        .iter()
        .map(|&i| {
            let mut k = serde_json::to_vec(&props[i].name).unwrap();
            k.push(b':');
            k
        })
        .collect();
    enum_frame(Rc::new(opts), EnumRole::Key)
}

fn step(f: &mut Frame, b: u8) -> Act {
    match f {
        Frame::Lit { bytes, pos } => {
            if bytes.get(*pos) != Some(&b) {
                return Act::Reject;
            }
            *pos += 1;
            if *pos == bytes.len() { Act::ConsumePop(None) } else { Act::Consume }
        }
        Frame::Enum { opts, alive, pos, done, .. } => {
            let next: Vec<usize> = alive.iter().copied().filter(|&i| opts[i].get(*pos) == Some(&b)).collect();
            if next.is_empty() {
                return match done.take() {
                    Some(i) => Act::Reprocess(Some(i)),
                    None => Act::Reject,
                };
            }
            *pos += 1;
            *alive = next;
            let complete = alive.iter().copied().find(|&i| opts[i].len() == *pos);
            let longer = alive.iter().any(|&i| opts[i].len() > *pos);
            match (complete, longer) {
                (Some(i), false) => Act::ConsumePop(Some(i)),
                (c, _) => {
                    *done = c;
                    Act::Consume
                }
            }
        }
        Frame::Str { open, len, max, esc, ground } => {
            if !*open {
                if b != b'"' {
                    return Act::Reject;
                }
                *open = true;
                return Act::Consume;
            }
            if *esc == 0 && b == b'"' {
                if ground.is_some() && *len == 0 {
                    return Act::Reject;
                }
                return Act::ConsumePop(None);
            }
            if *len >= *max || b < 0x20 {
                return Act::Reject;
            }
            match *esc {
                0 if b == b'\\' => *esc = 1,
                0 => {}
                1 => {
                    *esc = match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => 0,
                        b'u' => 2,
                        _ => return Act::Reject,
                    }
                }
                _ => {
                    if !b.is_ascii_hexdigit() {
                        return Act::Reject;
                    }
                    *esc = if *esc == 5 { 0 } else { *esc + 1 };
                }
            }
            if let Some((src, starts)) = ground {
                let l = *len;
                starts.retain(|&s| src.get(s + l) == Some(&b));
                if starts.is_empty() {
                    return Act::Reject;
                }
            }
            *len += 1;
            Act::Consume
        }
        Frame::Num { int, buf } => {
            if buf.len() < MAX_NUMBER {
                buf.push(b);
                if num_prefix_ok(buf, *int) {
                    return Act::Consume;
                }
                buf.pop();
            }
            if num_complete(buf) { Act::Reprocess(None) } else { Act::Reject }
        }
        Frame::Array { item, min, max, count, stage, .. } => match stage {
            Arr::Open => {
                if b != b'[' {
                    return Act::Reject;
                }
                *stage = Arr::First;
                Act::Consume
            }
            Arr::First => {
                if b == b']' && *min == 0 {
                    return Act::ConsumePop(None);
                }
                if *max == 0 {
                    return Act::Reject;
                }
                *count += 1;
                *stage = Arr::After;
                Act::Push(frame_for(item))
            }
            Arr::After => match b {
                b',' if *count < *max => {
                    *stage = Arr::NeedItem;
                    Act::Consume
                }
                b']' if *count >= *min => Act::ConsumePop(None),
                _ => Act::Reject,
            },
            Arr::NeedItem => Act::Reject,
        },
        Frame::Object { props, next, stage, .. } => match stage {
            Obj::Open => {
                if b != b'{' {
                    return Act::Reject;
                }
                *stage = Obj::First;
                Act::Consume
            }
            Obj::First | Obj::After => {
                if b == b'}' && !required_left(props, *next) {
                    return Act::ConsumePop(None);
                }
                if key_candidates(props, *next).is_empty() {
                    return Act::Reject;
                }
                if *stage == Obj::After {
                    if b != b',' {
                        return Act::Reject;
                    }
                    *stage = Obj::Key;
                    return Act::Consume;
                }
                *stage = Obj::Key;
                Act::Push(key_frame(props, *next))
            }
            Obj::Key | Obj::Value => Act::Reject,
        },
        Frame::Call { .. } => Act::Reject,
    }
}

/// Push the next child as soon as it is determined.
fn eager_child(f: &mut Frame, path: &mut Vec<String>) -> Option<Frame> {
    match f {
        Frame::Array { item, min, count, stage, running, .. } => {
            if *running {
                return None;
            }
            let need = *stage == Arr::NeedItem || (*stage == Arr::First && *min > 0);
            if !need {
                return None;
            }
            *count += 1;
            *stage = Arr::After;
            *running = true;
            Some(frame_for(item))
        }
        Frame::Object { props, next, cur, stage, running } => {
            if *running {
                return None;
            }
            match stage {
                Obj::First if required_left(props, *next) => {
                    *stage = Obj::Key;
                    *running = true;
                    Some(key_frame(props, *next))
                }
                Obj::Key => {
                    *running = true;
                    Some(key_frame(props, *next))
                }
                Obj::Value => {
                    *running = true;
                    path.push(props[*cur].name.clone());
                    Some(frame_for(&props[*cur].ty))
                }
                _ => None,
            }
        }
        Frame::Call { tools, stage, chosen, running } => {
            if *running || *stage >= 5 {
                return None;
            }
            *running = true;
            Some(match *stage {
                0 => lit("{\"name\":"),
                1 => enum_frame(
                    Rc::new(tools.iter().map(|t| serde_json::to_vec(&t.name).unwrap()).collect()),
                    EnumRole::ToolName,
                ),
                2 => lit(",\"arguments\":"),
                3 => {
                    path.push(tools[*chosen].name.clone());
                    frame_for(&tools[*chosen].args)
                }
                _ => lit("}"),
            })
        }
        _ => None,
    }
}

/// A child of `parent` completed. Returns true if the parent is now complete too.
fn child_done(parent: &mut Frame, choice: Option<usize>, path: &mut Vec<String>) -> bool {
    match parent {
        Frame::Array { running, .. } => {
            *running = false;
            false
        }
        Frame::Object { props, next, cur, stage, running } => {
            *running = false;
            match stage {
                Obj::Key => {
                    let i = key_candidates(props, *next)[choice.unwrap_or(0)];
                    *cur = i;
                    *next = i + 1;
                    *stage = Obj::Value;
                }
                Obj::Value => {
                    path.pop();
                    *stage = Obj::After;
                }
                _ => {}
            }
            false
        }
        Frame::Call { stage, chosen, running, .. } => {
            *running = false;
            match *stage {
                1 => *chosen = choice.unwrap_or(0),
                3 => {
                    path.pop();
                }
                _ => {}
            }
            *stage += 1;
            *stage >= 5
        }
        _ => false,
    }
}

/// Whether `s` is a prefix of a JSON number (an integer if `int`).
fn num_prefix_ok(s: &[u8], int: bool) -> bool {
    let mut i = 0;
    if s.first() == Some(&b'-') {
        i += 1;
    }
    if i == s.len() {
        return true;
    }
    if s[i] == b'0' {
        i += 1;
    } else if s[i].is_ascii_digit() {
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return false;
    }
    if i == s.len() {
        return true;
    }
    if int {
        return false;
    }
    if s[i] == b'.' {
        i += 1;
        let st = i;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        if i == s.len() {
            return true;
        }
        if i == st {
            return false;
        }
    }
    if s[i] == b'e' || s[i] == b'E' {
        i += 1;
        if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
            i += 1;
        }
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
    }
    i == s.len()
}

fn num_complete(s: &[u8]) -> bool {
    s.last().is_some_and(u8::is_ascii_digit)
}

/// Byte trie over the vocabulary, for computing which tokens a matcher accepts next.
pub struct TokenTrie {
    /// node -> children `(byte, node)`.
    children: Vec<Vec<(u8, u32)>>,
    /// node -> token ids ending here.
    ends: Vec<Vec<u32>>,
    /// Tokens of plain string content (no `"`, `\`, control bytes), with their byte lengths.
    plain: Vec<(u32, usize)>,
    /// node -> some token below it (excluding the node's own byte) contains a special byte.
    special_below: Vec<bool>,
}

fn special(b: u8) -> bool {
    b == b'"' || b == b'\\' || b < 0x20
}

impl TokenTrie {
    /// `tokens[id]` holds the token's bytes, or `None` for tokens never allowed inside JSON.
    pub fn new(tokens: &[Option<Vec<u8>>]) -> Self {
        let mut children: Vec<Vec<(u8, u32)>> = vec![vec![]];
        let mut ends: Vec<Vec<u32>> = vec![vec![]];
        let mut plain = Vec::new();
        for (id, t) in tokens.iter().enumerate() {
            let Some(bytes) = t.as_ref().filter(|b| !b.is_empty()) else { continue };
            let mut node = 0usize;
            for &b in bytes {
                node = match children[node].iter().find(|(c, _)| *c == b) {
                    Some(&(_, n)) => n as usize,
                    None => {
                        children.push(vec![]);
                        ends.push(vec![]);
                        let n = children.len() - 1;
                        children[node].push((b, n as u32));
                        n
                    }
                };
            }
            ends[node].push(id as u32);
            if !bytes.iter().any(|&b| special(b)) {
                plain.push((id as u32, bytes.len()));
            }
        }
        // Children are created after parents, so a reverse sweep sees every child first.
        let mut special_below = vec![false; children.len()];
        for n in (0..children.len()).rev() {
            special_below[n] = children[n].iter().any(|&(b, c)| special(b) || special_below[c as usize]);
        }
        Self { children, ends, plain, special_below }
    }

    /// Token ids whose bytes the matcher accepts.
    pub fn allowed(&self, m: &Matcher) -> Vec<u32> {
        let mut out = Vec::new();
        match m.plain_string_room() {
            // Inside a free string, plain tokens are valid up to the length cap; only tokens
            // containing a quote, backslash or control byte need simulating.
            Some(room) => {
                out.extend(self.plain.iter().filter(|(_, l)| *l <= room).map(|(id, _)| *id));
                self.walk_special(0, m, &mut out);
            }
            None => self.walk(0, m, &mut out),
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn walk(&self, node: usize, m: &Matcher, out: &mut Vec<u32>) {
        for &(b, child) in &self.children[node] {
            let mut mm = m.clone();
            if mm.feed(b) {
                out.extend(&self.ends[child as usize]);
                self.walk(child as usize, &mm, out);
            }
        }
    }

    /// Like `walk`, but only collects tokens with a special byte on the path.
    fn walk_special(&self, node: usize, m: &Matcher, out: &mut Vec<u32>) {
        for &(b, child) in &self.children[node] {
            if !special(b) && !self.special_below[child as usize] {
                continue;
            }
            let mut mm = m.clone();
            if !mm.feed(b) {
                continue;
            }
            if special(b) {
                out.extend(&self.ends[child as usize]);
                self.walk(child as usize, &mm, out);
            } else {
                self.walk_special(child as usize, &mm, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn accepts(ty: &Ty, s: &str) -> bool {
        let mut m = Matcher::new(ty);
        m.feed_all(s.as_bytes()) && m.is_complete()
    }

    #[test]
    fn calls_grammar() {
        let tools = vec![json!({"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}})];
        let ty = Ty::calls(&tools, 0, 4);
        assert!(accepts(&ty, r#"[]"#));
        assert!(accepts(&ty, r#"[{"name":"get_weather","arguments":{"city":"Lagos"}}]"#));
        assert!(accepts(&ty, r#"[{"name":"get_weather","arguments":{"city":"Lagos","unit":"c"}}]"#));
        assert!(!accepts(&ty, r#"[{"name":"get_weather","arguments":{"unit":"c"}}]"#), "required key");
        assert!(!accepts(&ty, r#"[{"name":"get_weather","arguments":{"city":"Lagos","unit":"k"}}]"#), "enum");
        assert!(!accepts(&ty, r#"[{"name":"nope","arguments":{}}]"#), "tool name");
        assert!(!accepts(&ty, r#"[{"name":"get_weather","arguments":{"city":"Lagos"}} ]"#), "whitespace");
        let two = r#"[{"name":"get_weather","arguments":{"city":"A"}},{"name":"get_weather","arguments":{"city":"B"}}]"#;
        assert!(accepts(&ty, two));
        assert!(!accepts(&Ty::calls(&tools, 1, 1), "[]"));
        assert!(!accepts(&Ty::calls(&tools, 1, 1), two));
    }

    #[test]
    fn values() {
        assert!(accepts(&Ty::Integer, "-12") == false, "needs a delimiter to finish");
        let obj = Ty::object_from_schema(&json!({"properties": {"n": {"type": "integer"}, "x": {"type": "number"},
            "b": {"type": "boolean"}, "a": {"type": "array", "items": {"type": "integer"}, "maxItems": 2}}, "required": ["n", "x", "b", "a"]}));
        assert!(accepts(&obj, r#"{"n":-12,"x":3.5e-2,"b":true,"a":[1,20]}"#));
        assert!(!accepts(&obj, r#"{"n":1.5,"x":3,"b":true,"a":[]}"#));
        assert!(!accepts(&obj, r#"{"n":1,"x":3,"b":true,"a":[1,2,3]}"#));
        assert!(!accepts(&obj, r#"{"n":01,"x":3,"b":true,"a":[]}"#));
        let e = Ty::from_schema(&json!({"type": "integer", "enum": [1, 10, 100]}));
        let o = Ty::Object(Rc::new(vec![Prop { name: "v".into(), ty: e, required: true }]));
        assert!(accepts(&o, r#"{"v":10}"#) && accepts(&o, r#"{"v":1}"#) && !accepts(&o, r#"{"v":2}"#));
        assert!(accepts(&Ty::Str { max: 10 }, r#""a\"bé""#));
    }

    #[test]
    fn grounded() {
        let src = Rc::new(br#"Ana Lima paid $40 to Bob"#.to_vec());
        let ty = Ty::Array { item: Rc::new(Ty::Grounded { source: src, max: 64 }), min: 0, max: 4 };
        assert!(accepts(&ty, r#"["Ana Lima","Bob"]"#));
        assert!(!accepts(&ty, r#"["Ana Smith"]"#));
        assert!(!accepts(&ty, r#"[""]"#));
    }

    #[test]
    fn branches_are_visible() {
        let tools = vec![json!({"name": "a", "parameters": {"properties": {"k": {"type": "boolean"}}, "required": ["k"]}}),
                         json!({"name": "b", "parameters": {}})];
        let mut m = Matcher::new(&Ty::calls(&tools, 1, 1));
        assert!(m.feed_all(b"[{\"name\":"));
        let (_, role, opts) = m.branch().expect("tool name branch");
        assert_eq!(role, EnumRole::ToolName);
        assert_eq!(opts, vec![b"\"a\"".to_vec(), b"\"b\"".to_vec()]);
        assert!(m.feed_all(b"\"a\",\"arguments\":{\"k\":"));
        let (_, role, _) = m.branch().expect("bool branch");
        assert_eq!(role, EnumRole::Value);
        assert_eq!(m.path(), &["a".to_string(), "k".to_string()]);
    }
}
