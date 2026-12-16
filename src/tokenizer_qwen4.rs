#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

pub const VOCAB_SIZE: usize = 248_320;
pub const NUM_BASE_TOKENS: usize = 248_044;

pub const TOK_ENDOFTEXT: u32 = 248_044;
pub const TOK_IM_START: u32 = 248_045;
pub const TOK_IM_END: u32 = 248_046;
pub const TOK_TOOL_CALL_OPEN: u32 = 248_058;
pub const TOK_TOOL_CALL_CLOSE: u32 = 248_059;
pub const TOK_TOOL_RESP_OPEN: u32 = 248_066;
pub const TOK_TOOL_RESP_CLOSE: u32 = 248_067;
pub const TOK_THINK_OPEN: u32 = 248_068;
pub const TOK_THINK_CLOSE: u32 = 248_069;

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push(((b & 0x0F) << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push(((c & 0x03) << 6) | d);
            }
        }
    }
    Some(out)
}

/// Pure-Rust zero-dependency Qwen4 `tiktoken.model` BPE Tokenizer (`248,044` base + `276` special = `248,320`).
pub struct Qwen4Tokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    bytes_to_id: HashMap<Vec<u8>, u32>,
    special_to_id: HashMap<String, u32>,
}

impl Qwen4Tokenizer {
    pub fn load_tiktoken(tiktoken_path: impl AsRef<Path>) -> io::Result<Self> {
        let raw_text = fs::read_to_string(tiktoken_path)?;
        let mut id_to_bytes = vec![Vec::new(); VOCAB_SIZE];
        let mut bytes_to_id = HashMap::with_capacity(NUM_BASE_TOKENS + 512);

        for line in raw_text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing base64 column in tiktoken.model",
                )
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing rank column in tiktoken.model",
                )
            })?;
            let rank: u32 = rank_str.parse().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid rank integer in tiktoken.model",
                )
            })?;
            let decoded = decode_base64(b64).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid base64 token in tiktoken.model",
                )
            })?;
            if (rank as usize) < VOCAB_SIZE {
                id_to_bytes[rank as usize] = decoded.clone();
            }
            bytes_to_id.insert(decoded, rank);
        }

        let specials: &[(u32, &str)] = &[
            (248044, "<|endoftext|>"),
            (248045, "<|im_start|>"),
            (248046, "<|im_end|>"),
            (248047, "<|object_ref_start|>"),
            (248048, "<|object_ref_end|>"),
            (248049, "<|box_start|>"),
            (248050, "<|box_end|>"),
            (248051, "<|quad_start|>"),
            (248052, "<|quad_end|>"),
            (248053, "<|vision_start|>"),
            (248054, "<|vision_end|>"),
            (248055, "<|vision_pad|>"),
            (248056, "<|image_pad|>"),
            (248057, "<|video_pad|>"),
            (248058, "<tool_call>"),
            (248059, "</tool_call>"),
            (248060, "<|fim_prefix|>"),
            (248061, "<|fim_middle|>"),
            (248062, "<|fim_suffix|>"),
            (248063, "<|fim_pad|>"),
            (248064, "<|repo_name|>"),
            (248065, "<|file_sep|>"),
            (248066, "<tool_response>"),
            (248067, "</tool_response>"),
            (248068, "<think>"),
            (248069, "</think>"),
            (248070, "<|audio_start|>"),
            (248071, "<|audio_end|>"),
            (248072, "<tts_pad>"),
            (248073, "<tts_text_bos>"),
            (248074, "<tts_text_eod>"),
            (248075, "<tts_text_bos_single>"),
            (248076, "<|audio_pad|>"),
        ];

        let mut special_to_id = HashMap::new();
        for &(id, text) in specials {
            id_to_bytes[id as usize] = text.as_bytes().to_vec();
            special_to_id.insert(text.to_string(), id);
        }
        for id in 248077..(VOCAB_SIZE as u32) {
            let s = format!("<|reserved_token_{id}|>");
            id_to_bytes[id as usize] = s.as_bytes().to_vec();
            special_to_id.insert(s, id);
        }

        Ok(Self {
            id_to_bytes,
            bytes_to_id,
            special_to_id,
        })
    }

    #[inline]
    pub fn is_stop_token(tok: u32) -> bool {
        tok == TOK_IM_END || tok == TOK_ENDOFTEXT
    }

    #[inline]
    pub fn token_bytes(&self, tok: u32) -> &[u8] {
        self.id_to_bytes
            .get(tok as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn decode_tokens(&self, tokens: &[u32]) -> String {
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            raw.extend_from_slice(self.token_bytes(t));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Exact lowest-rank byte-pair merge (`tiktoken` BPE rule) on a single pre-tokenized byte piece.
    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.bytes_to_id.get(piece) {
            out.push(id);
            return;
        }
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
        while parts.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..(parts.len() - 1) {
                let merged = &piece[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.bytes_to_id.get(merged) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            parts[best_idx].1 = parts[best_idx + 1].1;
            parts.remove(best_idx + 1);
        }
        for (s, e) in parts {
            if let Some(&id) = self.bytes_to_id.get(&piece[s..e]) {
                out.push(id);
            }
        }
    }

    /// Pre-tokenizes UTF-8 text following `Qwen4Tokenizer.pat_str`:
    /// - Contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
    /// - `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` (optional leading space/punct + letters/combining marks)
    /// - Single digits `\p{N}` (Qwen4 splits every digit individually!)
    /// - ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` (punctuation runs + optional trailing newlines)
    /// - Newline / whitespace runs
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let n = chars.len();
        let byte_at = |ci: usize| -> usize {
            if ci < n {
                chars[ci].0
            } else {
                text.len()
            }
        };
        let is_letter_or_mark = |c: char| -> bool {
            c.is_alphabetic()
                || ('\u{0300}'..='\u{036F}').contains(&c)
                || ('\u{1AB0}'..='\u{1AFF}').contains(&c)
                || ('\u{1DC0}'..='\u{1DFF}').contains(&c)
                || ('\u{20D0}'..='\u{20FF}').contains(&c)
                || ('\u{FE20}'..='\u{FE2F}').contains(&c)
        };
        let is_digit = |c: char| -> bool { c.is_numeric() };
        let is_newline = |c: char| -> bool { c == '\r' || c == '\n' };

        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut i = 0usize;
        while i < n {
            let c = chars[i].1;

            // 1) English contractions `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
            if c == '\'' && i + 1 < n {
                let c1 = chars[i + 1].1.to_ascii_lowercase();
                if i + 2 < n {
                    let c2 = chars[i + 2].1.to_ascii_lowercase();
                    if (c1 == 'r' && c2 == 'e')
                        || (c1 == 'v' && c2 == 'e')
                        || (c1 == 'l' && c2 == 'l')
                    {
                        self.bpe_encode_piece(
                            &text.as_bytes()[byte_at(i)..byte_at(i + 3)],
                            &mut out,
                        );
                        i += 3;
                        continue;
                    }
                }
                if matches!(c1, 's' | 't' | 'm' | 'd') {
                    self.bpe_encode_piece(&text.as_bytes()[byte_at(i)..byte_at(i + 2)], &mut out);
                    i += 2;
                    continue;
                }
            }

            // 2) Single digit `\p{N}`
            if is_digit(c) {
                self.bpe_encode_piece(&text.as_bytes()[byte_at(i)..byte_at(i + 1)], &mut out);
                i += 1;
                continue;
            }

            // 3) Letters/marks `[\p{L}\p{M}]+`, OR `[^\r\n\p{L}\p{N}][\p{L}\p{M}]+`
            if is_letter_or_mark(c)
                || (!is_newline(c)
                    && !is_digit(c)
                    && i + 1 < n
                    && is_letter_or_mark(chars[i + 1].1))
            {
                let start = i;
                i += 1;
                while i < n && is_letter_or_mark(chars[i].1) {
                    i += 1;
                }
                self.bpe_encode_piece(&text.as_bytes()[byte_at(start)..byte_at(i)], &mut out);
                continue;
            }

            // 4) ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
            if (c == ' '
                && i + 1 < n
                && !chars[i + 1].1.is_whitespace()
                && !is_letter_or_mark(chars[i + 1].1)
                && !is_digit(chars[i + 1].1))
                || (!c.is_whitespace() && !is_letter_or_mark(c) && !is_digit(c))
            {
                let start = i;
                if c == ' ' {
                    i += 1;
                }
                while i < n
                    && !chars[i].1.is_whitespace()
                    && !is_letter_or_mark(chars[i].1)
                    && !is_digit(chars[i].1)
                {
                    i += 1;
                }
                while i < n && is_newline(chars[i].1) {
                    i += 1;
                }
                self.bpe_encode_piece(&text.as_bytes()[byte_at(start)..byte_at(i)], &mut out);
                continue;
            }

            // 5) Whitespace & newline runs (`\s*[\r\n]+` | `\s+(?!\S)` | `\s+`)
            if c.is_whitespace() {
                let start = i;
                let mut j = i;
                while j < n && chars[j].1.is_whitespace() {
                    j += 1;
                }
                // Check if the whitespace run contains any `\r` or `\n` up to the last newline
                let mut last_nl = None;
                for k in start..j {
                    if is_newline(chars[k].1) {
                        last_nl = Some(k);
                    }
                }
                if let Some(nl_idx) = last_nl {
                    i = nl_idx + 1;
                } else if j < n && (j - start) > 1 {
                    // `\s+(?!\S)` leaves the final space before a non-whitespace char so rule 3/4 can attach ` word`!
                    i = j - 1;
                } else {
                    i = j;
                }
                self.bpe_encode_piece(&text.as_bytes()[byte_at(start)..byte_at(i)], &mut out);
                continue;
            }

            self.bpe_encode_piece(&text.as_bytes()[byte_at(i)..byte_at(i + 1)], &mut out);
            i += 1;
        }
        out
    }

    /// Formats a user prompt using the exact `Qwen4ChatEncoder` (`encoding_qwen4.py`) protocol!
    /// `reasoning_effort`: `"off"` (prefills empty `<think></think>` for instant direct response)
    /// or `"low"` / `"high"` (leaves `<think>` open for chain-of-thought reasoning).
    pub fn encode_chat_prompt(&self, user_prompt: &str, reasoning_effort: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(user_prompt.len() / 2 + 32);

        // `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`
        ids.push(TOK_IM_START);
        ids.extend(self.encode_ordinary(&format!(
            "system\nReasoning effort is set to {reasoning_effort}."
        )));
        ids.push(TOK_IM_END);
        ids.extend(self.encode_ordinary("\n"));

        // `<|im_start|>user\n{user_prompt}<|im_end|>\n`
        ids.push(TOK_IM_START);
        ids.extend(self.encode_ordinary("user\n"));
        ids.extend(self.encode_ordinary(user_prompt));
        ids.push(TOK_IM_END);
        ids.extend(self.encode_ordinary("\n"));

        // `<|im_start|>assistant\n<think>` (+ `</think>` when `reasoning_effort == "off"`)
        ids.push(TOK_IM_START);
        ids.extend(self.encode_ordinary("assistant\n"));
        ids.push(TOK_THINK_OPEN);
        if reasoning_effort == "off" {
            ids.push(TOK_THINK_CLOSE);
        }
        ids
    }
}

/// Streaming UTF-8 decoder so multi-byte Vietnamese diacritics split across BPE tokens
/// render cleanly in real time without `U+FFFD` replacement glitches.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(unsafe {
                        std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                    });
                    self.pending.drain(..valid_up_to);
                }
                // If `error_len().is_some()`, skip invalid byte rather than stalling forever
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    self.pending.drain(..err_len.min(self.pending.len()));
                }
                out
            }
        }
    }
}
