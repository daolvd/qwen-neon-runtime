//! 3D Interleaved M-RoPE (`IMRoPE-64`, `mrope_section = [11, 11, 10]`) coordinate planner
//! for Qwen4-35B-A3B multimodal sequences (text + 1 or multiple images).

use crate::tokenizer_qwen4::{TOK_IM_END, TOK_IM_START, TOK_THINK_CLOSE, TOK_THINK_OPEN};

use super::ocr::OcrResult;

pub const TOK_VISION_START: u32 = 248_053;
pub const TOK_VISION_END: u32 = 248_054;
pub const TOK_IMAGE_PAD: u32 = 248_056;

/// One encoded image ready for multimodal LLM injection.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub orig_w: usize,
    pub orig_h: usize,
    pub resized_w: usize,
    pub resized_h: usize,
    pub merged_h: usize,
    pub merged_w: usize,
    /// Visual embeddings `[merged_h * merged_w, 2048]` (`f32`) matching `HIDDEN_SIZE`.
    pub embeddings: Vec<[f32; 2048]>,
    pub preprocess_ms: f64,
    pub vit_gpu_ms: f64,
    pub vit_wall_ms: f64,
}

impl EncodedImage {
    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.embeddings.len()
    }
}

/// Complete tokenized multimodal prompt with per-token 3D M-RoPE `(T, H, W, 0)` coordinates
/// and sparse visual embedding overrides (at every `<|image_pad|>` position).
#[derive(Clone, Debug)]
pub struct MultimodalPrompt {
    pub token_ids: Vec<u32>,
    /// Exact `(T, H, W, 0)` M-RoPE coordinate per token in `token_ids`.
    pub pos_thw: Vec<[u32; 4]>,
    /// Visual embedding override aligned 1-to-1 with `token_ids` (`None` = text token, `Some(idx)` = index in `visual_embs`).
    pub visual_slot: Vec<Option<usize>>,
    /// Flattened pool of all visual embeddings across all attached images.
    pub visual_embs: Vec<[f32; 2048]>,
    /// Signed delta `next_rope_pos - token_ids.len()` so post-image decode tokens continue seamlessly
    /// at `rope_pos = (logical_pos as i32 + rope_pos_delta) as u32` (`0` for text-only!).
    pub rope_pos_delta: i32,
    pub has_vision: bool,
}

/// Returns which M-RoPE axis (`0=T`, `1=H`, `2=W`) owns rotary pair `pair_idx ∈ 0..32`
/// under Qwen4's interleaved `mrope_section = [11, 11, 10]` (`11 + 11 + 10 = 32` pairs = `64` dims).
#[cfg(test)]
#[inline]
pub const fn mrope_axis_for_pair(pair_idx: usize) -> usize {
    // Interleaved layout:
    // T: {0,3,6,9,12,15,18,21,24,27,30} (11 pairs)
    // H: {1,4,7,10,13,16,19,22,25,28,31} (11 pairs)
    // W: {2,5,8,11,14,17,20,23,26,29}    (10 pairs)
    pair_idx % 3
}

/// Formats non-empty ANE OCR results into a structured, layout-preserving context block
/// injected right after `<|vision_end|>` (in Hybrid mode) or before the user query (in OCR mode).
pub fn format_ocr_context_block(ocr_results: &[OcrResult]) -> String {
    let mut out = String::new();
    for (idx, res) in ocr_results.iter().enumerate() {
        let trimmed = res.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        if res.orig_w > 0 && res.orig_h > 0 {
            out.push_str(&format!(
                "[OCR trích xuất chính xác từ ảnh #{} ({}x{})]\n{}\n[/OCR]",
                idx + 1,
                res.orig_w,
                res.orig_h,
                trimmed
            ));
        } else {
            out.push_str(&format!(
                "[OCR trích xuất chính xác từ ảnh #{}]\n{}\n[/OCR]",
                idx + 1,
                trimmed
            ));
        }
    }
    out
}

fn push_user_multimodal_body(
    tokenizer: &crate::tokenizer_qwen4::Qwen4Tokenizer,
    user_text: &str,
    images: &[EncodedImage],
    ocr_results: &[OcrResult],
    token_ids: &mut Vec<u32>,
    pos_thw: &mut Vec<[u32; 4]>,
    visual_slot: &mut Vec<Option<usize>>,
    visual_embs: &mut Vec<[f32; 2048]>,
    cur_pos: &mut u32,
) {
    let push_text = |toks: &[u32],
                     token_ids: &mut Vec<u32>,
                     pos_thw: &mut Vec<[u32; 4]>,
                     visual_slot: &mut Vec<Option<usize>>,
                     cur_pos: &mut u32| {
        for &t in toks {
            token_ids.push(t);
            pos_thw.push([*cur_pos, *cur_pos, *cur_pos, 0]);
            visual_slot.push(None);
            *cur_pos += 1;
        }
    };

    // Attached images: `<|vision_start|><|image_pad|>×(mh*mw)<|vision_end|>`
    for img in images {
        push_text(
            &[TOK_VISION_START],
            token_ids,
            pos_thw,
            visual_slot,
            cur_pos,
        );
        let p0 = *cur_pos;
        let mh = img.merged_h;
        let mw = img.merged_w;
        debug_assert_eq!(img.embeddings.len(), mh * mw);
        for r in 0..mh {
            for c in 0..mw {
                let emb_idx = visual_embs.len();
                visual_embs.push(img.embeddings[r * mw + c]);
                token_ids.push(TOK_IMAGE_PAD);
                pos_thw.push([p0, p0 + (r as u32), p0 + (c as u32), 0]);
                visual_slot.push(Some(emb_idx));
            }
        }
        *cur_pos = p0 + (mh.max(mw) as u32);
        push_text(&[TOK_VISION_END], token_ids, pos_thw, visual_slot, cur_pos);
    }

    // Optional ANE OCR context block (inserted right after `<|vision_end|>` in Hybrid, or as plain text in OCR mode)
    let ocr_block = format_ocr_context_block(ocr_results);
    if !ocr_block.is_empty() {
        let formatted = if images.is_empty() {
            format!("{ocr_block}\n\n")
        } else {
            format!("\n{ocr_block}\n\n")
        };
        let ocr_toks = tokenizer.encode_ordinary(&formatted);
        push_text(&ocr_toks, token_ids, pos_thw, visual_slot, cur_pos);
    }

    let user_toks = tokenizer.encode_ordinary(user_text);
    push_text(&user_toks, token_ids, pos_thw, visual_slot, cur_pos);
}

/// Builds a first-turn Qwen4 multimodal chat prompt supporting `Vit`, `Ocr`, and `Hybrid` modes.
pub fn build_multimodal_chat_prompt_with_ocr(
    tokenizer: &crate::tokenizer_qwen4::Qwen4Tokenizer,
    user_text: &str,
    images: &[EncodedImage],
    ocr_results: &[OcrResult],
    reasoning_effort: &str,
) -> MultimodalPrompt {
    let mut token_ids: Vec<u32> = Vec::new();
    let mut pos_thw: Vec<[u32; 4]> = Vec::new();
    let mut visual_slot: Vec<Option<usize>> = Vec::new();
    let mut visual_embs: Vec<[f32; 2048]> = Vec::new();
    let mut cur_pos: u32 = 0;

    let push_text = |toks: &[u32],
                     token_ids: &mut Vec<u32>,
                     pos_thw: &mut Vec<[u32; 4]>,
                     visual_slot: &mut Vec<Option<usize>>,
                     cur_pos: &mut u32| {
        for &t in toks {
            token_ids.push(t);
            pos_thw.push([*cur_pos, *cur_pos, *cur_pos, 0]);
            visual_slot.push(None);
            *cur_pos += 1;
        }
    };

    let nl_toks = tokenizer.encode_ordinary("\n");

    // System turn: `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`
    push_text(
        &[TOK_IM_START],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    let sys_toks = tokenizer.encode_ordinary(&format!(
        "system\nReasoning effort is set to {reasoning_effort}."
    ));
    push_text(
        &sys_toks,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &[TOK_IM_END],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &nl_toks,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );

    // User turn header: `<|im_start|>user\n`
    push_text(
        &[TOK_IM_START],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    let user_hdr = tokenizer.encode_ordinary("user\n");
    push_text(
        &user_hdr,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );

    push_user_multimodal_body(
        tokenizer,
        user_text,
        images,
        ocr_results,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut visual_embs,
        &mut cur_pos,
    );

    // `<|im_end|>\n<|im_start|>assistant\n<think>` (+ `</think>` when effort == "off")
    push_text(
        &[TOK_IM_END],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &nl_toks,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &[TOK_IM_START],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    let asst_hdr = tokenizer.encode_ordinary("assistant\n");
    push_text(
        &asst_hdr,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &[TOK_THINK_OPEN],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    if reasoning_effort == "off" {
        push_text(
            &[TOK_THINK_CLOSE],
            &mut token_ids,
            &mut pos_thw,
            &mut visual_slot,
            &mut cur_pos,
        );
    }

    let rope_pos_delta = (cur_pos as i32) - (token_ids.len() as i32);
    MultimodalPrompt {
        token_ids,
        pos_thw,
        visual_slot,
        visual_embs,
        rope_pos_delta,
        has_vision: !images.is_empty(),
    }
}

/// Builds a multi-turn follow-up prompt (`keep_context = true`) containing images and/or OCR context.
/// Coordinates are relative to 0 and automatically shifted by `prefill_multimodal_prompt_with_progress`.
pub fn build_multimodal_followup_turn(
    tokenizer: &crate::tokenizer_qwen4::Qwen4Tokenizer,
    user_text: &str,
    images: &[EncodedImage],
    ocr_results: &[OcrResult],
    reasoning_effort: &str,
) -> MultimodalPrompt {
    let mut token_ids: Vec<u32> = Vec::new();
    let mut pos_thw: Vec<[u32; 4]> = Vec::new();
    let mut visual_slot: Vec<Option<usize>> = Vec::new();
    let mut visual_embs: Vec<[f32; 2048]> = Vec::new();
    let mut cur_pos: u32 = 0;

    let push_text = |toks: &[u32],
                     token_ids: &mut Vec<u32>,
                     pos_thw: &mut Vec<[u32; 4]>,
                     visual_slot: &mut Vec<Option<usize>>,
                     cur_pos: &mut u32| {
        for &t in toks {
            token_ids.push(t);
            pos_thw.push([*cur_pos, *cur_pos, *cur_pos, 0]);
            visual_slot.push(None);
            *cur_pos += 1;
        }
    };

    let nl_toks = tokenizer.encode_ordinary("\n");
    push_text(
        &[TOK_IM_END],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &nl_toks,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &[TOK_IM_START],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    let user_hdr = tokenizer.encode_ordinary("user\n");
    push_text(
        &user_hdr,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );

    push_user_multimodal_body(
        tokenizer,
        user_text,
        images,
        ocr_results,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut visual_embs,
        &mut cur_pos,
    );

    push_text(
        &[TOK_IM_END],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &nl_toks,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &[TOK_IM_START],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    let asst_hdr = tokenizer.encode_ordinary("assistant\n");
    push_text(
        &asst_hdr,
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    push_text(
        &[TOK_THINK_OPEN],
        &mut token_ids,
        &mut pos_thw,
        &mut visual_slot,
        &mut cur_pos,
    );
    if reasoning_effort == "off" {
        push_text(
            &[TOK_THINK_CLOSE],
            &mut token_ids,
            &mut pos_thw,
            &mut visual_slot,
            &mut cur_pos,
        );
    }

    let rope_pos_delta = (cur_pos as i32) - (token_ids.len() as i32);
    MultimodalPrompt {
        token_ids,
        pos_thw,
        visual_slot,
        visual_embs,
        rope_pos_delta,
        has_vision: !images.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interleaved_mrope_sections_11_11_10() {
        let mut counts = [0usize; 3];
        for pair in 0..32 {
            counts[mrope_axis_for_pair(pair)] += 1;
        }
        assert_eq!(
            counts,
            [11, 11, 10],
            "Interleaved M-RoPE must split 32 pairs into [11 T, 11 H, 10 W]"
        );
    }

    #[test]
    fn test_mrope_coordinate_delta_math() {
        // Synthetic 4x6 merged image (24 visual tokens) starting at p0=5:
        // visual tokens occupy logical indices 5..29 with (T=5, H=5..8, W=5..10),
        // next token (<|vision_end|>) jumps to cur_pos = 5 + max(4, 6) = 11 -> delta = 11 - 29 = -18.
        let p0 = 5u32;
        let (mh, mw) = (4usize, 6usize);
        let next_pos = p0 + (mh.max(mw) as u32);
        assert_eq!(next_pos, 11);
        let delta = (next_pos as i32) - ((p0 as usize + mh * mw) as i32);
        assert_eq!(delta, -18);
    }
}
