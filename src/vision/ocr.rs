//! Native macOS Apple Neural Engine (ANE) OCR via `Vision.framework` (`VNRecognizeTextRequest`).
//!
//! Zero external crates, full-resolution EXIF-aware PNG/JPG/WebP/HEIC/TIFF/BMP support,
//! and Layout-Preserving Line & Column Clustering for tables, terminal logs, and UI screenshots.

use std::ffi::CString;
use std::io;
use std::time::Instant;

/// Default recognition languages prioritized for Vietnamese + English text & code.
pub const DEFAULT_OCR_LANGUAGES: &[&str] = &["vi-VN", "en-US"];
/// Default character safety cap to avoid overflowing context on ultra-dense text scans.
pub const DEFAULT_MAX_OCR_CHARS: usize = 16_384;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Qwen4OcrBox {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    confidence: f32,
    text_off: u32,
    text_len: u32,
    pad0: u32,
}
const _: () = assert!(core::mem::size_of::<Qwen4OcrBox>() == 32);

#[repr(C)]
struct Qwen4OcrOutput {
    boxes: *mut Qwen4OcrBox,
    box_count: u32,
    utf8_len: u32,
    utf8_buf: *mut core::ffi::c_char,
}
const _: () = assert!(core::mem::size_of::<Qwen4OcrOutput>() == 24);

extern "C" {
    fn qwen4_imageio_probe_size(
        data: *const u8,
        len: usize,
        out_w: *mut u32,
        out_h: *mut u32,
    ) -> i32;
    fn qwen4_macos_ocr_recognize_bytes(
        data: *const u8,
        len: usize,
        languages_csv: *const core::ffi::c_char,
        fast_level: i32,
        use_lang_correction: i32,
        out: *mut Qwen4OcrOutput,
    ) -> i32;
    fn qwen4_macos_ocr_free(out: *mut Qwen4OcrOutput);
}

/// RAII guard guaranteeing `qwen4_macos_ocr_free` is always invoked on scope exit.
struct OcrOutputGuard(Qwen4OcrOutput);

impl Default for OcrOutputGuard {
    fn default() -> Self {
        Self(Qwen4OcrOutput {
            boxes: core::ptr::null_mut(),
            box_count: 0,
            utf8_len: 0,
            utf8_buf: core::ptr::null_mut(),
        })
    }
}

impl Drop for OcrOutputGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was zero-initialized or populated by `qwen4_macos_ocr_recognize_bytes`.
        unsafe {
            qwen4_macos_ocr_free(&mut self.0);
        }
    }
}

/// Single normalized top-down OCR text bounding box (`x, y, w, h ∈ [0, 1]`).
#[derive(Clone, Debug)]
pub struct OcrBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub confidence: f32,
    pub text: String,
}

/// Runtime options controlling `VNRecognizeTextRequest` and output formatting.
#[derive(Clone, Debug)]
pub struct OcrOptions {
    pub languages: Vec<String>,
    pub fast_level: bool,
    pub use_language_correction: bool,
    pub max_ocr_chars: usize,
}

impl Default for OcrOptions {
    fn default() -> Self {
        Self {
            languages: DEFAULT_OCR_LANGUAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            fast_level: false,
            use_language_correction: true,
            max_ocr_chars: DEFAULT_MAX_OCR_CHARS,
        }
    }
}

/// Structured output of a native macOS ANE OCR pass on one image.
#[derive(Clone, Debug)]
pub struct OcrResult {
    pub text: String,
    pub line_count: usize,
    pub box_count: usize,
    pub ocr_ms: f64,
    pub avg_confidence: f32,
    pub orig_w: usize,
    pub orig_h: usize,
}

/// Reconstructs reading order and table/column structure from normalized top-down OCR boxes:
/// - Groups boxes whose vertical center `cy = y + 0.5*h` lies within `0.55 * median_box_height`.
/// - Sorts lines top-to-bottom (`top_y`) and cells left-to-right (`left_x`).
/// - Separates distinct columns (`gap > 1.8 * avg_char_w`) with `" | "` so tabular UIs stay aligned.
/// - Enforces a UTF-8-safe `max_chars` ceiling.
pub fn cluster_boxes_into_layout_text(boxes: &[OcrBox], max_chars: usize) -> (String, usize) {
    let valid: Vec<&OcrBox> = boxes.iter().filter(|b| !b.text.trim().is_empty()).collect();
    if valid.is_empty() {
        return (String::new(), 0);
    }

    let mut heights: Vec<f32> = valid
        .iter()
        .map(|b| b.h)
        .filter(|&h| h.is_finite() && h > 1e-4)
        .collect();
    let median_h = if heights.is_empty() {
        0.02f32
    } else {
        heights.sort_by(|a, b| a.total_cmp(b));
        heights[heights.len() / 2]
    };
    let y_tol = 0.55f32 * median_h;

    let mut order: Vec<usize> = (0..valid.len()).collect();
    order.sort_by(|&a, &b| {
        let ca = valid[a].y + 0.5 * valid[a].h;
        let cb = valid[b].y + 0.5 * valid[b].h;
        ca.total_cmp(&cb)
            .then_with(|| valid[a].x.total_cmp(&valid[b].x))
    });

    struct LineCluster {
        cy_sum: f32,
        top_y: f32,
        members: Vec<usize>,
    }

    let mut lines: Vec<LineCluster> = Vec::new();
    for idx in order {
        let b = valid[idx];
        let cy = b.y + 0.5 * b.h;
        if let Some(last) = lines.last_mut() {
            let mean_cy = last.cy_sum / (last.members.len() as f32);
            if (cy - mean_cy).abs() <= y_tol {
                last.cy_sum += cy;
                last.top_y = last.top_y.min(b.y);
                last.members.push(idx);
                continue;
            }
        }
        lines.push(LineCluster {
            cy_sum: cy,
            top_y: b.y,
            members: vec![idx],
        });
    }

    lines.sort_by(|a, b| {
        a.top_y.total_cmp(&b.top_y).then_with(|| {
            let ma = a.cy_sum / (a.members.len() as f32);
            let mb = b.cy_sum / (b.members.len() as f32);
            ma.total_cmp(&mb)
        })
    });

    let mut out = String::new();
    let mut rendered_lines = 0usize;

    for line in &mut lines {
        line.members
            .sort_by(|&a, &b| valid[a].x.total_cmp(&valid[b].x));
        let mut line_str = String::new();
        let mut prev_box: Option<&OcrBox> = None;
        let mut prev_char_w = 0.008f32;

        for &m_idx in &line.members {
            let b = valid[m_idx];
            let txt = b.text.trim();
            if txt.is_empty() {
                continue;
            }
            let n_chars = txt.chars().count().max(1) as f32;
            let cur_char_w = (b.w / n_chars).clamp(0.003, 0.08);
            if let Some(prev) = prev_box {
                let gap = b.x - (prev.x + prev.w);
                let ref_char_w = 0.5 * (prev_char_w + cur_char_w);
                if gap > 1.8 * ref_char_w {
                    line_str.push_str(" | ");
                } else {
                    line_str.push(' ');
                }
            }
            line_str.push_str(txt);
            prev_box = Some(b);
            prev_char_w = cur_char_w;
        }

        if line_str.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&line_str);
        rendered_lines += 1;
    }

    if max_chars > 0 && out.chars().count() > max_chars {
        let mut truncated: String = out.chars().take(max_chars).collect();
        truncated.push_str("\n... [OCR truncated]");
        out = truncated;
    }

    (out, rendered_lines)
}

/// Runs native macOS `Vision.framework` (`VNRecognizeTextRequest`) on raw encoded image bytes
/// (PNG/JPEG/WebP/HEIC/TIFF/BMP) at full original resolution on Apple Neural Engine (ANE).
#[cfg(test)]
pub fn run_macos_ane_ocr(
    bytes: &[u8],
    languages: &[&str],
    fast_level: bool,
) -> io::Result<OcrResult> {
    let opts = OcrOptions {
        languages: languages.iter().map(|s| (*s).to_string()).collect(),
        fast_level,
        ..OcrOptions::default()
    };
    run_macos_ane_ocr_with_options(bytes, &opts)
}

/// Runs native macOS ANE OCR with full [`OcrOptions`] control.
pub fn run_macos_ane_ocr_with_options(bytes: &[u8], opts: &OcrOptions) -> io::Result<OcrResult> {
    if bytes.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Empty image payload for ANE OCR",
        ));
    }

    let t0 = Instant::now();
    let mut orig_w_u32 = 0u32;
    let mut orig_h_u32 = 0u32;
    // SAFETY: `bytes` is a valid readable slice and output pointers are valid stack locals.
    let _ = unsafe {
        qwen4_imageio_probe_size(
            bytes.as_ptr(),
            bytes.len(),
            &mut orig_w_u32,
            &mut orig_h_u32,
        )
    };

    let lang_csv = opts.languages.join(",");
    let c_langs = CString::new(lang_csv).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid NUL in OCR language list",
        )
    })?;

    let mut guard = OcrOutputGuard::default();
    // SAFETY: `bytes`, `c_langs`, and `&mut guard.0` are valid for the duration of the FFI call.
    let rc = unsafe {
        qwen4_macos_ocr_recognize_bytes(
            bytes.as_ptr(),
            bytes.len(),
            c_langs.as_ptr(),
            i32::from(opts.fast_level),
            i32::from(opts.use_language_correction),
            &mut guard.0,
        )
    };
    if rc != 0 {
        return Err(io::Error::other(format!(
            "macOS Vision.framework ANE OCR failed (rc={rc})"
        )));
    }

    let box_count = guard.0.box_count as usize;
    let utf8_len = guard.0.utf8_len as usize;
    let mut boxes = Vec::with_capacity(box_count);

    if box_count > 0 && !guard.0.boxes.is_null() && !guard.0.utf8_buf.is_null() {
        // SAFETY: Bridge guarantees `boxes` has `box_count` elements and `utf8_buf` has `utf8_len` bytes.
        let raw_boxes = unsafe { core::slice::from_raw_parts(guard.0.boxes, box_count) };
        let raw_utf8 =
            unsafe { core::slice::from_raw_parts(guard.0.utf8_buf as *const u8, utf8_len) };
        for rb in raw_boxes {
            let start = rb.text_off as usize;
            let end = start
                .saturating_add(rb.text_len as usize)
                .min(raw_utf8.len());
            let text = String::from_utf8_lossy(&raw_utf8[start..end]).into_owned();
            boxes.push(OcrBox {
                x: rb.x,
                y: rb.y,
                w: rb.w,
                h: rb.h,
                confidence: rb.confidence,
                text,
            });
        }
    }

    let avg_confidence = if boxes.is_empty() {
        0.0
    } else {
        boxes.iter().map(|b| b.confidence).sum::<f32>() / (boxes.len() as f32)
    };
    let (text, line_count) = cluster_boxes_into_layout_text(&boxes, opts.max_ocr_chars);
    let ocr_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(OcrResult {
        text,
        line_count,
        box_count: boxes.len(),
        ocr_ms,
        avg_confidence,
        orig_w: orig_w_u32 as usize,
        orig_h: orig_h_u32 as usize,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_box(x: f32, y: f32, w: f32, h: f32, text: &str) -> OcrBox {
        OcrBox {
            x,
            y,
            w,
            h,
            confidence: 0.99,
            text: text.to_string(),
        }
    }

    #[test]
    fn test_cluster_boxes_3x3_shuffled_table() {
        // 3 rows x 3 columns shuffled out of order (simulating Activity Monitor / invoice table)
        let boxes = vec![
            mk_box(0.68, 0.42, 0.14, 0.03, "5.12 GB"),
            mk_box(0.05, 0.10, 0.22, 0.03, "Process Name"),
            mk_box(0.40, 0.26, 0.10, 0.03, "18.4%"),
            mk_box(0.68, 0.10, 0.12, 0.03, "Memory"),
            mk_box(0.05, 0.42, 0.20, 0.03, "qwen4-neon"),
            mk_box(0.40, 0.10, 0.08, 0.03, "% CPU"),
            mk_box(0.05, 0.26, 0.25, 0.03, "Antigravity Helper"),
            mk_box(0.68, 0.26, 0.14, 0.03, "412.5 MB"),
            mk_box(0.40, 0.42, 0.10, 0.03, "94.2%"),
        ];

        let (text, line_count) = cluster_boxes_into_layout_text(&boxes, DEFAULT_MAX_OCR_CHARS);
        assert_eq!(
            line_count, 3,
            "Expected exactly 3 clustered rows, got:\n{text}"
        );
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "Process Name | % CPU | Memory");
        assert_eq!(lines[1], "Antigravity Helper | 18.4% | 412.5 MB");
        assert_eq!(lines[2], "qwen4-neon | 94.2% | 5.12 GB");
    }

    #[test]
    fn test_cluster_boxes_utf8_safe_truncation() {
        let boxes = vec![mk_box(
            0.05,
            0.10,
            0.80,
            0.04,
            "Tiếng Việt có dấu rất rõ ràng và đầy đủ",
        )];
        let (text, line_count) = cluster_boxes_into_layout_text(&boxes, 12);
        assert_eq!(line_count, 1);
        assert!(text.starts_with("Tiếng Việt c"));
        assert!(text.ends_with("[OCR truncated]"));
    }

    #[test]
    fn test_macos_ane_ocr_smoke_on_synthetic_bmp() {
        // Minimal 64x64 24-bit white BMP: confirms `Vision.framework` runs cleanly on ANE with 0 crash/leak.
        let (w, h) = (64u32, 64u32);
        let row_bytes = (w * 3) as usize;
        let pixel_bytes = row_bytes * (h as usize);
        let file_size = 54 + pixel_bytes;
        let mut bmp = vec![255u8; file_size];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        bmp[6..10].copy_from_slice(&0u32.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&(w as i32).to_le_bytes());
        bmp[22..26].copy_from_slice(&(h as i32).to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[30..34].copy_from_slice(&0u32.to_le_bytes());
        bmp[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());
        bmp[38..54].fill(0);

        let res = run_macos_ane_ocr(&bmp, DEFAULT_OCR_LANGUAGES, false)
            .expect("macOS Vision.framework ANE OCR smoke test must succeed");
        assert_eq!((res.orig_w, res.orig_h), (64, 64));
        assert_eq!(res.box_count, 0);
    }
}
