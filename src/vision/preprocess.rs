//! Zero-dependency macOS ImageIO + CoreGraphics image decoder, `smart_resize` (multiple of 32),
//! and `2x2` spatial-merge block-ordered patch packer for Qwen4-35B-A3B ViT.

use std::io;

use crate::quant_neon::neon_parallel_for;

/// Default minimum image pixel budget (`256 * 256 = 65,536`, matching `preprocessor_config.json`).
pub const DEFAULT_MIN_PIXELS: usize = 65_536;
/// Default safe high-res pixel budget (`~1.05M px` ≈ `1024x1024` -> `1,024` vision tokens).
pub const DEFAULT_MAX_PIXELS: usize = 1_048_576;
/// Upper safety cap matching Qwen4's native `16,777,216` config ceiling (`4096x4096`).
pub const HARD_MAX_PIXELS: usize = 16_777_216;

extern "C" {
    fn qwen4_imageio_probe_size(
        data: *const u8,
        len: usize,
        out_w: *mut u32,
        out_h: *mut u32,
    ) -> i32;
    fn qwen4_imageio_decode_resize_rgba(
        data: *const u8,
        len: usize,
        dst_w: u32,
        dst_h: u32,
        out_rgba: *mut u8,
    ) -> i32;
}

/// Preprocessed image patches ready for Metal GPU ViT execution.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    pub orig_w: usize,
    pub orig_h: usize,
    pub resized_w: usize,
    pub resized_h: usize,
    /// Patch grid height (`resized_h / patch_size`, always even).
    pub grid_h: usize,
    /// Patch grid width (`resized_w / patch_size`, always even).
    pub grid_w: usize,
    /// Merged vision token grid height (`grid_h / spatial_merge_size`).
    pub merged_h: usize,
    /// Merged vision token grid width (`grid_w / spatial_merge_size`).
    pub merged_w: usize,
    /// Total patches before `2x2` spatial merge (`grid_h * grid_w`).
    pub num_patches: usize,
    /// Packed FP16 (`u16` IEEE-754 half bits) normalized patches `[num_patches, 3 * patch_size * patch_size]`
    /// in `2x2` spatial-merge block-major order (`by, bx, dy, dx`) with channel-first `(c, py, px)` layout.
    pub patches_f16: Vec<u16>,
    /// Exact `(h_coord, w_coord)` per patch (`[num_patches * 2]`) in `2x2` block-major order for 2D Vision RoPE & pos_embd.
    pub pos_hw: Vec<u32>,
}

/// Exact Qwen3/4-VL `smart_resize` algorithm:
/// returns `(target_h, target_w)` both divisible by `factor` (`patch_size * spatial_merge_size = 32`)
/// within `[min_pixels, max_pixels]` while preserving aspect ratio.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> io::Result<(usize, usize)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid image dimensions {width}x{height} or factor {factor}"),
        ));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > 200.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Extreme aspect ratio {ratio:.1} exceeds Qwen4 200:1 limit"),
        ));
    }

    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / f).round() as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64 / beta) / f).floor() as usize).max(1) * factor;
        w_bar = (((width as f64 / beta) / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height * width) as f64)).sqrt();
        h_bar = (((height as f64 * beta) / f).ceil() as usize).max(1) * factor;
        w_bar = (((width as f64 * beta) / f).ceil() as usize).max(1) * factor;
    }

    Ok((h_bar, w_bar))
}

#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = 14 - new_exp;
        let half_m = ((m + (1u32 << (shift - 1))) >> shift) as u16;
        return sign | half_m;
    }
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Decodes raw encoded image bytes (PNG/JPEG/WebP/HEIC/TIFF/BMP) via macOS ImageIO + CoreGraphics,
/// resizes to `smart_resize` dimensions, and packs normalized `2x2` spatial-merge patches.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    patch_size: usize,
    merge_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    min_pixels: usize,
    max_pixels: usize,
) -> io::Result<PreprocessedImage> {
    if bytes.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Empty image payload",
        ));
    }
    let mut orig_w_u32 = 0u32;
    let mut orig_h_u32 = 0u32;
    // SAFETY: `bytes` is a valid readable slice and `orig_w_u32`/`orig_h_u32` are valid stack pointers.
    let rc = unsafe {
        qwen4_imageio_probe_size(
            bytes.as_ptr(),
            bytes.len(),
            &mut orig_w_u32,
            &mut orig_h_u32,
        )
    };
    if rc != 0 || orig_w_u32 == 0 || orig_h_u32 == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("macOS ImageIO failed probing image (rc={rc})"),
        ));
    }

    let orig_w = orig_w_u32 as usize;
    let orig_h = orig_h_u32 as usize;
    let factor = patch_size * merge_size;
    let (resized_h, resized_w) = smart_resize(orig_h, orig_w, factor, min_pixels, max_pixels)?;

    let mut rgba = vec![0u8; resized_w * resized_h * 4];
    // SAFETY: `rgba` has exact capacity `resized_w * resized_h * 4` bytes for 8-bit RGBA output.
    let rc2 = unsafe {
        qwen4_imageio_decode_resize_rgba(
            bytes.as_ptr(),
            bytes.len(),
            resized_w as u32,
            resized_h as u32,
            rgba.as_mut_ptr(),
        )
    };
    if rc2 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("macOS CoreGraphics failed decoding/resizing image to {resized_w}x{resized_h} (rc={rc2})"),
        ));
    }

    Ok(pack_rgba_to_patches(
        &rgba, orig_w, orig_h, resized_w, resized_h, patch_size, merge_size, image_mean, image_std,
    ))
}

/// Packs an already-resized sRGB RGBA8 buffer (`[resized_h, resized_w, 4]`) into normalized FP16 patches
/// in exact Qwen3/4-VL `2x2` spatial-merge block-major order (`by, bx, dy, dx`).
#[allow(clippy::too_many_arguments)]
pub fn pack_rgba_to_patches(
    rgba: &[u8],
    orig_w: usize,
    orig_h: usize,
    resized_w: usize,
    resized_h: usize,
    patch_size: usize,
    merge_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
) -> PreprocessedImage {
    debug_assert_eq!(rgba.len(), resized_w * resized_h * 4);
    debug_assert_eq!(resized_h % (patch_size * merge_size), 0);
    debug_assert_eq!(resized_w % (patch_size * merge_size), 0);

    let grid_h = resized_h / patch_size;
    let grid_w = resized_w / patch_size;
    let merged_h = grid_h / merge_size;
    let merged_w = grid_w / merge_size;
    let num_patches = grid_h * grid_w;
    let patch_area = patch_size * patch_size;
    let patch_dim = 3 * patch_area;

    let mut patches_f16 = vec![0u16; num_patches * patch_dim];
    let mut pos_hw = vec![0u32; num_patches * 2];

    let inv_std = [
        1.0f32 / (255.0 * image_std[0]),
        1.0f32 / (255.0 * image_std[1]),
        1.0f32 / (255.0 * image_std[2]),
    ];
    let mean_div_std = [
        image_mean[0] / image_std[0],
        image_mean[1] / image_std[1],
        image_mean[2] / image_std[2],
    ];

    let patches_addr = patches_f16.as_mut_ptr() as usize;
    let pos_addr = pos_hw.as_mut_ptr() as usize;
    let rgba_addr = rgba.as_ptr() as usize;
    let merge_sq = merge_size * merge_size;

    // Parallelize across merged macro-blocks `(by, bx)` on P-cores (`< 0.4 ms` for 1024x1024!)
    let total_blocks = merged_h * merged_w;
    neon_parallel_for(total_blocks, |blk_idx| {
        let by = blk_idx / merged_w;
        let bx = blk_idx % merged_w;
        for dy in 0..merge_size {
            for dx in 0..merge_size {
                let tok = blk_idx * merge_sq + dy * merge_size + dx;
                let gy = by * merge_size + dy;
                let gx = bx * merge_size + dx;

                // SAFETY: Each `tok` is unique across `(blk_idx, dy, dx)` and strictly `< num_patches`.
                unsafe {
                    *(pos_addr as *mut u32).add(tok * 2) = gy as u32;
                    *(pos_addr as *mut u32).add(tok * 2 + 1) = gx as u32;
                    let dst = (patches_addr as *mut u16).add(tok * patch_dim);
                    let src_base = rgba_addr as *const u8;
                    for py in 0..patch_size {
                        let img_y = gy * patch_size + py;
                        let row_off = (img_y * resized_w + gx * patch_size) * 4;
                        for px in 0..patch_size {
                            let p_off = row_off + px * 4;
                            let r = (*src_base.add(p_off) as f32) * inv_std[0] - mean_div_std[0];
                            let g =
                                (*src_base.add(p_off + 1) as f32) * inv_std[1] - mean_div_std[1];
                            let b =
                                (*src_base.add(p_off + 2) as f32) * inv_std[2] - mean_div_std[2];
                            let p_idx = py * patch_size + px;
                            *dst.add(p_idx) = f32_to_f16_bits(r);
                            *dst.add(patch_area + p_idx) = f32_to_f16_bits(g);
                            *dst.add(2 * patch_area + p_idx) = f32_to_f16_bits(b);
                        }
                    }
                }
            }
        }
    });

    PreprocessedImage {
        orig_w,
        orig_h,
        resized_w,
        resized_h,
        grid_h,
        grid_w,
        merged_h,
        merged_w,
        num_patches,
        patches_f16,
        pos_hw,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_resize_aspect_and_bounds() {
        let (h, w) = smart_resize(1080, 1920, 32, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= DEFAULT_MAX_PIXELS);
        assert!(h * w >= DEFAULT_MIN_PIXELS);
        assert!(w > h);

        let (hs, ws) = smart_resize(128, 128, 32, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS).unwrap();
        assert_eq!((hs, ws), (256, 256));

        let (hq, wq) =
            smart_resize(1024, 1024, 32, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS).unwrap();
        assert_eq!((hq, wq), (1024, 1024));
    }

    #[test]
    fn test_pack_rgba_2x2_merge_order() {
        // 64x64 image -> 4x4 patch grid -> 2x2 merged grid (16 patches, 4 merged tokens)
        let rgba = vec![128u8; 64 * 64 * 4];
        let prep = pack_rgba_to_patches(
            &rgba,
            64,
            64,
            64,
            64,
            16,
            2,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        );
        assert_eq!((prep.grid_h, prep.grid_w), (4, 4));
        assert_eq!((prep.merged_h, prep.merged_w), (2, 2));
        assert_eq!(prep.num_patches, 16);
        // Block (0,0) -> (0,0),(0,1),(1,0),(1,1); Block (0,1) -> (0,2),(0,3),(1,2),(1,3)
        let expected_hw: [(u32, u32); 8] = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
        ];
        for (i, &(eh, ew)) in expected_hw.iter().enumerate() {
            assert_eq!((prep.pos_hw[i * 2], prep.pos_hw[i * 2 + 1]), (eh, ew));
        }
    }

    #[test]
    fn test_imageio_bmp_top_down_and_rgb_order() {
        // Build a minimal 64x64 24-bit uncompressed BMP (bottom-up standard BMP rows):
        // visual top half (y=0..32) = pure RED (255,0,0), visual bottom half (y=32..64) = pure BLUE (0,0,255).
        let (w, h) = (64u32, 64u32);
        let row_bytes = (w * 3) as usize; // 192, already 4-byte aligned
        let pixel_bytes = row_bytes * (h as usize);
        let file_size = 54 + pixel_bytes;
        let mut bmp = vec![0u8; file_size];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&(w as i32).to_le_bytes());
        bmp[22..26].copy_from_slice(&(h as i32).to_le_bytes()); // positive height => bottom-up BMP
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());

        // BMP stores rows bottom-to-top in BGR order:
        // bmp_row 0..32 corresponds to visual bottom half (BLUE: B=255, G=0, R=0)
        // bmp_row 32..64 corresponds to visual top half (RED: B=0, G=0, R=255)
        for bmp_y in 0..64usize {
            let is_top = bmp_y >= 32;
            let (b, g, r) = if is_top {
                (0u8, 0u8, 255u8)
            } else {
                (255u8, 0u8, 0u8)
            };
            for x in 0..64usize {
                let off = 54 + bmp_y * row_bytes + x * 3;
                bmp[off] = b;
                bmp[off + 1] = g;
                bmp[off + 2] = r;
            }
        }

        let prep = preprocess_image_bytes(
            &bmp,
            16,
            2,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            64 * 64,
            64 * 64,
        )
        .expect("ImageIO must decode 64x64 BMP");
        assert_eq!((prep.resized_w, prep.resized_h), (64, 64));
        assert_eq!((prep.merged_h, prep.merged_w), (2, 2));

        let patch_stride = 3 * 16 * 16;
        // Patch 0 belongs to top-left block (by=0, bx=0) -> must be RED (+1, -1, -1)
        let top_r = crate::quant_neon::f16_to_f32(prep.patches_f16[0]);
        let top_g = crate::quant_neon::f16_to_f32(prep.patches_f16[256]);
        let top_b = crate::quant_neon::f16_to_f32(prep.patches_f16[512]);
        assert!(
            top_r > 0.9 && top_g < -0.9 && top_b < -0.9,
            "Top-left must be RED, got ({top_r}, {top_g}, {top_b})"
        );

        // Patch 8 belongs to bottom-left block (by=1, bx=0) -> must be BLUE (-1, -1, +1)
        let bot_base = 8 * patch_stride;
        let bot_r = crate::quant_neon::f16_to_f32(prep.patches_f16[bot_base]);
        let bot_g = crate::quant_neon::f16_to_f32(prep.patches_f16[bot_base + 256]);
        let bot_b = crate::quant_neon::f16_to_f32(prep.patches_f16[bot_base + 512]);
        assert!(
            bot_r < -0.9 && bot_g < -0.9 && bot_b > 0.9,
            "Bottom-left must be BLUE, got ({bot_r}, {bot_g}, {bot_b})"
        );
    }
}
