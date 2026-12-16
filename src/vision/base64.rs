//! Zero-dependency RFC 4648 Base64 & `data:image/...;base64,...` URI decoder for Web UI & OpenAI API.

/// Default per-image decoded payload safety ceiling (`16 MiB`).
pub const MAX_DECODED_IMAGE_BYTES: usize = 16 * 1024 * 1024;

#[inline]
fn decode_b64_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// Decodes either a `data:image/<fmt>;base64,<b64>` URI or a raw Base64 string into image bytes.
pub fn decode_base64_image_payload(input: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("Empty base64 image payload".to_string());
    }
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, b64)) = rest.split_once(',') else {
            return Err("Malformed data URI: missing ',' separator".to_string());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err("Data URI must be base64-encoded".to_string());
        }
        b64
    } else {
        trimmed
    };

    let mut out = Vec::with_capacity((payload.len() / 4) * 3);
    let mut vals = [0u8; 4];
    let mut n_vals = 0usize;
    let mut pad = 0usize;

    for &b in payload.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            vals[n_vals] = 0;
            n_vals += 1;
        } else if let Some(v) = decode_b64_char(b) {
            if pad > 0 {
                return Err("Unexpected base64 character after padding '='".to_string());
            }
            vals[n_vals] = v;
            n_vals += 1;
        } else {
            return Err(format!("Invalid base64 byte 0x{b:02x}"));
        }

        if n_vals == 4 {
            let b0 = (vals[0] << 2) | (vals[1] >> 4);
            let b1 = (vals[1] << 4) | (vals[2] >> 2);
            let b2 = (vals[2] << 6) | vals[3];
            match pad {
                0 => out.extend_from_slice(&[b0, b1, b2]),
                1 => out.extend_from_slice(&[b0, b1]),
                2 => out.push(b0),
                _ => return Err("Invalid base64 padding".to_string()),
            }
            if out.len() > max_bytes {
                return Err(format!(
                    "Decoded image exceeds maximum size ({max_bytes} bytes)"
                ));
            }
            n_vals = 0;
            pad = 0;
        }
    }

    if n_vals == 2 {
        out.push((vals[0] << 2) | (vals[1] >> 4));
    } else if n_vals == 3 {
        out.push((vals[0] << 2) | (vals[1] >> 4));
        out.push((vals[1] << 4) | (vals[2] >> 2));
    } else if n_vals == 1 {
        return Err("Truncated base64 quartet".to_string());
    }

    if out.is_empty() {
        return Err("Decoded image payload is empty".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_base64_raw_and_data_uri() {
        let raw = decode_base64_image_payload("SGVsbG8gV29ybGQh", 1024).unwrap();
        assert_eq!(raw, b"Hello World!");

        let uri = decode_base64_image_payload("data:image/png;base64,iVBORw0K\n", 1024).unwrap();
        assert_eq!(uri, [0x89, b'P', b'N', b'G', 0x0D, 0x0A]);
    }
}
