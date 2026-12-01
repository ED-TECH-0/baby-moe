//! Byte-level tokenizer: 256 raw byte values plus one EOS/PAD id.
//!
//! The vocabulary is fixed and needs no external file, so models trained today
//! keep working if non-ASCII languages are added later.

/// The single special token, used both as end-of-sample and as batch padding.
pub const EOS_ID: u32 = 256;

/// Size of the vocabulary: 256 byte values + EOS.
pub const VOCAB_SIZE: usize = 257;

/// A stateless byte tokenizer.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    /// Create a tokenizer.
    pub fn new() -> Self {
        Self
    }

    /// Encode a string as byte ids. The string is *not* NUL-terminated and no
    /// EOS is appended; the dataset layer appends EOS per sample.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_bytes(text.as_bytes())
    }

    /// Encode arbitrary bytes (valid or not UTF-8) into ids in `0..=255`.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        bytes.iter().map(|&b| b as u32).collect()
    }

    /// Decode ids back to a string, replacing invalid UTF-8 with U+FFFD.
    /// EOS and out-of-range ids are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Decode ids to raw bytes, skipping EOS and out-of-range values.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter()
            .filter_map(|&id| if id < 256 { Some(id as u8) } else { None })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_round_trip() {
        let tok = ByteTokenizer::new();
        let text = "User: Hello!\nAI: Hi there.\n";
        let ids = tok.encode(text);
        assert!(ids.iter().all(|&i| i < 256));
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn utf8_round_trip() {
        let tok = ByteTokenizer::new();
        for text in ["héllo", "日本語", "emoji 🦀", "naïve café"] {
            assert_eq!(tok.decode(&tok.encode(text)), text);
        }
        // byte-level means the id count equals the UTF-8 byte length
        assert_eq!(tok.encode("é").len(), 2);
    }

    #[test]
    fn arbitrary_bytes_decode_lossy() {
        let tok = ByteTokenizer::new();
        let raw = [0xff, 0xfe, b'o', b'k', 0x00];
        let ids = tok.encode_bytes(&raw);
        let back = tok.decode_bytes(&ids);
        assert_eq!(back, raw);
        // lossy string decoding must not panic
        let _ = tok.decode(&ids);
    }

    #[test]
    fn eos_and_out_of_range_ignored_by_decode() {
        let tok = ByteTokenizer::new();
        assert_eq!(tok.decode(&[b'h' as u32, EOS_ID, b'i' as u32, 999]), "hi");
    }

    #[test]
    fn vocab_covers_every_byte() {
        let tok = ByteTokenizer::new();
        for b in 0u16..=255 {
            let ids = tok.encode_bytes(&[b as u8]);
            assert_eq!(ids, vec![b as u32]);
            assert_eq!(tok.decode_bytes(&ids), vec![b as u8]);
        }
        assert_eq!(VOCAB_SIZE, 257);
    }
}
