use anyhow::Result;

/// Converts text to token identifiers and back.
pub trait Tokenizer {
    /// Encodes text as token identifiers.
    fn encode(&self, text: &str) -> Vec<u32>;
    /// Decodes token identifiers into text.
    ///
    /// # Errors
    ///
    /// Returns an error for identifiers outside `0..=255` or invalid UTF-8.
    fn decode(&self, tokens: &[u32]) -> Result<String>;
    /// Returns the number of possible tokens.
    fn vocab_size(&self) -> usize;
}

/// A transparent tokenizer where each possible byte is one token.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    /// Encodes arbitrary bytes, including sequences that are not UTF-8.
    #[must_use]
    pub fn encode_bytes(bytes: &[u8]) -> Vec<u32> {
        bytes.iter().map(|byte| u32::from(*byte)).collect()
    }

    /// Decodes tokens to arbitrary bytes without requiring UTF-8 validity.
    ///
    /// # Errors
    ///
    /// Returns an error if any token is outside `0..=255`.
    pub fn decode_bytes(tokens: &[u32]) -> Result<Vec<u8>> {
        tokens
            .iter()
            .map(|&token| {
                u8::try_from(token).map_err(|_| {
                    anyhow::anyhow!("token {token} is outside the byte vocabulary 0..=255")
                })
            })
            .collect()
    }
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        Self::encode_bytes(text.as_bytes())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        Ok(String::from_utf8(Self::decode_bytes(tokens)?)?)
    }

    fn vocab_size(&self) -> usize {
        256
    }
}

#[cfg(test)]
mod tests {
    use super::{ByteTokenizer, Tokenizer};

    #[test]
    fn all_bytes_can_be_tokenized_and_recovered_as_bytes() {
        let bytes: Vec<u8> = (0..=255).collect();
        let tokens = ByteTokenizer::encode_bytes(&bytes);
        assert_eq!(ByteTokenizer::decode_bytes(&tokens).unwrap(), bytes);
    }

    #[test]
    fn every_single_byte_round_trips_when_valid_utf8() {
        let tokenizer = ByteTokenizer;
        for byte in 0_u8..=127 {
            let text = char::from(byte).to_string();
            assert_eq!(tokenizer.decode(&tokenizer.encode(&text)).unwrap(), text);
        }
    }

    #[test]
    fn utf8_text_round_trips() {
        let tokenizer = ByteTokenizer;
        let text = "Hello, 世界 🦀";
        assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
    }

    #[test]
    fn empty_text_round_trips() {
        let tokenizer = ByteTokenizer;
        assert!(tokenizer.encode("").is_empty());
        assert_eq!(tokenizer.decode(&[]).unwrap(), "");
    }
}
