use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rand::Rng;
use rusty_lm_core::corpus::Corpus;
use rusty_lm_core::model::{Evaluation, LanguageModel};
use rusty_lm_core::sampling::sample_probabilities;
use serde::{Deserialize, Serialize};

const BYTE_VOCAB_SIZE: usize = 256;
const FORMAT_VERSION: u32 = 1;

/// Counts byte-to-byte transitions and uses additive smoothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BigramModel {
    format_version: u32,
    vocab_size: usize,
    smoothing: f64,
    counts: Vec<Vec<u64>>,
}

impl BigramModel {
    /// Trains from adjacent tokens within each file. No pair spans two files.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid smoothing or a token outside `0..=255`.
    pub fn train(corpus: &Corpus, smoothing: f64) -> Result<Self> {
        if !smoothing.is_finite() || smoothing <= 0.0 {
            bail!("smoothing must be finite and greater than zero");
        }
        let mut counts = vec![vec![0_u64; BYTE_VOCAB_SIZE]; BYTE_VOCAB_SIZE];
        for file in &corpus.files {
            for pair in file.tokens.windows(2) {
                let current = usize::try_from(pair[0])?;
                let next = usize::try_from(pair[1])?;
                if current >= BYTE_VOCAB_SIZE || next >= BYTE_VOCAB_SIZE {
                    bail!("training token is outside the byte vocabulary");
                }
                counts[current][next] += 1;
            }
        }
        Ok(Self {
            format_version: FORMAT_VERSION,
            vocab_size: BYTE_VOCAB_SIZE,
            smoothing,
            counts,
        })
    }

    /// Returns the raw count for a transition.
    #[must_use]
    pub fn count(&self, current: u8, next: u8) -> u64 {
        self.counts[usize::from(current)][usize::from(next)]
    }

    /// Saves a human-readable, versioned JSON model.
    ///
    /// # Errors
    ///
    /// Returns an error if the destination cannot be created or serialized.
    pub fn save(&self, path: &Path) -> Result<()> {
        let file = File::create(path)
            .with_context(|| format!("failed to create model file {}", path.display()))?;
        serde_json::to_writer(BufWriter::new(file), self)?;
        Ok(())
    }

    /// Loads and validates a JSON model.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, deserialized, or validated.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open model file {}", path.display()))?;
        let model: Self = serde_json::from_reader(BufReader::new(file))?;
        model.validate()?;
        Ok(model)
    }

    fn validate(&self) -> Result<()> {
        if self.format_version != FORMAT_VERSION {
            bail!("unsupported model format version {}", self.format_version);
        }
        if self.vocab_size != BYTE_VOCAB_SIZE
            || self.counts.len() != BYTE_VOCAB_SIZE
            || self.counts.iter().any(|row| row.len() != BYTE_VOCAB_SIZE)
        {
            bail!("model does not contain a 256-by-256 byte transition table");
        }
        if !self.smoothing.is_finite() || self.smoothing <= 0.0 {
            bail!("model contains invalid smoothing");
        }
        Ok(())
    }
}

impl LanguageModel for BigramModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn context_length(&self) -> usize {
        1
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "language-model probabilities conventionally use f64 counts; extreme counts may round but remain normalized"
    )]
    fn next_token_probabilities(&self, context: &[u32]) -> Result<Vec<f64>> {
        let Some(&current_token) = context.last() else {
            bail!("bigram prediction requires at least one context token");
        };
        let current = usize::try_from(current_token)?;
        let Some(row) = self.counts.get(current) else {
            bail!("token {current_token} is outside the model vocabulary");
        };
        let denominator = row.iter().sum::<u64>() as f64 + self.smoothing * self.vocab_size as f64;
        Ok(row
            .iter()
            .map(|count| (*count as f64 + self.smoothing) / denominator)
            .collect())
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "the pair count is converted to f64 to compute a mean"
    )]
    fn evaluate(&self, corpus: &Corpus) -> Result<Evaluation> {
        let mut negative_log_likelihood = 0.0;
        let mut token_pairs = 0_usize;
        for file in &corpus.files {
            for pair in file.tokens.windows(2) {
                let probabilities = self.next_token_probabilities(&pair[..1])?;
                let next = usize::try_from(pair[1])?;
                let Some(probability) = probabilities.get(next) else {
                    bail!("evaluation token is outside the model vocabulary");
                };
                negative_log_likelihood -= probability.ln();
                token_pairs += 1;
            }
        }
        if token_pairs == 0 {
            bail!("evaluation corpus contains no adjacent token pairs");
        }
        let average_nll = negative_log_likelihood / token_pairs as f64;
        Ok(Evaluation {
            average_nll,
            perplexity: average_nll.exp(),
            token_pairs,
        })
    }

    fn generate<R: Rng + ?Sized>(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f64,
        rng: &mut R,
    ) -> Result<Vec<u32>> {
        let Some(&initial) = prompt.last() else {
            bail!("generation requires a non-empty prompt");
        };
        let mut output = prompt.to_vec();
        let mut current = initial;
        for _ in 0..max_new_tokens {
            let probabilities = self.next_token_probabilities(&[current])?;
            let next = u32::try_from(sample_probabilities(&probabilities, temperature, rng)?)?;
            output.push(next);
            current = next;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rusty_lm_core::corpus::{Corpus, CorpusFile};
    use rusty_lm_core::model::LanguageModel;
    use tempfile::tempdir;

    use super::BigramModel;

    fn corpus(files: &[&[u8]]) -> Corpus {
        Corpus {
            files: files
                .iter()
                .enumerate()
                .map(|(index, tokens)| CorpusFile {
                    path: PathBuf::from(index.to_string()),
                    byte_count: tokens.len(),
                    tokens: tokens.iter().map(|token| u32::from(*token)).collect(),
                })
                .collect(),
        }
    }

    #[test]
    fn counts_known_pairs_without_crossing_file_boundaries() {
        let model = BigramModel::train(&corpus(&[&[1, 2, 1, 2], &[2, 3]]), 1.0).unwrap();
        assert_eq!(model.count(1, 2), 2);
        assert_eq!(model.count(2, 1), 1);
        assert_eq!(model.count(2, 3), 1);
        assert_eq!(model.count(2, 2), 0);
    }

    #[test]
    fn smoothing_makes_a_valid_distribution() {
        let model = BigramModel::train(&corpus(&[&[1, 2]]), 0.5).unwrap();
        let probabilities = model.next_token_probabilities(&[1]).unwrap();
        assert!(probabilities.iter().all(|probability| *probability > 0.0));
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn seeded_generation_is_deterministic() {
        let model = BigramModel::train(&corpus(&[b"ababac"]), 0.1).unwrap();
        let mut first_rng = StdRng::seed_from_u64(7);
        let mut second_rng = StdRng::seed_from_u64(7);
        assert_eq!(
            model
                .generate(
                    b"a".iter()
                        .map(|b| u32::from(*b))
                        .collect::<Vec<_>>()
                        .as_slice(),
                    20,
                    0.8,
                    &mut first_rng
                )
                .unwrap(),
            model
                .generate(
                    b"a".iter()
                        .map(|b| u32::from(*b))
                        .collect::<Vec<_>>()
                        .as_slice(),
                    20,
                    0.8,
                    &mut second_rng
                )
                .unwrap()
        );
    }

    #[test]
    fn save_and_load_preserve_behavior() {
        let model = BigramModel::train(&corpus(&[b"ababa"]), 1.0).unwrap();
        let directory = tempdir().unwrap();
        let path = directory.path().join("model.json");
        model.save(&path).unwrap();
        assert_eq!(BigramModel::load(&path).unwrap(), model);
    }

    #[test]
    fn zero_temperature_is_greedy() {
        let model = BigramModel::train(&corpus(&[b"ababac"]), 0.1).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        let generated = model
            .generate(&[u32::from(b'a')], 1, 0.0, &mut rng)
            .unwrap();
        assert_eq!(generated, vec![u32::from(b'a'), u32::from(b'b')]);
    }
}
