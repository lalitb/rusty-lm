use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt, SeedableRng};
use rusty_lm_core::corpus::Corpus;
use rusty_lm_core::dataset::{ShiftedWindow, WindowDataset};
use rusty_lm_core::model::{Evaluation, LanguageModel};
use rusty_lm_core::sampling::sample_probabilities;
use serde::{Deserialize, Serialize};

use crate::tensor::Matrix;

const BYTE_VOCAB_SIZE: usize = 256;
const FORMAT_VERSION: u32 = 1;

/// Shape of the Phase 2 neural language model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedForwardConfig {
    pub context_length: usize,
    pub embedding_dimension: usize,
    pub hidden_dimension: usize,
}

impl Default for FeedForwardConfig {
    fn default() -> Self {
        Self {
            context_length: 4,
            embedding_dimension: 8,
            hidden_dimension: 32,
        }
    }
}

/// Reproducible stochastic-gradient-descent settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 20,
            learning_rate: 0.05,
            seed: 42,
        }
    }
}

/// Summary of the optimization work performed.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingReport {
    pub examples: usize,
    pub epochs: usize,
    pub initial_average_nll: f64,
    pub final_average_nll: f64,
}

/// An embedding lookup followed by one `tanh` hidden layer and a softmax output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedForwardModel {
    format_version: u32,
    config: FeedForwardConfig,
    embeddings: Matrix,
    input_to_hidden: Matrix,
    hidden_bias: Vec<f64>,
    hidden_to_output: Matrix,
    output_bias: Vec<f64>,
}

struct ForwardPass {
    input: Vec<f64>,
    hidden: Vec<f64>,
    probabilities: Vec<f64>,
}

impl FeedForwardModel {
    /// Initializes a model deterministically from its shape and seed.
    ///
    /// # Errors
    ///
    /// Returns an error when any configured dimension is zero or shape math overflows.
    #[allow(
        clippy::cast_precision_loss,
        reason = "small educational layer dimensions are converted for initialization scaling"
    )]
    pub fn new(config: FeedForwardConfig, seed: u64) -> Result<Self> {
        validate_config(config)?;
        let input_dimension = config
            .context_length
            .checked_mul(config.embedding_dimension)
            .context("input dimension overflow")?;
        let mut rng = StdRng::seed_from_u64(seed);
        let embedding_scale = 1.0 / (config.embedding_dimension as f64).sqrt();
        let hidden_scale = 1.0 / (input_dimension as f64).sqrt();
        let output_scale = 1.0 / (config.hidden_dimension as f64).sqrt();
        Ok(Self {
            format_version: FORMAT_VERSION,
            config,
            embeddings: random_matrix(
                BYTE_VOCAB_SIZE,
                config.embedding_dimension,
                embedding_scale,
                &mut rng,
            ),
            input_to_hidden: random_matrix(
                config.hidden_dimension,
                input_dimension,
                hidden_scale,
                &mut rng,
            ),
            hidden_bias: vec![0.0; config.hidden_dimension],
            hidden_to_output: random_matrix(
                BYTE_VOCAB_SIZE,
                config.hidden_dimension,
                output_scale,
                &mut rng,
            ),
            output_bias: vec![0.0; BYTE_VOCAB_SIZE],
        })
    }

    #[must_use]
    pub const fn config(&self) -> FeedForwardConfig {
        self.config
    }

    /// Trains all parameters with per-example stochastic gradient descent.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid training settings, insufficient corpus
    /// windows, invalid tokens, or non-finite optimization results.
    pub fn train(&mut self, corpus: &Corpus, training: TrainingConfig) -> Result<TrainingReport> {
        if training.epochs == 0 {
            bail!("epochs must be greater than zero");
        }
        if !training.learning_rate.is_finite() || training.learning_rate <= 0.0 {
            bail!("learning rate must be finite and greater than zero");
        }
        let examples: Vec<_> = WindowDataset::new(corpus, self.config.context_length)
            .iter()
            .collect();
        if examples.is_empty() {
            bail!(
                "training corpus has no windows for context length {}",
                self.config.context_length
            );
        }
        let initial_average_nll = self.average_nll(&examples)?;
        let mut order: Vec<usize> = (0..examples.len()).collect();
        let mut rng = StdRng::seed_from_u64(training.seed);
        for _ in 0..training.epochs {
            order.shuffle(&mut rng);
            for &index in &order {
                let example = examples[index];
                let target = *example
                    .target
                    .last()
                    .context("shifted window unexpectedly has no target")?;
                self.train_example(example.input, target, training.learning_rate)?;
            }
        }
        let final_average_nll = self.average_nll(&examples)?;
        if !final_average_nll.is_finite() {
            bail!("training produced a non-finite loss; try a smaller learning rate");
        }
        Ok(TrainingReport {
            examples: examples.len(),
            epochs: training.epochs,
            initial_average_nll,
            final_average_nll,
        })
    }

    /// Saves model configuration and learned parameters as versioned JSON.
    ///
    /// # Errors
    ///
    /// Returns an error when the destination cannot be created or serialized.
    pub fn save(&self, path: &Path) -> Result<()> {
        let file = File::create(path)
            .with_context(|| format!("failed to create model file {}", path.display()))?;
        serde_json::to_writer(BufWriter::new(file), self)?;
        Ok(())
    }

    /// Loads and validates a serialized feed-forward model.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read, decoded, or validated.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open model file {}", path.display()))?;
        let model: Self = serde_json::from_reader(BufReader::new(file))?;
        model.validate()?;
        Ok(model)
    }

    fn forward(&self, context: &[u32]) -> Result<ForwardPass> {
        if context.len() < self.config.context_length {
            bail!(
                "model requires {} context tokens but received {}",
                self.config.context_length,
                context.len()
            );
        }
        let relevant = &context[context.len() - self.config.context_length..];
        let mut input =
            Vec::with_capacity(self.config.context_length * self.config.embedding_dimension);
        for &token in relevant {
            let token = usize::try_from(token)?;
            if token >= BYTE_VOCAB_SIZE {
                bail!("token {token} is outside the byte vocabulary");
            }
            input.extend_from_slice(self.embeddings.row(token)?);
        }
        let mut hidden = self.input_to_hidden.matrix_vector_product(&input)?;
        for (value, bias) in hidden.iter_mut().zip(&self.hidden_bias) {
            *value = (*value + bias).tanh();
        }
        let mut logits = self.hidden_to_output.matrix_vector_product(&hidden)?;
        for (value, bias) in logits.iter_mut().zip(&self.output_bias) {
            *value += bias;
        }
        let probabilities = softmax(&logits)?;
        Ok(ForwardPass {
            input,
            hidden,
            probabilities,
        })
    }

    fn train_example(&mut self, context: &[u32], target: u32, rate: f64) -> Result<()> {
        let target = usize::try_from(target)?;
        if target >= BYTE_VOCAB_SIZE {
            bail!("target token {target} is outside the byte vocabulary");
        }
        let pass = self.forward(context)?;
        let mut output_gradient = pass.probabilities;
        output_gradient[target] -= 1.0;

        let mut hidden_gradient = vec![0.0; self.config.hidden_dimension];
        for (output, &gradient) in output_gradient.iter().enumerate() {
            let weights = self.hidden_to_output.row(output)?;
            for (hidden_index, &weight) in weights.iter().enumerate() {
                hidden_gradient[hidden_index] += weight * gradient;
            }
        }
        for (gradient, &activation) in hidden_gradient.iter_mut().zip(&pass.hidden) {
            *gradient *= 1.0 - activation * activation;
        }

        let mut input_gradient = vec![0.0; pass.input.len()];
        for (hidden_index, &gradient) in hidden_gradient.iter().enumerate() {
            let weights = self.input_to_hidden.row(hidden_index)?;
            for (input_index, &weight) in weights.iter().enumerate() {
                input_gradient[input_index] += weight * gradient;
            }
        }

        for (output, &gradient) in output_gradient.iter().enumerate() {
            let weights = self.hidden_to_output.row_mut(output)?;
            for (weight, &activation) in weights.iter_mut().zip(&pass.hidden) {
                *weight -= rate * gradient * activation;
            }
            self.output_bias[output] -= rate * gradient;
        }
        for (hidden_index, &gradient) in hidden_gradient.iter().enumerate() {
            let weights = self.input_to_hidden.row_mut(hidden_index)?;
            for (weight, &input) in weights.iter_mut().zip(&pass.input) {
                *weight -= rate * gradient * input;
            }
            self.hidden_bias[hidden_index] -= rate * gradient;
        }

        let relevant = &context[context.len() - self.config.context_length..];
        for (position, &token) in relevant.iter().enumerate() {
            let token = usize::try_from(token)?;
            let embedding = self.embeddings.row_mut(token)?;
            let start = position * self.config.embedding_dimension;
            for (dimension, value) in embedding.iter_mut().enumerate() {
                *value -= rate * input_gradient[start + dimension];
            }
        }
        Ok(())
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "the example count is converted to f64 to compute a mean"
    )]
    fn average_nll(&self, examples: &[ShiftedWindow<'_>]) -> Result<f64> {
        let mut total = 0.0;
        for example in examples {
            let target = usize::try_from(
                *example
                    .target
                    .last()
                    .context("shifted window unexpectedly has no target")?,
            )?;
            let pass = self.forward(example.input)?;
            let probability = pass
                .probabilities
                .get(target)
                .context("target is outside the model vocabulary")?;
            total -= probability.ln();
        }
        Ok(total / examples.len() as f64)
    }

    fn validate(&self) -> Result<()> {
        if self.format_version != FORMAT_VERSION {
            bail!("unsupported model format version {}", self.format_version);
        }
        validate_config(self.config)?;
        let input_dimension = self.config.context_length * self.config.embedding_dimension;
        let shapes_are_valid = self.embeddings.rows() == BYTE_VOCAB_SIZE
            && self.embeddings.columns() == self.config.embedding_dimension
            && self.input_to_hidden.rows() == self.config.hidden_dimension
            && self.input_to_hidden.columns() == input_dimension
            && self.hidden_bias.len() == self.config.hidden_dimension
            && self.hidden_to_output.rows() == BYTE_VOCAB_SIZE
            && self.hidden_to_output.columns() == self.config.hidden_dimension
            && self.output_bias.len() == BYTE_VOCAB_SIZE;
        if !shapes_are_valid {
            bail!("serialized model parameter shapes do not match its configuration");
        }
        if self
            .embeddings
            .as_slice()
            .iter()
            .chain(self.input_to_hidden.as_slice())
            .chain(&self.hidden_bias)
            .chain(self.hidden_to_output.as_slice())
            .chain(&self.output_bias)
            .any(|value| !value.is_finite())
        {
            bail!("serialized model contains non-finite parameters");
        }
        Ok(())
    }
}

impl LanguageModel for FeedForwardModel {
    fn vocab_size(&self) -> usize {
        BYTE_VOCAB_SIZE
    }

    fn context_length(&self) -> usize {
        self.config.context_length
    }

    fn next_token_probabilities(&self, context: &[u32]) -> Result<Vec<f64>> {
        Ok(self.forward(context)?.probabilities)
    }

    fn evaluate(&self, corpus: &Corpus) -> Result<Evaluation> {
        let examples: Vec<_> = WindowDataset::new(corpus, self.config.context_length)
            .iter()
            .collect();
        if examples.is_empty() {
            bail!(
                "evaluation corpus has no windows for context length {}",
                self.config.context_length
            );
        }
        let average_nll = self.average_nll(&examples)?;
        Ok(Evaluation {
            average_nll,
            perplexity: average_nll.exp(),
            token_pairs: examples.len(),
        })
    }

    fn generate<R: Rng + ?Sized>(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f64,
        rng: &mut R,
    ) -> Result<Vec<u32>> {
        if prompt.len() < self.config.context_length {
            bail!(
                "prompt must contain at least {} byte tokens",
                self.config.context_length
            );
        }
        let mut output = prompt.to_vec();
        for _ in 0..max_new_tokens {
            let probabilities = self.next_token_probabilities(&output)?;
            output.push(u32::try_from(sample_probabilities(
                &probabilities,
                temperature,
                rng,
            )?)?);
        }
        Ok(output)
    }
}

fn validate_config(config: FeedForwardConfig) -> Result<()> {
    if config.context_length == 0 || config.embedding_dimension == 0 || config.hidden_dimension == 0
    {
        bail!("context, embedding, and hidden dimensions must be greater than zero");
    }
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "small educational dimensions are safely converted for initialization scaling"
)]
fn random_matrix(rows: usize, columns: usize, scale: f64, rng: &mut StdRng) -> Matrix {
    let mut matrix = Matrix::zeros(rows, columns);
    for value in matrix.data_mut() {
        *value = rng.random_range(-scale..scale);
    }
    matrix
}

fn softmax(logits: &[f64]) -> Result<Vec<f64>> {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities: Vec<f64> = logits
        .iter()
        .map(|logit| (*logit - maximum).exp())
        .collect();
    let total: f64 = probabilities.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        bail!("softmax normalization is not finite and positive");
    }
    for probability in &mut probabilities {
        *probability /= total;
    }
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rusty_lm_core::corpus::{Corpus, CorpusFile};
    use rusty_lm_core::model::LanguageModel;
    use tempfile::tempdir;

    use super::{FeedForwardConfig, FeedForwardModel, TrainingConfig};

    fn repeated_corpus() -> Corpus {
        let text = b"abcdabcdabcdabcdabcdabcdabcdabcd";
        Corpus {
            files: vec![CorpusFile {
                path: PathBuf::from("tiny.txt"),
                byte_count: text.len(),
                tokens: text.iter().map(|byte| u32::from(*byte)).collect(),
            }],
        }
    }

    fn small_config() -> FeedForwardConfig {
        FeedForwardConfig {
            context_length: 3,
            embedding_dimension: 4,
            hidden_dimension: 12,
        }
    }

    #[test]
    fn probabilities_are_positive_and_sum_to_one() {
        let model = FeedForwardModel::new(small_config(), 3).unwrap();
        let probabilities = model
            .next_token_probabilities(&[u32::from(b'a'), u32::from(b'b'), u32::from(b'c')])
            .unwrap();
        assert!(probabilities.iter().all(|value| *value > 0.0));
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn training_reduces_loss() {
        let mut model = FeedForwardModel::new(small_config(), 5).unwrap();
        let report = model
            .train(
                &repeated_corpus(),
                TrainingConfig {
                    epochs: 20,
                    learning_rate: 0.05,
                    seed: 9,
                },
            )
            .unwrap();
        assert!(report.final_average_nll < report.initial_average_nll);
        assert!(report.final_average_nll < 0.2);
    }

    #[test]
    fn seeded_training_and_generation_are_deterministic() {
        let mut first = FeedForwardModel::new(small_config(), 7).unwrap();
        let mut second = FeedForwardModel::new(small_config(), 7).unwrap();
        let training = TrainingConfig {
            epochs: 3,
            learning_rate: 0.03,
            seed: 11,
        };
        first.train(&repeated_corpus(), training).unwrap();
        second.train(&repeated_corpus(), training).unwrap();
        assert_eq!(first, second);
        let prompt = [u32::from(b'a'), u32::from(b'b'), u32::from(b'c')];
        assert_eq!(
            first
                .generate(&prompt, 8, 0.7, &mut StdRng::seed_from_u64(13))
                .unwrap(),
            second
                .generate(&prompt, 8, 0.7, &mut StdRng::seed_from_u64(13))
                .unwrap()
        );
    }

    #[test]
    fn save_and_load_preserve_model() {
        let model = FeedForwardModel::new(small_config(), 17).unwrap();
        let directory = tempdir().unwrap();
        let path = directory.path().join("feed-forward.json");
        model.save(&path).unwrap();
        let loaded = FeedForwardModel::load(&path).unwrap();
        assert_eq!(loaded.config(), model.config());
        let context = [u32::from(b'a'), u32::from(b'b'), u32::from(b'c')];
        let original = model.next_token_probabilities(&context).unwrap();
        let restored = loaded.next_token_probabilities(&context).unwrap();
        assert!(
            original
                .iter()
                .zip(restored)
                .all(|(left, right)| (left - right).abs() < 1e-15)
        );
    }

    #[test]
    fn greedy_generation_learns_repeated_pattern() {
        let mut model = FeedForwardModel::new(small_config(), 19).unwrap();
        model
            .train(
                &repeated_corpus(),
                TrainingConfig {
                    epochs: 20,
                    learning_rate: 0.05,
                    seed: 23,
                },
            )
            .unwrap();
        let generated = model
            .generate(
                &[u32::from(b'a'), u32::from(b'b'), u32::from(b'c')],
                5,
                0.0,
                &mut StdRng::seed_from_u64(29),
            )
            .unwrap();
        let bytes: Vec<u8> = generated
            .iter()
            .map(|token| u8::try_from(*token).unwrap())
            .collect();
        assert_eq!(bytes, b"abcdabcd");
    }
}
