use anyhow::Result;
use rand::Rng;

use crate::corpus::Corpus;

/// Evaluation metrics over observed next-token pairs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evaluation {
    pub average_nll: f64,
    pub perplexity: f64,
    pub token_pairs: usize,
}

/// Minimal interface shared by this bigram and future language models.
pub trait LanguageModel {
    fn vocab_size(&self) -> usize;
    /// Returns the number of previous tokens used for one prediction.
    fn context_length(&self) -> usize;
    /// Computes the next-token distribution.
    ///
    /// # Errors
    ///
    /// Returns an error when the context is too short or contains invalid tokens.
    fn next_token_probabilities(&self, context: &[u32]) -> Result<Vec<f64>>;
    /// Scores the adjacent token pairs in a corpus.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid tokens or a corpus with no token pairs.
    fn evaluate(&self, corpus: &Corpus) -> Result<Evaluation>;
    /// Extends a prompt by repeatedly choosing a next token.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty prompt, invalid token, temperature, or
    /// probability distribution.
    fn generate<R: Rng + ?Sized>(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f64,
        rng: &mut R,
    ) -> Result<Vec<u32>>;
}
