use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rusty_lm_bigram::BigramModel;
use rusty_lm_core::{ByteTokenizer, Corpus, LanguageModel, Tokenizer, WindowDataset};
use rusty_lm_nn::{FeedForwardConfig, FeedForwardModel, TrainingConfig};

#[derive(Debug, Parser)]
#[command(
    name = "rusty-lm",
    about = "Learn language models from first principles in Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect supported files and token/window counts.
    CorpusInfo {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value_t = 8)]
        context_length: usize,
    },
    /// Count adjacent byte transitions and save a model.
    TrainBigram {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        validation_ratio: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.01)]
        smoothing: f64,
    },
    /// Train an embedding-based neural model with manual backpropagation.
    TrainFeedForward {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        validation_ratio: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 4)]
        context_length: usize,
        #[arg(long, default_value_t = 8)]
        embedding_dimension: usize,
        #[arg(long, default_value_t = 32)]
        hidden_dimension: usize,
        #[arg(long, default_value_t = 20)]
        epochs: usize,
        #[arg(long, default_value_t = 0.05)]
        learning_rate: f64,
    },
    /// Continue a prompt using a saved model.
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 100)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 1.0)]
        temperature: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Continue a prompt using a saved feed-forward model.
    GenerateFeedForward {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 100)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 1.0)]
        temperature: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Measure NLL and perplexity on a reproducible validation split.
    Evaluate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        validation_ratio: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Evaluate a feed-forward model on a reproducible validation split.
    EvaluateFeedForward {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        validation_ratio: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

#[allow(
    clippy::too_many_lines,
    reason = "keeping the learning CLI dispatch in one linear match makes each end-to-end workflow easy to trace"
)]
fn main() -> Result<()> {
    let cli = Cli::parse();
    let tokenizer = ByteTokenizer;
    match cli.command {
        Command::CorpusInfo {
            corpus,
            context_length,
        } => {
            let corpus = Corpus::load(&corpus, &tokenizer)?;
            let stats = corpus.stats();
            let windows = WindowDataset::new(&corpus, context_length).len();
            println!(
                "files: {}\nbytes: {}\ntokens: {}\nwindows (context {context_length}): {windows}",
                stats.files, stats.bytes, stats.tokens
            );
        }
        Command::TrainBigram {
            corpus,
            output,
            validation_ratio,
            seed,
            smoothing,
        } => {
            let loaded = Corpus::load(&corpus, &tokenizer)?;
            let split = loaded.split(validation_ratio, seed)?;
            if split.training.files.is_empty() {
                bail!("training split contains no supported files");
            }
            let model = BigramModel::train(&split.training, smoothing)?;
            create_parent(&output)?;
            model.save(&output)?;
            let train_stats = split.training.stats();
            println!(
                "trained on {} files and {} tokens",
                train_stats.files, train_stats.tokens
            );
            if !split.validation.files.is_empty() {
                match model.evaluate(&split.validation) {
                    Ok(metrics) => println!(
                        "validation pairs: {}\naverage NLL: {:.6}\nperplexity: {:.6}",
                        metrics.token_pairs, metrics.average_nll, metrics.perplexity
                    ),
                    Err(error) => println!("validation skipped: {error}"),
                }
            }
            println!("saved model: {}", output.display());
        }
        Command::TrainFeedForward {
            corpus,
            output,
            validation_ratio,
            seed,
            context_length,
            embedding_dimension,
            hidden_dimension,
            epochs,
            learning_rate,
        } => {
            let loaded = Corpus::load(&corpus, &tokenizer)?;
            let split = loaded.split(validation_ratio, seed)?;
            if split.training.files.is_empty() {
                bail!("training split contains no supported files");
            }
            let mut model = FeedForwardModel::new(
                FeedForwardConfig {
                    context_length,
                    embedding_dimension,
                    hidden_dimension,
                },
                seed,
            )?;
            let report = model.train(
                &split.training,
                TrainingConfig {
                    epochs,
                    learning_rate,
                    seed,
                },
            )?;
            create_parent(&output)?;
            model.save(&output)?;
            println!(
                "trained {} examples for {} epochs\ninitial training NLL: {:.6}\nfinal training NLL: {:.6}",
                report.examples,
                report.epochs,
                report.initial_average_nll,
                report.final_average_nll
            );
            if !split.validation.files.is_empty() {
                match model.evaluate(&split.validation) {
                    Ok(metrics) => println!(
                        "validation predictions: {}\naverage NLL: {:.6}\nperplexity: {:.6}",
                        metrics.token_pairs, metrics.average_nll, metrics.perplexity
                    ),
                    Err(error) => println!("validation skipped: {error}"),
                }
            }
            println!("saved model: {}", output.display());
        }
        Command::Generate {
            model,
            prompt,
            max_new_tokens,
            temperature,
            seed,
        } => {
            let model = BigramModel::load(&model)?;
            let prompt_tokens = tokenizer.encode(&prompt);
            let generated = model.generate(
                &prompt_tokens,
                max_new_tokens,
                temperature,
                &mut StdRng::seed_from_u64(seed),
            )?;
            let bytes = ByteTokenizer::decode_bytes(&generated)?;
            let text = String::from_utf8_lossy(&bytes);
            print!("{text}");
        }
        Command::GenerateFeedForward {
            model,
            prompt,
            max_new_tokens,
            temperature,
            seed,
        } => {
            let model = FeedForwardModel::load(&model)?;
            let prompt_tokens = tokenizer.encode(&prompt);
            let generated = model.generate(
                &prompt_tokens,
                max_new_tokens,
                temperature,
                &mut StdRng::seed_from_u64(seed),
            )?;
            let bytes = ByteTokenizer::decode_bytes(&generated)?;
            print!("{}", String::from_utf8_lossy(&bytes));
        }
        Command::Evaluate {
            model,
            corpus,
            validation_ratio,
            seed,
        } => {
            let model = BigramModel::load(&model)?;
            let loaded = Corpus::load(&corpus, &tokenizer)?;
            let split = loaded.split(validation_ratio, seed)?;
            let evaluation_corpus = if split.validation.files.is_empty() {
                &split.training
            } else {
                &split.validation
            };
            let metrics = model.evaluate(evaluation_corpus)?;
            println!(
                "files: {}\ntoken pairs: {}\naverage NLL: {:.6}\nperplexity: {:.6}",
                evaluation_corpus.files.len(),
                metrics.token_pairs,
                metrics.average_nll,
                metrics.perplexity
            );
        }
        Command::EvaluateFeedForward {
            model,
            corpus,
            validation_ratio,
            seed,
        } => {
            let model = FeedForwardModel::load(&model)?;
            let loaded = Corpus::load(&corpus, &tokenizer)?;
            let split = loaded.split(validation_ratio, seed)?;
            let evaluation_corpus = if split.validation.files.is_empty() {
                &split.training
            } else {
                &split.validation
            };
            let metrics = model.evaluate(evaluation_corpus)?;
            println!(
                "files: {}\npredictions: {}\naverage NLL: {:.6}\nperplexity: {:.6}",
                evaluation_corpus.files.len(),
                metrics.token_pairs,
                metrics.average_nll,
                metrics.perplexity
            );
        }
    }
    Ok(())
}

fn create_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    Ok(())
}
