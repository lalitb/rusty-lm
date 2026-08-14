use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use crate::tokenizer::Tokenizer;

/// One source file, kept separate so examples never cross file boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusFile {
    pub path: PathBuf,
    pub byte_count: usize,
    pub tokens: Vec<u32>,
}

/// A deterministically ordered collection of source files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Corpus {
    pub files: Vec<CorpusFile>,
}

/// Aggregate information reported after loading a corpus.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CorpusStats {
    pub files: usize,
    pub bytes: usize,
    pub tokens: usize,
}

/// File-level training and validation partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusSplit {
    pub training: Corpus,
    pub validation: Corpus,
}

impl Corpus {
    /// Recursively loads UTF-8 `.txt`, `.md`, and `.rs` files in sorted path order.
    ///
    /// # Errors
    ///
    /// Returns an error if the root is not a directory, traversal fails, or a
    /// supported file cannot be read as UTF-8 text.
    pub fn load(root: &Path, tokenizer: &impl Tokenizer) -> Result<Self> {
        if !root.is_dir() {
            bail!("corpus path is not a directory: {}", root.display());
        }
        let mut paths = Vec::new();
        collect_supported_files(root, &mut paths)?;
        paths.sort();

        let mut files = Vec::with_capacity(paths.len());
        for path in paths {
            let text = fs::read_to_string(&path)
                .with_context(|| format!("failed to read corpus file {}", path.display()))?;
            files.push(CorpusFile {
                path,
                byte_count: text.len(),
                tokens: tokenizer.encode(&text),
            });
        }
        Ok(Self { files })
    }

    /// Computes total files, source bytes, and tokens.
    #[must_use]
    pub fn stats(&self) -> CorpusStats {
        CorpusStats {
            files: self.files.len(),
            bytes: self.files.iter().map(|file| file.byte_count).sum(),
            tokens: self.files.iter().map(|file| file.tokens.len()).sum(),
        }
    }

    /// Splits whole files reproducibly. At least one file is retained for training.
    ///
    /// # Errors
    ///
    /// Returns an error unless `validation_ratio` is in `[0, 1)`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "the validated finite ratio and bounded file count make the rounded conversion intentional"
    )]
    pub fn split(self, validation_ratio: f64, seed: u64) -> Result<CorpusSplit> {
        if !(0.0..1.0).contains(&validation_ratio) {
            bail!("validation ratio must be in [0, 1)");
        }
        let file_count = self.files.len();
        let mut order: Vec<usize> = (0..file_count).collect();
        order.shuffle(&mut StdRng::seed_from_u64(seed));

        let validation_count = if file_count > 1 && validation_ratio > 0.0 {
            ((file_count as f64 * validation_ratio).round() as usize).clamp(1, file_count - 1)
        } else {
            0
        };
        let mut validation_flags = vec![false; file_count];
        for index in order.into_iter().take(validation_count) {
            validation_flags[index] = true;
        }

        let (validation, training): (Vec<_>, Vec<_>) = self
            .files
            .into_iter()
            .enumerate()
            .partition(|(index, _)| validation_flags[*index]);
        Ok(CorpusSplit {
            training: Corpus {
                files: training.into_iter().map(|(_, file)| file).collect(),
            },
            validation: Corpus {
                files: validation.into_iter().map(|(_, file)| file).collect(),
            },
        })
    }
}

fn collect_supported_files(directory: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(directory)
        .with_context(|| format!("failed to scan directory {}", directory.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_supported_files(&path, paths)?;
        } else if file_type.is_file() && is_supported(&path) {
            paths.push(path);
        }
    }
    Ok(())
}

fn is_supported(path: &Path) -> bool {
    matches!(
        path.extension().and_then(OsStr::to_str),
        Some("txt" | "md" | "rs")
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::Corpus;
    use crate::tokenizer::ByteTokenizer;

    #[test]
    fn loads_supported_files_in_sorted_order() {
        let directory = tempdir().unwrap();
        fs::write(directory.path().join("b.rs"), "b").unwrap();
        fs::write(directory.path().join("a.txt"), "a").unwrap();
        fs::write(directory.path().join("ignored.bin"), "x").unwrap();
        let corpus = Corpus::load(directory.path(), &ByteTokenizer).unwrap();
        assert_eq!(corpus.stats().files, 2);
        assert!(corpus.files[0].path.ends_with("a.txt"));
        assert!(corpus.files[1].path.ends_with("b.rs"));
    }

    #[test]
    fn file_level_split_is_deterministic_and_disjoint() {
        let directory = tempdir().unwrap();
        for index in 0..10 {
            fs::write(directory.path().join(format!("{index}.txt")), "data").unwrap();
        }
        let corpus = Corpus::load(directory.path(), &ByteTokenizer).unwrap();
        let first = corpus.clone().split(0.3, 42).unwrap();
        let second = corpus.split(0.3, 42).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.training.files.len(), 7);
        assert_eq!(first.validation.files.len(), 3);
        for file in &first.training.files {
            assert!(
                !first
                    .validation
                    .files
                    .iter()
                    .any(|other| other.path == file.path)
            );
        }
    }
}
