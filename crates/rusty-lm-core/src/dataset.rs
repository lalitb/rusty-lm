use crate::corpus::Corpus;

/// One borrowed next-token training example.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShiftedWindow<'a> {
    pub input: &'a [u32],
    pub target: &'a [u32],
}

/// A zero-copy view over all fixed-length windows in a corpus.
#[derive(Debug)]
pub struct WindowDataset<'a> {
    corpus: &'a Corpus,
    context_length: usize,
}

impl<'a> WindowDataset<'a> {
    /// Creates a dataset. A zero context length produces no examples.
    #[must_use]
    pub const fn new(corpus: &'a Corpus, context_length: usize) -> Self {
        Self {
            corpus,
            context_length,
        }
    }

    /// Iterates over overlapping windows without copying token buffers.
    pub fn iter(&self) -> impl Iterator<Item = ShiftedWindow<'a>> + '_ {
        self.corpus.files.iter().flat_map(move |file| {
            let width = self.context_length.saturating_add(1);
            file.tokens.windows(width).map(|window| ShiftedWindow {
                input: &window[..self.context_length],
                target: &window[1..],
            })
        })
    }

    /// Returns the number of available windows.
    #[must_use]
    pub fn len(&self) -> usize {
        if self.context_length == 0 {
            return 0;
        }
        self.corpus
            .files
            .iter()
            .map(|file| file.tokens.len().saturating_sub(self.context_length))
            .sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::WindowDataset;
    use crate::corpus::{Corpus, CorpusFile};

    #[test]
    fn shifted_windows_are_correct_and_do_not_cross_files() {
        let corpus = Corpus {
            files: vec![
                CorpusFile {
                    path: PathBuf::from("a"),
                    byte_count: 4,
                    tokens: vec![1, 2, 3, 4],
                },
                CorpusFile {
                    path: PathBuf::from("b"),
                    byte_count: 3,
                    tokens: vec![8, 9, 10],
                },
            ],
        };
        let examples: Vec<_> = WindowDataset::new(&corpus, 2).iter().collect();
        assert_eq!(examples.len(), 3);
        assert_eq!(examples[0].input, &[1, 2]);
        assert_eq!(examples[0].target, &[2, 3]);
        assert_eq!(examples[2].input, &[8, 9]);
        assert_eq!(examples[2].target, &[9, 10]);
        assert!(!examples.iter().any(|window| window.input == [4, 8]));
    }
}
