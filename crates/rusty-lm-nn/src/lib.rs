//! Small neural-network building blocks implemented directly for learning.

mod feed_forward;
mod tensor;

pub use feed_forward::{FeedForwardConfig, FeedForwardModel, TrainingConfig, TrainingReport};
pub use tensor::Matrix;
