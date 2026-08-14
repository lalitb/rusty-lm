use anyhow::{Result, bail};
use rand::Rng;
use rand::distr::{Distribution, Open01};

/// Samples an index after applying temperature. Zero temperature is greedy.
///
/// # Errors
///
/// Returns an error for an empty distribution, invalid temperature, or a
/// distribution without finite positive weight.
pub fn sample_probabilities<R: Rng + ?Sized>(
    probabilities: &[f64],
    temperature: f64,
    rng: &mut R,
) -> Result<usize> {
    if probabilities.is_empty() {
        bail!("cannot sample an empty probability distribution");
    }
    if !temperature.is_finite() || temperature < 0.0 {
        bail!("temperature must be finite and non-negative");
    }
    if temperature == 0.0 {
        return probabilities
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .ok_or_else(|| anyhow::anyhow!("empty probability distribution"));
    }

    let exponent = 1.0 / temperature;
    let weights: Vec<f64> = probabilities.iter().map(|p| p.powf(exponent)).collect();
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        bail!("probability distribution has no finite positive weight");
    }
    let draw: f64 = Open01.sample(rng);
    let mut threshold = draw * total;
    for (index, weight) in weights.iter().enumerate() {
        threshold -= weight;
        if threshold <= 0.0 {
            return Ok(index);
        }
    }
    Ok(weights.len() - 1)
}
