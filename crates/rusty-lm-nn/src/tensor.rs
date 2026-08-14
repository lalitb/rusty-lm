use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// A compact row-major two-dimensional tensor.
///
/// Phase 2 intentionally implements only the operations its neural model needs.
/// Later phases can grow this type while keeping shape checks in one place.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    rows: usize,
    columns: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a matrix filled with zeroes.
    #[must_use]
    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            data: vec![0.0; rows.saturating_mul(columns)],
        }
    }

    /// Creates a matrix from row-major values.
    ///
    /// # Errors
    ///
    /// Returns an error when `data.len()` does not match the requested shape.
    pub fn from_vec(rows: usize, columns: usize, data: Vec<f64>) -> Result<Self> {
        if rows.checked_mul(columns) != Some(data.len()) {
            bail!(
                "matrix shape {rows}x{columns} does not match {} values",
                data.len()
            );
        }
        Ok(Self {
            rows,
            columns,
            data,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns one immutable row.
    ///
    /// # Errors
    ///
    /// Returns an error when `row` is outside the matrix.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.rows {
            bail!("row {row} is outside a matrix with {} rows", self.rows);
        }
        let start = row * self.columns;
        Ok(&self.data[start..start + self.columns])
    }

    /// Returns one mutable row.
    ///
    /// # Errors
    ///
    /// Returns an error when `row` is outside the matrix.
    pub fn row_mut(&mut self, row: usize) -> Result<&mut [f64]> {
        if row >= self.rows {
            bail!("row {row} is outside a matrix with {} rows", self.rows);
        }
        let start = row * self.columns;
        Ok(&mut self.data[start..start + self.columns])
    }

    /// Computes every row's dot product with `input`.
    ///
    /// # Errors
    ///
    /// Returns an error when the input length differs from the column count.
    pub fn matrix_vector_product(&self, input: &[f64]) -> Result<Vec<f64>> {
        if input.len() != self.columns {
            bail!(
                "matrix has {} columns but vector has length {}",
                self.columns,
                input.len()
            );
        }
        Ok(self
            .data
            .chunks_exact(self.columns)
            .map(|row| {
                row.iter()
                    .zip(input)
                    .map(|(left, right)| left * right)
                    .sum()
            })
            .collect())
    }

    pub(crate) fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::Matrix;

    #[test]
    fn matrix_vector_product_uses_rows() {
        let matrix = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            matrix.matrix_vector_product(&[1.0, 0.0, -1.0]).unwrap(),
            vec![-2.0, -2.0]
        );
    }

    #[test]
    fn shape_mismatch_is_an_error() {
        assert!(Matrix::from_vec(2, 2, vec![1.0]).is_err());
        assert!(Matrix::zeros(2, 2).matrix_vector_product(&[1.0]).is_err());
    }
}
