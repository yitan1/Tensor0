//! Typed sector values and TensorKit-like sector rules.

use std::collections::BTreeSet;

use crate::error::{Result, Tensor0Error};

mod fermion_parity;
mod product;
mod product_ordering;
mod spec;
mod su2;
mod traits;
mod trivial;
mod u1;
pub(crate) mod wigner_symbols;
mod zn;

pub use fermion_parity::FermionParity;
pub use product::{
    FermionNumber, FermionParitySU2Irrep, FermionParityU1Irrep, FermionParityU1SU2Irrep,
    ProductSector, U1SU2Irrep,
};
pub use spec::{GroupSpec, SectorSpec};
pub use su2::SU2Irrep;
pub use traits::{
    BraidingStyle, EncodedSectorValue, FusionStyle, Sector, SectorCardinality, SectorTuple,
    SectorValues, SortKey,
};
pub use trivial::Trivial;
pub use u1::U1Irrep;
pub use zn::{Z2Irrep, Z3Irrep, Z4Irrep, ZNIrrep};

// Forward fusion must produce a channel. Reverse searches may instead skip
// unrepresentable candidates: they cannot match a reachable prefix.
pub(crate) fn checked_fusion_outputs<'a, I: Sector>(
    left: &'a I,
    right: &'a I,
) -> Result<impl Iterator<Item = I> + 'a> {
    let overflow = || {
        Tensor0Error::Message("fusion output exceeds the representable sector range".to_string())
    };
    if left.fusion_range_truncated(right) {
        return Err(overflow());
    }
    let mut outputs = left.fusion_outputs(right).peekable();
    outputs.peek().ok_or_else(overflow)?;
    Ok(outputs)
}

// Reverse SU(2) fusion can enumerate an enormous range even when the prefix
// has a single channel. Compare its width with an upper bound on the number
// of prefix channels, before constructing any product-sector iterators.
pub(crate) fn visit_prefix_candidates<'a, I: Sector>(
    target: &I,
    last: &I,
    prefix: impl Iterator<Item = &'a [I]> + Clone,
    visit: impl FnMut(I) -> Result<()>,
) -> Result<()> {
    let width = target.quantum_dim().min(last.quantum_dim());
    if width > 1 {
        let mut bound = 1usize;
        for factor in prefix.clone() {
            let dim = factor
                .iter()
                .fold(0usize, |sum, s| sum.saturating_add(s.quantum_dim()));
            bound = bound.saturating_mul(dim);
            if bound >= width {
                break;
            }
        }
        if bound < width {
            return reachable_sectors(prefix)?.into_iter().try_for_each(visit);
        }
    }
    target.fusion_outputs(&last.dual()).try_for_each(visit)
}

pub(crate) fn reachable_sectors<'a, I: Sector>(
    factors: impl Iterator<Item = &'a [I]>,
) -> Result<Vec<I>> {
    let mut reachable = BTreeSet::from([I::unit()]);
    for factor in factors {
        let mut next = BTreeSet::new();
        for prefix in &reachable {
            for sector in factor {
                next.extend(checked_fusion_outputs(prefix, sector)?);
            }
        }
        reachable = next;
    }
    Ok(reachable.into_iter().collect())
}

pub(crate) fn fusion_sectors<I: Sector>(sectors: &[I]) -> Result<Vec<I>> {
    Ok(match sectors.len() {
        0 => vec![I::unit()],
        1 => vec![sectors[0].clone()],
        _ => reachable_sectors(sectors.iter().map(std::slice::from_ref))?,
    })
}

fn require_width(value: &[i64], expected: usize) -> Result<()> {
    if value.len() == expected {
        Ok(())
    } else {
        Err(Tensor0Error::BadSectorWidth {
            expected,
            actual: value.len(),
        })
    }
}
