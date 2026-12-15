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

pub(crate) fn fusion_sectors<I: Sector>(sectors: &[I]) -> Result<Vec<I>> {
    Ok(match sectors.len() {
        0 => vec![I::unit()],
        1 => vec![sectors[0].clone()],
        _ => {
            let last = sectors
                .last()
                .expect("multi-factor fusion output has a rightmost sector");
            let mut outputs = BTreeSet::new();
            for prefix in fusion_sectors(&sectors[..sectors.len() - 1])? {
                outputs.extend(checked_fusion_outputs(&prefix, last)?);
            }
            outputs.into_iter().collect()
        }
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
