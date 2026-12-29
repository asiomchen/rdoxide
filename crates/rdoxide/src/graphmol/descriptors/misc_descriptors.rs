//! Simple descriptors (upstream `GraphMol/Descriptors/MiscDescriptors.{h,cpp}`).

use crate::Result;
use crate::graphmol::fingerprints::FingerprintFuncArguments;
use crate::graphmol::mol_processing::default_morgan_generator;
use crate::graphmol::mol_props::get_avg_mol_wt;
use crate::graphmol::partial_charges::gasteiger::compute_gasteiger_charges;
use crate::graphmol::periodic_table::PeriodicTable;
use crate::graphmol::romol::ROMol;

pub const HEAVY_ATOM_MOL_WT_VERSION: &str = "1.0.0";
pub const NUM_VALENCE_ELECTRONS_VERSION: &str = "1.1.0";
pub const NUM_RADICAL_ELECTRONS_VERSION: &str = "1.1.0";
pub const PARTIAL_CHARGE_VERSION: &str = "1.0.0";
pub const FP_DENSITY_MORGAN_VERSION: &str = "1.0.0";

/// `calcHeavyAtomMolWt`: the average molecular weight without the hydrogens.
pub fn calc_heavy_atom_mol_wt(mol: &ROMol) -> Result<f64> {
    get_avg_mol_wt(mol, true)
}

/// `calcNumValenceElectrons`
pub fn calc_num_valence_electrons(mol: &ROMol) -> Result<i32> {
    let table = PeriodicTable::get();
    let mut res = 0;
    for (i, atom) in mol.atoms().iter().enumerate() {
        res += table.get_n_outer_elecs(atom.atomic_num())? - atom.formal_charge()
            + mol.total_num_hs(i as u32, false)? as i32;
    }
    Ok(res)
}

/// `calcNumRadicalElectrons`
pub fn calc_num_radical_electrons(mol: &ROMol) -> u32 {
    mol.atoms().iter().map(|a| a.num_radical_electrons()).sum()
}

/// `PartialCharges`: the extreme Gasteiger charges, all NaN if any charge is NaN.
#[derive(Clone, Debug)]
pub struct PartialCharges {
    pub charges: Vec<f64>,
    pub max_partial_charge: f64,
    pub min_partial_charge: f64,
    pub max_abs_partial_charge: f64,
    pub min_abs_partial_charge: f64,
}

/// `std::max`, which returns `a` when either value is NaN.
fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min`, which returns `a` when either value is NaN.
fn std_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `calcPartialCharges`
pub fn calc_partial_charges(mol: &mut ROMol) -> Result<PartialCharges> {
    if mol.num_atoms() == 0 {
        return Ok(PartialCharges {
            charges: Vec::new(),
            max_partial_charge: -500.0,
            min_partial_charge: 500.0,
            max_abs_partial_charge: 500.0,
            min_abs_partial_charge: 500.0,
        });
    }
    let charges = compute_gasteiger_charges(mol, 12, false)?;
    let (mut max, mut min) = (-500.0, 500.0);
    for &q in &charges {
        if q.is_nan() {
            (max, min) = (q, q);
        } else {
            max = std_max(max, q);
            min = std_min(min, q);
        }
    }
    Ok(PartialCharges {
        charges,
        max_partial_charge: max,
        min_partial_charge: min,
        max_abs_partial_charge: std_max(min.abs(), max.abs()),
        min_abs_partial_charge: std_min(min.abs(), max.abs()),
    })
}

/// `calcFpDensityMorgan`: the distinct Morgan environments per heavy atom.
pub fn calc_fp_density_morgan(mol: &ROMol, radius: u32) -> Result<f64> {
    let heavy = mol.num_heavy_atoms();
    if heavy == 0 {
        return Ok(0.0);
    }
    let fp = default_morgan_generator(radius)
        .sparse_count_fingerprint(mol, &mut FingerprintFuncArguments::default())?;
    Ok(fp.nonzero_elements().len() as f64 / f64::from(heavy))
}
