//! EState indices and the EState/VSA hybrid descriptors (upstream
//! `GraphMol/Descriptors/EState.{h,cpp}`): Hall, Mohney and Kier, JCICS 31, 76-81 (1991).

use crate::Result;
use crate::graphmol::descriptors::mol_surf::{assign_contribs_to_bins, get_labute_atom_contribs};
use crate::graphmol::matrices::get_distance_mat_cached;
use crate::graphmol::periodic_table::PeriodicTable;
use crate::graphmol::romol::ROMol;
use crate::rdgeneral::fp::fmuladd;

pub const ESTATE_INDICES_VERSION: &str = "1.0.0";
pub const MAX_ESTATE_INDEX_VERSION: &str = "1.0.0";
pub const MIN_ESTATE_INDEX_VERSION: &str = "1.0.0";
pub const MAX_ABS_ESTATE_INDEX_VERSION: &str = "1.0.0";
pub const MIN_ABS_ESTATE_INDEX_VERSION: &str = "1.0.0";
pub const ESTATE_VSA_VERSION: &str = "1.0.1";
pub const VSA_ESTATE_VERSION: &str = "1.0.0";

/// `estateBins`: the default bins of [`calc_estate_vsa`].
pub const ESTATE_BINS: [f64; 10] = [
    -0.390, 0.290, 0.717, 1.165, 1.540, 1.807, 2.05, 4.69, 9.17, 15.0,
];
/// `vsaEStateBins`: the default bins of [`calc_vsa_estate`].
pub const VSA_ESTATE_BINS: [f64; 9] = [4.78, 5.00, 5.410, 5.740, 6.00, 6.07, 6.45, 7.00, 11.0];

fn principal_quantum_number(atomic_num: u32) -> f64 {
    match atomic_num {
        0..=2 => 1.0,
        3..=10 => 2.0,
        11..=18 => 3.0,
        19..=36 => 4.0,
        37..=54 => 5.0,
        55..=86 => 6.0,
        _ => 7.0,
    }
}

/// `calcEStateIndices`: the EState index of each atom.
pub fn calc_estate_indices(mol: &mut ROMol) -> Result<Vec<f64>> {
    let n = mol.num_atoms() as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    let table = PeriodicTable::get();
    let mut is = vec![0.0; n];
    for (i, value) in is.iter_mut().enumerate() {
        let degree = mol.atom_degree(i as u32);
        if degree > 0 {
            let atomic_num = mol.atom(i as u32).atomic_num();
            let dv =
                table.get_n_outer_elecs(atomic_num)? - mol.total_num_hs(i as u32, false)? as i32;
            let pqn = principal_quantum_number(atomic_num);
            *value = fmuladd(4.0 / (pqn * pqn), f64::from(dv), 1.0) / f64::from(degree);
        }
    }
    let dists = get_distance_mat_cached(mol, false, false, true, "")?;
    let mut accum = vec![0.0; n];
    for i in 0..n {
        for j in i + 1..n {
            let p = dists[i * n + j] + 1.0;
            if p < 1e6 {
                let tmp = (is[i] - is[j]) / (p * p);
                accum[i] += tmp;
                accum[j] -= tmp;
            }
        }
    }
    for (a, i) in accum.iter_mut().zip(&is) {
        *a += i;
    }
    Ok(accum)
}

/// `EStates`: the extreme EState indices, all 0 for a molecule without atoms.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EStates {
    pub estates: Vec<f64>,
    pub max_estate: f64,
    pub min_estate: f64,
    pub max_abs_estate: f64,
    pub min_abs_estate: f64,
}

/// `calcEStates`
pub fn calc_estates(mol: &mut ROMol) -> Result<EStates> {
    let estates = calc_estate_indices(mol)?;
    let Some(&first) = estates.first() else {
        return Ok(EStates::default());
    };
    let abs = || estates.iter().map(|v| v.abs());
    Ok(EStates {
        max_estate: estates.iter().copied().fold(first, f64::max),
        min_estate: estates.iter().copied().fold(first, f64::min),
        max_abs_estate: abs().fold(first.abs(), f64::max),
        min_abs_estate: abs().fold(first.abs(), f64::min),
        estates,
    })
}

/// `calcEState_VSA`: the Labute surface contributions binned by EState index.
pub fn calc_estate_vsa(mol: &mut ROMol, bins: Option<&[f64]>) -> Result<Vec<f64>> {
    let bins = bins.unwrap_or(&ESTATE_BINS);
    let estates = calc_estate_indices(mol)?;
    let volumes = get_labute_atom_contribs(mol, true, true)?.atoms;
    let mut res = vec![0.0; bins.len() + 1];
    assign_contribs_to_bins(&volumes, &estates, bins, &mut res)?;
    Ok(res)
}

/// `calcVSA_EState`: the EState indices binned by Labute surface contribution.
pub fn calc_vsa_estate(mol: &mut ROMol, bins: Option<&[f64]>) -> Result<Vec<f64>> {
    let bins = bins.unwrap_or(&VSA_ESTATE_BINS);
    let estates = calc_estate_indices(mol)?;
    let volumes = get_labute_atom_contribs(mol, true, true)?.atoms;
    let mut res = vec![0.0; bins.len() + 1];
    assign_contribs_to_bins(&estates, &volumes, bins, &mut res)?;
    Ok(res)
}
