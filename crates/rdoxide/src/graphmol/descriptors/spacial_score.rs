//! The spacial score (upstream `GraphMol/Descriptors/SpacialScore.{h,cpp}`):
//! Krzyzanowski et al., J. Med. Chem. 2023, doi 10.1021/acs.jmedchem.3c00689.

use crate::Result;
use crate::graphmol::atom::HybridizationType;
use crate::graphmol::bond::{BondStereo, BondType};
use crate::graphmol::chirality::find_stereo::{StereoType, find_potential_stereo};
use crate::graphmol::chirality::legacy::find_potential_stereo_bonds;
use crate::graphmol::find_rings::find_sssr;
use crate::graphmol::romol::ROMol;

pub const SPS_VERSION: &str = "1.0.0";

/// `calcSPS`: with `normalize` the score is divided by the number of heavy atoms.
pub fn calc_sps(mol: &ROMol, normalize: bool) -> Result<f64> {
    let mut mol = mol.clone();
    find_potential_stereo_bonds(&mut mol, false)?;
    let mut is_stereo = vec![false; mol.num_atoms() as usize];
    for si in find_potential_stereo(&mut mol, false, true)? {
        if si.stereo_type == StereoType::AtomTetrahedral {
            is_stereo[si.centered_on as usize] = true;
        }
    }
    for bond in mol.bonds() {
        if bond.bond_type() == BondType::Double && bond.stereo() != BondStereo::StereoNone {
            is_stereo[bond.begin_atom_idx() as usize] = true;
            is_stereo[bond.end_atom_idx() as usize] = true;
        }
    }
    if !mol.ring_info().is_sssr_or_better() {
        find_sssr(&mut mol, false, false)?;
    }
    let mut score = 0;
    for i in 0..mol.num_atoms() {
        let atom = mol.atom(i);
        let hybridization = match atom.hybridization() {
            HybridizationType::SP => 1,
            HybridizationType::SP2 => 2,
            HybridizationType::SP3 => 3,
            _ => 4,
        };
        let stereo = if is_stereo[i as usize] { 2 } else { 1 };
        let in_ring = !atom.is_aromatic() && mol.ring_info().num_atom_rings(i)? != 0;
        let ring = if in_ring { 2 } else { 1 };
        let degree = mol.atom_degree(i) as i32;
        score += hybridization * stereo * ring * degree * degree;
    }
    let score = f64::from(score);
    Ok(match (normalize, mol.num_heavy_atoms()) {
        (false, _) => score,
        (true, 0) => 0.0,
        (true, heavy) => score / f64::from(heavy),
    })
}
