//! Pairs of ring atoms whose relative configuration is fixed by the geometry of
//! a bridged ring system.
//!
//! Ported from RDKit `Code/GraphMol/EnumerateStereoisomers/RingSystemFilter.cpp`
//! (2026.09.3).
//!
//! Copyright (C) 2026 RDKit contributors.
//! Licensed under the BSD 3-Clause license (see LICENSES/RDKit-BSD-3-Clause.txt).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::graphmol::romol::ROMol;
use crate::graphmol::smiles_parse::smarts::{SmartsParserParams, mol_from_smarts};
use crate::graphmol::substruct::{SubstructMatchParameters, substruct_match};
use crate::rdgeneral::utils::count_swaps_to_interconvert;
use crate::{RDKitError, Result};

/// What `*` stands for in [`PATTERNS`].
const RING_ATOM: &str = "[#6-0,#7-0,#7+1,#8-0,#16-0]";

/// SMARTS, and the atoms with a parity. Only whether two parities are the same
/// has a meaning.
#[rustfmt::skip]
const PATTERNS: [(&str, &[(usize, i8)]); 10] = [
    // norbornane
    (
        "*1~*[C-0X4]2*~*[C-0X4]1*2",
        &[(2, -1), (5, 1)],
    ),
    // adamantane
    (
        "*1[C-0X4]2*[C-0X4]3*[C-0X4]1*[C-0X4](*2)*3",
        &[(1, 1), (3, 1), (5, -1), (7, 1)],
    ),
    // bicyclo[3.1.0]hexane
    (
        "*~1~*[C-0X4]2*[C-0X4]2*~1",
        &[(2, -1), (4, -1)],
    ),
    // bicyclo[3.2.1]octane
    (
        "*~1~*[C-0X4]2*~*[C-0X4](*~1)*2",
        &[(2, -1), (5, -1)],
    ),
    // bicyclo[4.1.0]heptane-2,5-dione
    (
        "*-1~*-[C-0X3]-[C-0X4]2*[C-0X4]2-[C-0X3]-1",
        &[(3, 1), (5, 1)],
    ),
    // bicyclo[2.2.2]octane
    (
        "*1~*[C-0X4,N+1X4]2*~*[C-0X4,N+1X4]1*~*2",
        &[(2, 1), (5, -1)],
    ),
    // bicyclo[3.2.2]nonane
    (
        "*~1~*[C-0X4,N+1X4]2*~*[C-0X4,N+1X4](*~1)*~*2",
        &[(2, 1), (5, 1)],
    ),
    // bicyclo[3.1.1]heptane
    (
        "*~1~*[C-0X4,N+1X4]2*[C-0X4,N+1X4](*~1)*2",
        &[(2, -1), (4, -1)],
    ),
    // misc_3
    (
        "*1[C-0X4,N+1X4]2*[C-0X4,N+1X4]3*[C-0X4,N+1X4]4*[C-0X4,N+1X4]2*[C-0X4,N+1X4]4*[C-0X4,N+1X4]13",
        &[(1, 1), (3, -1), (5, -1), (7, 1), (9, -1), (11, -1)],
    ),
    // misc_4
    (
        "*1~*[C-0X4,N+1X4]2*[C-0X4,N+1X4]3*[C-0X4,N+1X4]1[C-0X4,N+1X4]2*~*3",
        &[(2, 1), (4, 1), (6, -1), (7, -1)],
    ),
];

fn patterns() -> &'static [(ROMol, &'static [(usize, i8)])] {
    static CELL: OnceLock<Vec<(ROMol, &'static [(usize, i8)])>> = OnceLock::new();
    CELL.get_or_init(|| {
        PATTERNS
            .iter()
            .map(|&(smarts, parities)| {
                let smarts = smarts.replace('*', RING_ATOM);
                let mol = mol_from_smarts(&smarts, &SmartsParserParams::default());
                let mol = mol.ok().flatten().expect("valid ring system pattern");
                (mol, parities)
            })
            .collect()
    })
}

/// Whether the parity of a pattern atom is flipped in the molecule
/// (`isParitySwapped`).
fn is_parity_swapped(
    mol: &ROMol,
    pattern: &ROMol,
    to_mol: &[u32],
    to_pattern: &BTreeMap<u32, u32>,
    atom: u32,
) -> Result<bool> {
    let mut reference: Vec<i32> = pattern.atom_bonds(atom).map(|b| b.idx() as i32).collect();
    let mut probe: Vec<i32> = mol
        .atom_neighbors(to_mol[atom as usize])
        .map(|nbr| {
            to_pattern
                .get(&nbr)
                .and_then(|&p| pattern.bond_idx_between(atom, p))
                .map_or(-1, |b| b as i32)
        })
        .collect();
    // at most one neighbor is not mapped
    for v in [&mut reference, &mut probe] {
        if v.len() == 3 {
            v.push(-1);
        }
        if v.len() != 4 {
            return Err(RDKitError::invariant("bad number of neighbors"));
        }
    }
    Ok(count_swaps_to_interconvert(&reference, &probe)? % 2 == 1)
}

/// `getRingPatternsParityRelations`: the pairs of atoms, lowest index first,
/// and whether their chiral tags have to be the same.
pub(super) fn ring_parity_relations(mol: &ROMol) -> Result<BTreeSet<(u32, u32, bool)>> {
    let params = SubstructMatchParameters {
        uniquify: false,
        ..Default::default()
    };
    let mut res = BTreeSet::new();
    for (pattern, parities) in patterns() {
        for found in substruct_match(mol, pattern, &params)? {
            let mut to_mol = vec![0; pattern.num_atoms() as usize];
            let mut to_pattern = BTreeMap::new();
            for (q, m) in found {
                to_mol[q as usize] = m as u32;
                to_pattern.insert(m as u32, q as u32);
            }
            // the parities as they are in the molecule
            let mut actual = Vec::new();
            for &(atom, parity) in *parities {
                let swapped = is_parity_swapped(mol, pattern, &to_mol, &to_pattern, atom as u32)?;
                actual.push((to_mol[atom], (parity == 1) ^ swapped));
            }
            for (n, &(a, pa)) in actual.iter().enumerate() {
                for &(b, pb) in &actual[n + 1..] {
                    res.insert((a.min(b), a.max(b), pa == pb));
                }
            }
        }
    }
    Ok(res)
}
