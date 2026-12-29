//! Topological descriptors: Chi0, Chi1, Balaban's J, BertzCT and Ipc
//! (upstream `GraphMol/Descriptors/GraphDescriptors.{h,cpp}`).

use std::collections::{BTreeMap, BTreeSet};

use crate::graphmol::matrices::get_distance_mat_cached;
use crate::graphmol::romol::ROMol;
use crate::ml::info_theory::info_entropy;
use crate::numerics::symmetric_eigenvalues;
use crate::rdgeneral::fp::fmuladd;
use crate::{RDKitError, Result};

pub const CHI0_VERSION: &str = "1.0.0";
pub const CHI1_VERSION: &str = "1.0.0";
pub const BALABAN_J_VERSION: &str = "1.0.0";
pub const BERTZ_CT_VERSION: &str = "2.0.0";
pub const IPC_VERSION: &str = "1.0.0";
pub const AVG_IPC_VERSION: &str = "1.0.0";

/// `calcChi0`: Rev. Comp. Chem. 2, 367-422 (1991), equations 1, 9 and 10.
pub fn calc_chi0(mol: &ROMol) -> f64 {
    (0..mol.num_atoms())
        .map(|i| mol.atom_degree(i))
        .filter(|&d| d != 0)
        .fold(0.0, |res, d| res + (1.0 / f64::from(d)).sqrt())
}

/// `calcChi1`: Rev. Comp. Chem. 2, 367-422 (1991), equations 1, 11 and 12.
pub fn calc_chi1(mol: &ROMol) -> f64 {
    mol.bonds().iter().fold(0.0, |res, b| {
        let c1 = mol.atom_degree(b.begin_atom_idx()) * mol.atom_degree(b.end_atom_idx());
        res + (1.0 / f64::from(c1)).sqrt()
    })
}

/// The caller's distance matrix, or the one of the molecule.
fn distance_mat(
    mol: &mut ROMol,
    dist_mat: Option<&[f64]>,
    use_bo: bool,
    prefix: &str,
) -> Result<Vec<f64>> {
    let n = mol.num_atoms() as usize;
    match dist_mat {
        Some(d) if d.len() != n * n => Err(RDKitError::Value(
            "the distance matrix must have shape (nAtoms, nAtoms)".into(),
        )),
        Some(d) => Ok(d.to_vec()),
        None => get_distance_mat_cached(mol, use_bo, false, true, prefix),
    }
}

/// `calcBalabanJ`: Chem. Phys. Lett. 89, 399-404 (1982).
pub fn calc_balaban_j(mol: &mut ROMol, dist_mat: Option<&[f64]>) -> Result<f64> {
    let n = mol.num_atoms() as usize;
    if n == 0 {
        return Ok(0.0);
    }
    let d = distance_mat(mol, dist_mat, true, "Balaban")?;
    let mut s = vec![0.0; n];
    for row in d.chunks(n) {
        for (total, v) in s.iter_mut().zip(row) {
            *total += v;
        }
    }
    // the pairs of bonded atoms in the order of the upper triangle
    let pairs: BTreeSet<(u32, u32)> = mol
        .bonds()
        .iter()
        .map(|b| (b.begin_atom_idx(), b.end_atom_idx()))
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    let sum = pairs.iter().fold(0.0, |sum, &(i, j)| {
        sum + 1.0 / (s[i as usize] * s[j as usize]).sqrt()
    });
    let q = mol.num_bonds() as i32;
    let mu = q - n as i32 + 1;
    Ok(if mu + 1 != 0 {
        f64::from(q) / f64::from(mu + 1) * sum
    } else {
        0.0
    })
}

/// Sums per key, kept in the order the keys first appear.
struct OrderedSums<K> {
    index: BTreeMap<K, usize>,
    values: Vec<f64>,
}

impl<K: Ord> OrderedSums<K> {
    fn new() -> Self {
        OrderedSums {
            index: BTreeMap::new(),
            values: Vec::new(),
        }
    }

    fn add(&mut self, key: K, value: f64) {
        let next = self.values.len();
        let idx = *self.index.entry(key).or_insert(next);
        if idx == next {
            self.values.push(value);
        } else {
            self.values[idx] += value;
        }
    }
}

/// `calcBertzCT`: J. Am. Chem. Soc. 103, 3599-3601 (1981). Atoms are
/// equivalent if their sorted distances agree up to the `cutoff`-th.
pub fn calc_bertz_ct(mol: &mut ROMol, cutoff: u32, dist_mat: Option<&[f64]>) -> Result<f64> {
    let n = mol.num_atoms() as usize;
    if n < 2 {
        return Ok(0.0);
    }
    // the neighbours of each atom in index order, with the bond orders
    let mut neighbors: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    for bond in mol.bonds() {
        let (a, b) = (bond.begin_atom_idx() as usize, bond.end_atom_idx() as usize);
        let order = if bond.is_aromatic() {
            1.5
        } else {
            bond.bond_type_as_double()?
        };
        neighbors[a].insert(b, order);
        neighbors[b].insert(a, order);
    }

    let d = distance_mat(mol, dist_mat, true, "Balaban")?;
    let mut keys_seen: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    let mut classes = Vec::with_capacity(n);
    for row in d.chunks(n) {
        let mut row = row.to_vec();
        row.sort_by(f64::total_cmp);
        row.truncate(cutoff as usize);
        let key = row.iter().map(|v| format!("{v:.4}")).collect();
        let next = keys_seen.len();
        classes.push(*keys_seen.entry(key).or_insert(next));
    }

    // bonds have no central atom, connections are centred on the hinge atom
    let mut connections: OrderedSums<(Option<usize>, usize, usize)> = OrderedSums::new();
    let mut atom_types: OrderedSums<u32> = OrderedSums::new();
    for (hinge, nbrs) in neighbors.iter().enumerate() {
        atom_types.add(mol.atom(hinge as u32).atomic_num(), 1.0);
        let hinge_class = classes[hinge];
        let nbrs: Vec<(usize, f64)> = nbrs.iter().map(|(&i, &o)| (i, o)).collect();
        for (k, &(i, order_i)) in nbrs.iter().enumerate() {
            let class_i = classes[i];
            if order_i > 1.0 && i > hinge {
                connections.add(
                    (None, hinge_class.min(class_i), hinge_class.max(class_i)),
                    order_i * (order_i - 1.0) / 2.0,
                );
            }
            for &(j, order_j) in &nbrs[k + 1..] {
                let class_j = classes[j];
                connections.add(
                    (
                        Some(hinge_class),
                        class_i.min(class_j),
                        class_i.max(class_j),
                    ),
                    order_i * order_j,
                );
            }
        }
    }
    let mut connections = connections.values;
    if connections.is_empty() {
        connections.push(1.0);
    }
    let total = connections.iter().fold(0.0, |a, v| a + v);
    let connection_ie = total * (info_entropy(&connections) + total.ln() / std::f64::consts::LN_2);
    let atom_type_ie = n as f64 * info_entropy(&atom_types.values);
    Ok(atom_type_ie + connection_ie)
}

/// `calcIpc`: the information content of the coefficients of the characteristic
/// polynomial of the adjacency matrix, J. Chem. Phys. 67, 4517-4533 (1977).
/// With `avg` it is divided by the total population. Atoms at distance 1 are adjacent.
pub fn calc_ipc(mol: &mut ROMol, avg: bool, dist_mat: Option<&[f64]>) -> Result<f64> {
    let n = mol.num_atoms() as usize;
    let mut roots = if n == 0 {
        Vec::new()
    } else {
        let adjacency: Vec<f64> = distance_mat(mol, dist_mat, false, "")?
            .iter()
            .map(|&d| if d == 1.0 { 1.0 } else { 0.0 })
            .collect();
        symmetric_eigenvalues(n, &adjacency)?
    };
    // multiplying the roots by increasing magnitude keeps the precision
    roots.sort_by(|x, y| x.abs().total_cmp(&y.abs()));
    let mut poly = vec![1.0];
    for r in roots {
        poly.push(0.0);
        for i in (1..poly.len()).rev() {
            poly[i] = fmuladd(-r, poly[i - 1], poly[i]);
        }
    }
    for v in &mut poly {
        *v = f64::abs(*v);
    }
    let entropy = info_entropy(&poly);
    Ok(if avg {
        entropy
    } else {
        poly.iter().fold(0.0, |a, v| a + v) * entropy
    })
}
