//! `rdoxide.Chem.rdMolDescriptors`: the descriptors that upstream moved from
//! Python to C++ (EState, graph, QED, fragment, spacial score and simple ones).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rdoxide::graphmol::descriptors::fragment_descriptors::{self as frag, FRAGMENT_DEFS};
use rdoxide::graphmol::descriptors::{
    estate, graph_descriptors as graph, misc_descriptors as misc, qed, spacial_score as sps,
};

use crate::errors::IntoPyResult;
use crate::mol::PyMol;
use crate::pyconv::float64_values;
use crate::rdmoldescriptors::bool_arg;

/// Holds the maximum and minimum EState and absolute EState indices [Hall, Mohney and Kier]
#[pyclass(name = "EStates", module = "rdoxide.Chem.rdMolDescriptors", frozen)]
#[derive(Debug)]
pub struct PyEStates(estate::EStates);

#[pymethods]
#[allow(non_snake_case)]
impl PyEStates {
    #[getter]
    fn maxEState(&self) -> f64 {
        self.0.max_estate
    }
    #[getter]
    fn minEState(&self) -> f64 {
        self.0.min_estate
    }
    #[getter]
    fn maxAbsEState(&self) -> f64 {
        self.0.max_abs_estate
    }
    #[getter]
    fn minAbsEState(&self) -> f64 {
        self.0.min_abs_estate
    }
}

/// Computes max and min of Gasteiger partial charges and absolute partial charges
#[pyclass(
    name = "PartialCharges",
    module = "rdoxide.Chem.rdMolDescriptors",
    frozen
)]
#[derive(Debug)]
pub struct PyPartialCharges(misc::PartialCharges);

#[pymethods]
#[allow(non_snake_case)]
impl PyPartialCharges {
    #[getter]
    fn maxPartialCharge(&self) -> f64 {
        self.0.max_partial_charge
    }
    #[getter]
    fn minPartialCharge(&self) -> f64 {
        self.0.min_partial_charge
    }
    #[getter]
    fn maxAbsPartialCharge(&self) -> f64 {
        self.0.max_abs_partial_charge
    }
    #[getter]
    fn minAbsPartialCharge(&self) -> f64 {
        self.0.min_abs_partial_charge
    }
}

/// Functions of a molecule alone: `/// doc, python name, rust name, type, body`.
macro_rules! mol_functions {
    ($($(#[$doc:meta])* $py:literal $name:ident -> $t:ty = |$m:ident| $body:expr;)*) => {
        $($(#[$doc])*
        #[pyfunction]
        #[pyo3(name = $py, signature = (mol))]
        fn $name(mol: &Bound<'_, PyMol>) -> PyResult<$t> {
            let $m = &mut mol.borrow_mut().mol;
            $body
        })*

        fn add_mol_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
            $(m.add_function(wrap_pyfunction!($name, m)?)?;)*
            Ok(())
        }
    };
}

mol_functions! {
    /// Returns the maximum and minimum EState and absolute EState indices for the molecule (Hall, Mohney and Kier, JCICS 31, 76-81 (1991))
    "CalcEStates" calc_estates -> PyEStates = |m| estate::calc_estates(m).map(PyEStates).py();
    /// Returns the EState indices of the atoms (Hall, Mohney and Kier, JCICS 31, 76-81 (1991))
    "CalcEStateIndices" calc_estate_indices -> Vec<f64> = |m| estate::calc_estate_indices(m).py();
    /// Returns the largest EState index
    "CalcMaxEStateIndex" calc_max_estate -> f64 = |m| Ok(estate::calc_estates(m).py()?.max_estate);
    /// Returns the smallest EState index
    "CalcMinEStateIndex" calc_min_estate -> f64 = |m| Ok(estate::calc_estates(m).py()?.min_estate);
    /// Returns the largest absolute EState index
    "CalcMaxAbsEStateIndex" calc_max_abs_estate -> f64 =
        |m| Ok(estate::calc_estates(m).py()?.max_abs_estate);
    /// Returns the smallest absolute EState index
    "CalcMinAbsEStateIndex" calc_min_abs_estate -> f64 =
        |m| Ok(estate::calc_estates(m).py()?.min_abs_estate);
    /// From equations (1),(9) and (10) of Rev. Comp. Chem. vol 2, 367-422, (1991)
    "CalcChi0" calc_chi0 -> f64 = |m| Ok(graph::calc_chi0(m));
    /// From equations (1),(11) and (12) of Rev. Comp. Chem. vol 2, 367-422, (1991)
    "CalcChi1" calc_chi1 -> f64 = |m| Ok(graph::calc_chi1(m));
    /// Returns the average molecular weight ignoring hydrogens
    "CalcHeavyAtomMolWt" calc_heavy_atom_mol_wt -> f64 = |m| misc::calc_heavy_atom_mol_wt(m).py();
    /// Returns the number of valence electrons
    "CalcNumValenceElectrons" calc_num_valence_electrons -> i32 =
        |m| misc::calc_num_valence_electrons(m).py();
    /// Returns the number of radical electrons
    "CalcNumRadicalElectrons" calc_num_radical_electrons -> u32 =
        |m| Ok(misc::calc_num_radical_electrons(m));
    /// Returns the max and min of the Gasteiger partial charges and absolute partial charges. A molecule with no atoms returns -500 for the maximum and 500 for the minimum charge
    "CalcPartialCharges" calc_partial_charges -> PyPartialCharges =
        |m| misc::calc_partial_charges(m).map(PyPartialCharges).py();
    /// Returns the largest Gasteiger partial charge (-500 for a molecule with no atoms)
    "CalcMaxPartialCharge" calc_max_partial_charge -> f64 =
        |m| Ok(misc::calc_partial_charges(m).py()?.max_partial_charge);
    /// Returns the smallest Gasteiger partial charge (500 for a molecule with no atoms)
    "CalcMinPartialCharge" calc_min_partial_charge -> f64 =
        |m| Ok(misc::calc_partial_charges(m).py()?.min_partial_charge);
    /// Returns the largest absolute Gasteiger partial charge
    "CalcMaxAbsPartialCharge" calc_max_abs_partial_charge -> f64 =
        |m| Ok(misc::calc_partial_charges(m).py()?.max_abs_partial_charge);
    /// Returns the smallest absolute Gasteiger partial charge
    "CalcMinAbsPartialCharge" calc_min_abs_partial_charge -> f64 =
        |m| Ok(misc::calc_partial_charges(m).py()?.min_abs_partial_charge);
}

/// Returns the EState_VSA descriptors: the VSA contributions of the atoms binned by EState index (bins defaults to the EState_VSA bins)
#[pyfunction]
#[pyo3(name = "CalcEState_VSA", signature = (mol, bins = None))]
fn calc_estate_vsa(mol: &Bound<'_, PyMol>, bins: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
    estate::calc_estate_vsa(&mut mol.borrow_mut().mol, bins.as_deref()).py()
}

/// Returns the VSA_EState descriptors: the EState indices of the atoms binned by VSA contribution (bins defaults to the VSA_EState bins)
#[pyfunction]
#[pyo3(name = "CalcVSA_EState", signature = (mol, bins = None))]
fn calc_vsa_estate(mol: &Bound<'_, PyMol>, bins: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
    estate::calc_vsa_estate(&mut mol.borrow_mut().mol, bins.as_deref()).py()
}

/// `pyObjectToDistMat`: the row-major values of an (nAtoms, nAtoms) matrix.
fn dist_mat(mol: &Bound<'_, PyMol>, d: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    let Some(d) = d else { return Ok(None) };
    let (values, shape) = float64_values(d.py(), d)?;
    let n = mol.borrow().mol.num_atoms() as usize;
    if shape != [n, n] {
        return Err(PyValueError::new_err(
            "the distance matrix must have shape (nAtoms, nAtoms)",
        ));
    }
    Ok(Some(values))
}

/// Returns Balaban's J value (Chem. Phys. Lett. vol 89, 399-404, (1982)). dMat is an optional (nAtoms, nAtoms) distance matrix to use instead of the bond-order weighted one
#[pyfunction]
#[pyo3(name = "CalcBalabanJ", signature = (mol, dMat = None))]
#[allow(non_snake_case)]
fn calc_balaban_j(mol: &Bound<'_, PyMol>, dMat: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
    let d = dist_mat(mol, dMat)?;
    graph::calc_balaban_j(&mut mol.borrow_mut().mol, d.as_deref()).py()
}

/// Returns Bertz's complexity index (J. Am. Chem. Soc., vol 103, 3599-3601 (1981)). dMat is an optional (nAtoms, nAtoms) distance matrix used to assign the symmetry classes instead of the bond-order weighted one
#[pyfunction]
#[pyo3(name = "CalcBertzCT", signature = (mol, cutoff = 100, dMat = None))]
#[allow(non_snake_case)]
fn calc_bertz_ct(
    mol: &Bound<'_, PyMol>,
    cutoff: u32,
    dMat: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let d = dist_mat(mol, dMat)?;
    graph::calc_bertz_ct(&mut mol.borrow_mut().mol, cutoff, d.as_deref()).py()
}

/// Returns the information content of the coefficients of the characteristic polynomial of the adjacency matrix (Eq 6 of Bonchev & Trinajstic, J. Chem. Phys. vol 67, 4517-4533 (1977)); with avg, divided by the total population. dMat is an optional (nAtoms, nAtoms) distance matrix; the adjacency matrix is taken from its entries equal to 1
#[pyfunction]
#[pyo3(name = "CalcIpc", signature = (mol, avg = None, dMat = None))]
#[allow(non_snake_case)]
fn calc_ipc(
    mol: &Bound<'_, PyMol>,
    avg: Option<&Bound<'_, PyAny>>,
    dMat: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let (avg, d) = (bool_arg(avg, false)?, dist_mat(mol, dMat)?);
    graph::calc_ipc(&mut mol.borrow_mut().mol, avg, d.as_deref()).py()
}

/// Returns the average information content (Eq 7 of Bonchev & Trinajstic). dMat is as for CalcIpc
#[pyfunction]
#[pyo3(name = "CalcAvgIpc", signature = (mol, dMat = None))]
#[allow(non_snake_case)]
fn calc_avg_ipc(mol: &Bound<'_, PyMol>, dMat: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
    let d = dist_mat(mol, dMat)?;
    graph::calc_ipc(&mut mol.borrow_mut().mol, true, d.as_deref()).py()
}

/// Returns the number of distinct Morgan count fingerprint elements of the given radius per heavy atom
#[pyfunction]
#[pyo3(name = "CalcFpDensityMorgan", signature = (mol, radius))]
fn calc_fp_density_morgan(mol: &Bound<'_, PyMol>, radius: u32) -> PyResult<f64> {
    misc::calc_fp_density_morgan(&mol.borrow().mol, radius).py()
}

/// Returns the names of the fragment descriptors (fr_*), in the order used by CalcFragmentDescriptors
#[pyfunction]
#[pyo3(name = "GetFragmentDescriptorNames")]
fn fragment_names(py: Python<'_>) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, FRAGMENT_DEFS.map(|d| d.name))
}

/// Returns the SMARTS of the fragment descriptors, in the order of GetFragmentDescriptorNames
#[pyfunction]
#[pyo3(name = "GetFragmentDescriptorSmarts")]
fn fragment_smarts(py: Python<'_>) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, FRAGMENT_DEFS.map(|d| d.smarts))
}

/// Returns the descriptions of the fragment descriptors, in the order of GetFragmentDescriptorNames
#[pyfunction]
#[pyo3(name = "GetFragmentDescriptorDescriptions")]
fn fragment_descriptions(py: Python<'_>) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, FRAGMENT_DEFS.map(|d| d.description))
}

/// Returns the number of matches of each fragment pattern, in the order of GetFragmentDescriptorNames. Only unique matches are counted unless countUnique is false
#[pyfunction]
#[pyo3(name = "CalcFragmentDescriptors", signature = (mol, countUnique = None))]
#[allow(non_snake_case)]
fn calc_fragment_descriptors(
    mol: &Bound<'_, PyMol>,
    countUnique: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<u32>> {
    frag::calc_fragment_descriptors(&mol.borrow().mol, bool_arg(countUnique, true)?).py()
}

/// Returns the number of matches of one fragment pattern, e.g. 'fr_benzene'. Only unique matches are counted unless countUnique is false
#[pyfunction]
#[pyo3(name = "CalcFragmentDescriptor", signature = (mol, name, countUnique = None))]
#[allow(non_snake_case)]
fn calc_fragment_descriptor(
    mol: &Bound<'_, PyMol>,
    name: &str,
    countUnique: Option<&Bound<'_, PyAny>>,
) -> PyResult<u32> {
    frag::calc_fragment_descriptor(&mol.borrow().mol, name, bool_arg(countUnique, true)?).py()
}

/// `pyObjectToQEDProperties`
fn qed_values(values: Vec<f64>) -> PyResult<qed::QedProperties> {
    values
        .try_into()
        .map_err(|_| PyValueError::new_err("QED properties and weights have 8 values"))
}

/// Returns the properties used by QED: (MW, ALOGP, HBA, HBD, PSA, ROTB, AROM, ALERTS)
#[pyfunction]
#[pyo3(name = "CalcQEDProperties", signature = (mol))]
fn calc_qed_properties<'py>(
    py: Python<'py>,
    mol: &Bound<'py, PyMol>,
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, qed::calc_qed_properties(&mol.borrow().mol).py()?)
}

/// Returns the QED (quantitative estimate of drug-likeness) of a molecule. weights (8 values, in the order of CalcQEDProperties) defaults to the mean weights; if qedProperties is given it is used instead of calculating the properties of mol
#[pyfunction]
#[pyo3(name = "CalcQED", signature = (mol, weights = None, qedProperties = None))]
#[allow(non_snake_case)]
fn calc_qed(
    mol: &Bound<'_, PyMol>,
    weights: Option<Vec<f64>>,
    qedProperties: Option<Vec<f64>>,
) -> PyResult<f64> {
    let weights = weights.map_or(Ok(qed::QED_WEIGHTS_MEAN), qed_values)?;
    match qedProperties {
        Some(p) => Ok(qed::calc_qed_from_properties(&qed_values(p)?, &weights)),
        None => qed::calc_qed(&mol.borrow().mol, &weights).py(),
    }
}

/// Returns the spacial score (SPS) of a molecule, normalized by the number of heavy atoms unless normalize is false
#[pyfunction]
#[pyo3(name = "CalcSPS", signature = (mol, normalize = None))]
fn calc_sps(mol: &Bound<'_, PyMol>, normalize: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
    sps::calc_sps(&mol.borrow().mol, bool_arg(normalize, true)?).py()
}

const VERSIONS: &[(&str, &str)] = &[
    ("_CalcEStateIndices_version", estate::ESTATE_INDICES_VERSION),
    (
        "_CalcMaxEStateIndex_version",
        estate::MAX_ESTATE_INDEX_VERSION,
    ),
    (
        "_CalcMinEStateIndex_version",
        estate::MIN_ESTATE_INDEX_VERSION,
    ),
    (
        "_CalcMaxAbsEStateIndex_version",
        estate::MAX_ABS_ESTATE_INDEX_VERSION,
    ),
    (
        "_CalcMinAbsEStateIndex_version",
        estate::MIN_ABS_ESTATE_INDEX_VERSION,
    ),
    ("_CalcEState_VSA_version", estate::ESTATE_VSA_VERSION),
    ("_CalcVSA_EState_version", estate::VSA_ESTATE_VERSION),
    ("_CalcChi0_version", graph::CHI0_VERSION),
    ("_CalcChi1_version", graph::CHI1_VERSION),
    ("_CalcBalabanJ_version", graph::BALABAN_J_VERSION),
    ("_CalcBertzCT_version", graph::BERTZ_CT_VERSION),
    ("_CalcIpc_version", graph::IPC_VERSION),
    ("_CalcAvgIpc_version", graph::AVG_IPC_VERSION),
    (
        "_CalcHeavyAtomMolWt_version",
        misc::HEAVY_ATOM_MOL_WT_VERSION,
    ),
    (
        "_CalcNumValenceElectrons_version",
        misc::NUM_VALENCE_ELECTRONS_VERSION,
    ),
    (
        "_CalcNumRadicalElectrons_version",
        misc::NUM_RADICAL_ELECTRONS_VERSION,
    ),
    (
        "_CalcMaxPartialCharge_version",
        misc::PARTIAL_CHARGE_VERSION,
    ),
    (
        "_CalcMinPartialCharge_version",
        misc::PARTIAL_CHARGE_VERSION,
    ),
    (
        "_CalcMaxAbsPartialCharge_version",
        misc::PARTIAL_CHARGE_VERSION,
    ),
    (
        "_CalcMinAbsPartialCharge_version",
        misc::PARTIAL_CHARGE_VERSION,
    ),
    (
        "_CalcFpDensityMorgan_version",
        misc::FP_DENSITY_MORGAN_VERSION,
    ),
    (
        "_CalcFragmentDescriptors_version",
        frag::FRAGMENT_DESCRIPTORS_VERSION,
    ),
    ("_CalcQED_version", qed::QED_VERSION),
    ("_CalcSPS_version", sps::SPS_VERSION),
];

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEStates>()?;
    m.add_class::<PyPartialCharges>()?;
    add_mol_functions(m)?;
    m.add_function(wrap_pyfunction!(calc_estate_vsa, m)?)?;
    m.add_function(wrap_pyfunction!(calc_vsa_estate, m)?)?;
    m.add_function(wrap_pyfunction!(calc_balaban_j, m)?)?;
    m.add_function(wrap_pyfunction!(calc_bertz_ct, m)?)?;
    m.add_function(wrap_pyfunction!(calc_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(calc_avg_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(calc_fp_density_morgan, m)?)?;
    m.add_function(wrap_pyfunction!(fragment_names, m)?)?;
    m.add_function(wrap_pyfunction!(fragment_smarts, m)?)?;
    m.add_function(wrap_pyfunction!(fragment_descriptions, m)?)?;
    m.add_function(wrap_pyfunction!(calc_fragment_descriptors, m)?)?;
    m.add_function(wrap_pyfunction!(calc_fragment_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(calc_qed_properties, m)?)?;
    m.add_function(wrap_pyfunction!(calc_qed, m)?)?;
    m.add_function(wrap_pyfunction!(calc_sps, m)?)?;
    for (name, version) in VERSIONS {
        m.add(*name, *version)?;
    }
    Ok(())
}
