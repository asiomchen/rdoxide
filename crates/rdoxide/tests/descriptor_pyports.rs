//! Ports of upstream `Descriptors/catch_pyports.cpp`: the descriptors that
//! used to be Python-only, against the reference values upstream generated
//! with the Python code.

use rdoxide::RDKitError;
use rdoxide::graphmol::descriptors::estate::{calc_estate_vsa, calc_estates, calc_vsa_estate};
use rdoxide::graphmol::descriptors::fragment_descriptors::{
    FRAGMENT_DEFS, calc_fragment_descriptor, calc_fragment_descriptors,
};
use rdoxide::graphmol::descriptors::graph_descriptors::{
    calc_balaban_j, calc_bertz_ct, calc_chi0, calc_chi1, calc_ipc,
};
use rdoxide::graphmol::descriptors::misc_descriptors::{
    calc_fp_density_morgan, calc_heavy_atom_mol_wt, calc_num_radical_electrons,
    calc_num_valence_electrons, calc_partial_charges,
};
use rdoxide::graphmol::descriptors::qed::{
    QED_WEIGHTS_MAX, QED_WEIGHTS_MEAN, QED_WEIGHTS_NONE, calc_qed, calc_qed_from_properties,
    calc_qed_properties,
};
use rdoxide::graphmol::descriptors::spacial_score::calc_sps;
use rdoxide::graphmol::matrices::get_distance_mat;
use rdoxide::graphmol::romol::ROMol;
use rdoxide::graphmol::smiles_parse::{SmilesParserParams, mol_from_smiles};

const REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../upstream/rdkit/Code/GraphMol/Descriptors/test_data/py_descriptor_reference.tsv"
);

fn smi(s: &str) -> ROMol {
    mol_from_smiles(s, &SmilesParserParams::default())
        .unwrap()
        .unwrap()
}

fn value(m: &mut ROMol, name: &str) -> f64 {
    if let Some(i) = name.strip_prefix("EState_VSA") {
        return calc_estate_vsa(m, None).unwrap()[i.parse::<usize>().unwrap() - 1];
    }
    if let Some(i) = name.strip_prefix("VSA_EState") {
        return calc_vsa_estate(m, None).unwrap()[i.parse::<usize>().unwrap() - 1];
    }
    if let Some(r) = name.strip_prefix("FpDensityMorgan") {
        return calc_fp_density_morgan(m, r.parse().unwrap()).unwrap();
    }
    if name.starts_with("fr_") {
        return f64::from(calc_fragment_descriptor(m, name, true).unwrap());
    }
    match name {
        "MaxAbsEStateIndex" => calc_estates(m).unwrap().max_abs_estate,
        "MaxEStateIndex" => calc_estates(m).unwrap().max_estate,
        "MinAbsEStateIndex" => calc_estates(m).unwrap().min_abs_estate,
        "MinEStateIndex" => calc_estates(m).unwrap().min_estate,
        "qed" => calc_qed(m, &QED_WEIGHTS_MEAN).unwrap(),
        "SPS" => calc_sps(m, true).unwrap(),
        "HeavyAtomMolWt" => calc_heavy_atom_mol_wt(m).unwrap(),
        "NumValenceElectrons" => f64::from(calc_num_valence_electrons(m).unwrap()),
        "NumRadicalElectrons" => f64::from(calc_num_radical_electrons(m)),
        "MaxPartialCharge" => calc_partial_charges(m).unwrap().max_partial_charge,
        "MinPartialCharge" => calc_partial_charges(m).unwrap().min_partial_charge,
        "MaxAbsPartialCharge" => calc_partial_charges(m).unwrap().max_abs_partial_charge,
        "MinAbsPartialCharge" => calc_partial_charges(m).unwrap().min_abs_partial_charge,
        "AvgIpc" => calc_ipc(m, true, None).unwrap(),
        "Ipc" => calc_ipc(m, false, None).unwrap(),
        "BalabanJ" => calc_balaban_j(m, None).unwrap(),
        "BertzCT" => calc_bertz_ct(m, 100, None).unwrap(),
        "Chi0" => calc_chi0(m),
        "Chi1" => calc_chi1(m),
        _ => panic!("no function for {name}"),
    }
}

#[test]
fn values_match_the_python_reference() {
    let text = std::fs::read_to_string(REFERENCE).unwrap();
    let mut lines = text.lines();
    let names: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let mut n_mols = 0;
    let mut wrong = Vec::new();
    for line in lines {
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), names.len());
        let mut m = smi(fields[0]);
        n_mols += 1;
        for (name, field) in names.iter().zip(&fields).skip(1) {
            let expected: f64 = field.parse().unwrap();
            let got = value(&mut m, name);
            let diff = (got - expected).abs();
            let same = if expected.is_nan() {
                got.is_nan()
            } else {
                diff <= 1e-8 * got.abs().max(expected.abs()) || diff <= 1e-10
            };
            if !same {
                wrong.push(format!("{} {name}: {got}, expected {expected}", fields[0]));
            }
        }
    }
    assert!(n_mols > 50);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn simple_descriptors() {
    for (s, expected) in [("CC", 14), ("C(=O)O", 18), ("C(=O)[O-]", 18), ("C(=O)", 12)] {
        assert_eq!(
            calc_num_valence_electrons(&smi(s)).unwrap(),
            expected,
            "{s}"
        );
    }
    for (s, expected) in [
        ("CC", 0),
        ("C[CH3]", 0),
        ("C[CH2]", 1),
        ("C[CH]", 2),
        ("C[C]", 3),
    ] {
        assert_eq!(calc_num_radical_electrons(&smi(s)), expected, "{s}");
    }
    assert!((calc_heavy_atom_mol_wt(&smi("[NH4+].[Cl-]")).unwrap() - 49.46).abs() < 0.01);
}

#[test]
fn empty_molecule() {
    let mut m = ROMol::default();
    for name in [
        "Chi0",
        "BalabanJ",
        "BertzCT",
        "Ipc",
        "MaxEStateIndex",
        "FpDensityMorgan2",
        "SPS",
    ] {
        assert_eq!(value(&mut m, name), 0.0, "{name}");
    }
    assert_eq!(value(&mut m, "MaxPartialCharge"), -500.0);
    assert_eq!(value(&mut m, "MinPartialCharge"), 500.0);
}

#[test]
fn qed_of_the_paper_examples() {
    for (s, expected) in [
        ("N=C(CCSCc1csc(N=C(N)N)n1)NS(N)(=O)=O", 0.253),
        ("CNC(=NCCSCc1nc[nH]c1C)NC#N", 0.234),
        ("CCCCCNC(=N)NN=Cc1c[nH]c2ccc(CO)cc12", 0.234),
    ] {
        let m = smi(s);
        let qed = calc_qed(&m, &QED_WEIGHTS_MEAN).unwrap();
        assert!((qed - expected).abs() < 0.001, "{s}: {qed}");
        let props = calc_qed_properties(&m).unwrap();
        assert_eq!(calc_qed_from_properties(&props, &QED_WEIGHTS_MEAN), qed);
        assert_ne!(
            calc_qed_from_properties(&props, &QED_WEIGHTS_MAX),
            calc_qed_from_properties(&props, &QED_WEIGHTS_NONE)
        );
    }
}

#[test]
fn fragment_counts() {
    let aspirin = smi("OC(=O)c1ccccc1OC(=O)C");
    for name in ["fr_benzene", "fr_ester", "fr_COO"] {
        assert_eq!(
            calc_fragment_descriptor(&aspirin, name, true).unwrap(),
            1,
            "{name}"
        );
    }
    assert!(matches!(
        calc_fragment_descriptor(&aspirin, "fr_not_there", true),
        Err(RDKitError::Key(_))
    ));
    // the benzene ring matches 12 times without uniquifying
    let phenol = smi("c1ccccc1O");
    let idx = FRAGMENT_DEFS
        .iter()
        .position(|d| d.name == "fr_benzene")
        .unwrap();
    assert_eq!(calc_fragment_descriptors(&phenol, true).unwrap()[idx], 1);
    assert_eq!(calc_fragment_descriptors(&phenol, false).unwrap()[idx], 12);
}

#[test]
fn avg_ipc_is_stable_for_long_chains() {
    let mut prev = 0.0;
    for n in (20..=200).step_by(20) {
        let v = calc_ipc(&mut smi(&"C".repeat(n)), true, None).unwrap();
        assert!(v > prev && v < (n as f64 + 1.0).log2(), "n={n}: {v}");
        prev = v;
    }
    // the polynomial of a path graph is sum_k (-1)^k binom(n-k, k) x^(n-2k)
    let coeffs = [1.0, 7.0, 15.0, 10.0, 1.0];
    let total: f64 = coeffs.iter().sum();
    let entropy: f64 = coeffs.iter().map(|c| -c / total * (c / total).log2()).sum();
    let mut m = smi("CCCCCCCC");
    assert!((calc_ipc(&mut m, true, None).unwrap() - entropy).abs() < 1e-10);
    assert!((calc_ipc(&mut m, false, None).unwrap() - total * entropy).abs() < 1e-8);
}

#[test]
fn a_distance_matrix_replaces_the_one_of_the_molecule() {
    let mut m = smi("CCC(=O)O");
    let topo = get_distance_mat(&m);
    let doubled: Vec<f64> = topo.iter().map(|d| d * 2.0).collect();
    assert_eq!(
        calc_ipc(&mut m, false, Some(&topo)).unwrap(),
        calc_ipc(&mut m, false, None).unwrap()
    );
    // no entries equal to 1, so there are no edges
    assert_eq!(calc_ipc(&mut m, false, Some(&doubled)).unwrap(), 0.0);
    let j = calc_balaban_j(&mut m, Some(&topo)).unwrap();
    assert!((calc_balaban_j(&mut m, Some(&doubled)).unwrap() - j / 2.0).abs() < 1e-12);
    let same = vec![100.0; topo.len()];
    assert_ne!(
        calc_bertz_ct(&mut m, 100, Some(&same)).unwrap(),
        calc_bertz_ct(&mut m, 100, None).unwrap()
    );
    assert!(calc_balaban_j(&mut m, Some(&[1.0])).is_err());
}
