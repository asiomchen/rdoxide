//! QED, the quantitative estimate of drug-likeness (upstream
//! `GraphMol/Descriptors/QED.{h,cpp}`): Bickerton et al., Nature Chemistry 4, 90-98 (2012).

use std::sync::OnceLock;

use crate::graphmol::chem_transforms::delete_substructs;
use crate::graphmol::descriptors::lipinski::{
    NumRotatableBondsOptions, calc_num_hbd, calc_num_rotatable_bonds,
};
use crate::graphmol::descriptors::{crippen, mol_surf};
use crate::graphmol::find_rings::find_sssr;
use crate::graphmol::mol_ops::add_hs::{RemoveHsParameters, remove_hs};
use crate::graphmol::mol_props::get_avg_mol_wt;
use crate::graphmol::romol::ROMol;
use crate::graphmol::smiles_parse::smarts::{SmartsParserParams, mol_from_smarts};
use crate::graphmol::substruct::{SubstructMatchParameters, substruct_match};
use crate::rdgeneral::fp::fmuladd;
use crate::{RDKitError, Result};

pub const QED_VERSION: &str = "1.1.0";

/// `QEDProperties`: MW, ALOGP, HBA, HBD, PSA, ROTB, AROM and ALERTS, in that
/// order. The same layout holds the weights.
pub type QedProperties = [f64; 8];

pub const QED_WEIGHTS_MAX: QedProperties = [0.50, 0.25, 0.00, 0.50, 0.00, 0.50, 0.25, 1.00];
pub const QED_WEIGHTS_MEAN: QedProperties = [0.66, 0.46, 0.05, 0.61, 0.06, 0.65, 0.48, 0.95];
pub const QED_WEIGHTS_NONE: QedProperties = [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00];

/// `ADSParameter` (A, B, C, D, E, F, DMAX) of each property.
#[rustfmt::skip]
const ADS_PARAMETERS: [[f64; 7]; 8] = [
    [2.817065973, 392.5754953, 290.7489764, 2.419764353, 49.22325677, 65.37051707, 104.9805561],
    [3.172690585, 137.8624751, 2.534937431, 4.581497897, 0.822739154, 0.576295591, 131.3186604],
    [2.948620388, 160.4605972, 3.615294657, 4.435986202, 0.290141953, 1.300669958, 148.7763046],
    [1.618662227, 1010.051101, 0.985094388, 0.000000001, 0.713820843, 0.920922555, 258.1632616],
    [1.876861559, 125.2232657, 62.90773554, 87.83366614, 12.01999824, 28.51324732, 104.5686167],
    [0.010000000, 272.4121427, 2.558379970, 1.565547684, 1.271567166, 2.758063707, 105.4420403],
    [3.217788970, 957.7374108, 2.274627939, 0.000000001, 1.317690384, 0.375760881, 312.3372610],
    [0.010000000, 1199.094025, -0.09002883, 0.000000001, 0.185904477, 0.875193782, 417.7253140],
];

/// `ads`: the asymmetric double sigmoidal desirability function.
fn ads(x: f64, [a, b, c, d, e, f, dmax]: [f64; 7]) -> f64 {
    let exp1 = 1.0 + (-(x - c + d / 2.0) / e).exp();
    let exp2 = 1.0 + (-(x - c - d / 2.0) / f).exp();
    fmuladd(b / exp1, 1.0 - 1.0 / exp2, a) / dmax
}

#[rustfmt::skip]
const ACCEPTOR_SMARTS: [&str; 11] = [
    r"[oH0;X2]",
    r"[OH1;X2;v2]",
    r"[OH0;X2;v2]",
    r"[OH0;X1;v2]",
    r"[O-;X1]",
    r"[SH0;X2;v2]",
    r"[SH0;X1;v2]",
    r"[S-;X1]",
    r"[nH0;X2]",
    r"[NH0;X1;v3]",
    r"[$([N;+0;X3;v3]);!$(N[C,S]=O)]",
];

#[rustfmt::skip]
const STRUCTURAL_ALERT_SMARTS: [&str; 116] = [
    r"*1[O,S,N]*1",
    r"[S,C](=[O,S])[F,Br,Cl,I]",
    r"[CX4][Cl,Br,I]",
    r"[#6]S(=O)(=O)O[#6]",
    r"[$([CH]),$(CC)]#CC(=O)[#6]",
    r"[$([CH]),$(CC)]#CC(=O)O[#6]",
    r"n[OH]",
    r"[$([CH]),$(CC)]#CS(=O)(=O)[#6]",
    r"C=C(C=O)C=O",
    r"n1c([F,Cl,Br,I])cccc1",
    r"[CH1](=O)",
    r"[#8][#8]",
    r"[C;!R]=[N;!R]",
    r"[N!R]=[N!R]",
    r"[#6](=O)[#6](=O)",
    r"[#16][#16]",
    r"[#7][NH2]",
    r"C(=O)N[NH2]",
    r"[#6]=S",
    r"[$([CH2]),$([CH][CX4]),$(C([CX4])[CX4])]=[$([CH2]),$([CH][CX4]),$(C([CX4])[CX4])]",
    r"C1(=[O,N])C=CC(=[O,N])C=C1",
    r"C1(=[O,N])C(=[O,N])C=CC=C1",
    r"a21aa3a(aa1aaaa2)aaaa3",
    r"a31a(a2a(aa1)aaaa2)aaaa3",
    r"a1aa2a3a(a1)A=AA=A3=AA=A2",
    r"c1cc([NH2])ccc1",
    r"[Hg,Fe,As,Sb,Zn,Se,se,Te,B,Si,Na,Ca,Ge,Ag,Mg,K,Ba,Sr,Be,Ti,Mo,Mn,Ru,Pd,Ni,Cu,Au,Cd,Al,Ga,Sn,Rh,Tl,Bi,Nb,Li,Pb,Hf,Ho]",
    r"I",
    r"OS(=O)(=O)[O-]",
    r"[N+](=O)[O-]",
    r"C(=O)N[OH]",
    r"C1NC(=O)NC(=O)1",
    r"[SH]",
    r"[S-]",
    r"c1ccc([Cl,Br,I,F])c([Cl,Br,I,F])c1[Cl,Br,I,F]",
    r"c1cc([Cl,Br,I,F])cc([Cl,Br,I,F])c1[Cl,Br,I,F]",
    r"[CR1]1[CR1][CR1][CR1][CR1][CR1][CR1]1",
    r"[CR1]1[CR1][CR1]cc[CR1][CR1]1",
    r"[CR2]1[CR2][CR2][CR2][CR2][CR2][CR2][CR2]1",
    r"[CR2]1[CR2][CR2]cc[CR2][CR2][CR2]1",
    r"[CH2R2]1N[CH2R2][CH2R2][CH2R2][CH2R2][CH2R2]1",
    r"[CH2R2]1N[CH2R2][CH2R2][CH2R2][CH2R2][CH2R2][CH2R2]1",
    r"C#C",
    r"[OR2,NR2]@[CR2]@[CR2]@[OR2,NR2]@[CR2]@[CR2]@[OR2,NR2]",
    r"[$([N+R]),$([n+R]),$([N+]=C)][O-]",
    r"[#6]=N[OH]",
    r"[#6]=NOC=O",
    r"[#6](=O)[CX4,CR0X3,O][#6](=O)",
    r"c1ccc2c(c1)ccc(=O)o2",
    r"[O+,o+,S+,s+]",
    r"N=C=O",
    r"[NX3,NX4][F,Cl,Br,I]",
    r"c1ccccc1OC(=O)[#6]",
    r"[CR0]=[CR0][CR0]=[CR0]",
    r"[C+,c+,C-,c-]",
    r"N=[N+]=[N-]",
    r"C12C(NC(N1)=O)CSC2",
    r"c1c([OH])c([OH,NH2,NH])ccc1",
    r"P",
    r"[N,O,S]C#N",
    r"C=C=O",
    r"[Si][F,Cl,Br,I]",
    r"[SX2]O",
    r"[SiR0,CR0](c1ccccc1)(c2ccccc2)(c3ccccc3)",
    r"O1CCCCC1OC2CCC3CCCCC3C2",
    r"N=[CR0][N,n,O,S]",
    r"[cR2]1[cR2][cR2]([Nv3X3,Nv4X4])[cR2][cR2][cR2]1[cR2]2[cR2][cR2][cR2]([Nv3X3,Nv4X4])[cR2][cR2]2",
    r"C=[C!r]C#N",
    r"[cR2]1[cR2]c([N+0X3R0,nX3R0])c([N+0X3R0,nX3R0])[cR2][cR2]1",
    r"[cR2]1[cR2]c([N+0X3R0,nX3R0])[cR2]c([N+0X3R0,nX3R0])[cR2]1",
    r"[cR2]1[cR2]c([N+0X3R0,nX3R0])[cR2][cR2]c1([N+0X3R0,nX3R0])",
    r"[OH]c1ccc([OH,NH2,NH])cc1",
    r"c1ccccc1OC(=O)O",
    r"[SX2H0][N]",
    r"c12ccccc1(SC(S)=N2)",
    r"c12ccccc1(SC(=S)N2)",
    r"c1nnnn1C=O",
    r"s1c(S)nnc1NC=O",
    r"S1C=CSC1=S",
    r"C(=O)Onnn",
    r"OS(=O)(=O)C(F)(F)F",
    r"N#CC[OH]",
    r"N#CC(=O)",
    r"S(=O)(=O)C#N",
    r"N[CH2]C#N",
    r"C1(=O)NCC1",
    r"S(=O)(=O)[O-,OH]",
    r"NC[F,Cl,Br,I]",
    r"C=[C!r]O",
    r"[NX2+0]=[O+0]",
    r"[OR0,NR0][OR0,NR0]",
    r"C(=O)O[C,H1].C(=O)O[C,H1].C(=O)O[C,H1]",
    r"[CX2R0][NX3R0]",
    r"c1ccccc1[C;!R]=[C;!R]c2ccccc2",
    r"[NX3R0,NX4R0,OR0,SX2R0][CX4][NX3R0,NX4R0,OR0,SX2R0]",
    r"[s,S,c,C,n,N,o,O]~[n+,N+](~[s,S,c,C,n,N,o,O])(~[s,S,c,C,n,N,o,O])~[s,S,c,C,n,N,o,O]",
    r"[s,S,c,C,n,N,o,O]~[nX3+,NX3+](~[s,S,c,C,n,N])~[s,S,c,C,n,N]",
    r"[*]=[N+]=[*]",
    r"[SX3](=O)[O-,OH]",
    r"N#N",
    r"F.F.F.F",
    r"[R0;D2][R0;D2][R0;D2][R0;D2]",
    r"[cR,CR]~C(=O)NC(=O)~[cR,CR]",
    r"C=!@CC=[O,S]",
    r"[#6,#8,#16][#6](=O)O[#6]",
    r"c[C;R0](=[O,S])[#6]",
    r"c[SX2][C;!R]",
    r"C=C=C",
    r"c1nc([F,Cl,Br,I,S])ncc1",
    r"c1ncnc([F,Cl,Br,I,S])c1",
    r"c1nc(c2c(n1)nc(n2)[F,Cl,Br,I])",
    r"[#6]S(=O)(=O)c1ccc(cc1)F",
    r"[15N]",
    r"[13C]",
    r"[18O]",
    r"[34S]",
];

struct Patterns {
    aliphatic_rings: ROMol,
    acceptors: Vec<ROMol>,
    alerts: Vec<ROMol>,
}

fn parse(smarts: &str) -> Result<ROMol> {
    mol_from_smarts(smarts, &SmartsParserParams::default())?
        .ok_or_else(|| RDKitError::invariant(format!("bad SMARTS {smarts}")))
}

fn patterns() -> Result<&'static Patterns> {
    static PATTERNS: OnceLock<Patterns> = OnceLock::new();
    if let Some(p) = PATTERNS.get() {
        return Ok(p);
    }
    let parse_all = |list: &[&str]| list.iter().map(|s| parse(s)).collect::<Result<Vec<_>>>();
    let res = Patterns {
        aliphatic_rings: parse("[$([A;R][!a])]")?,
        acceptors: parse_all(&ACCEPTOR_SMARTS)?,
        alerts: parse_all(&STRUCTURAL_ALERT_SMARTS)?,
    };
    Ok(PATTERNS.get_or_init(|| res))
}

/// `calcQEDProperties`: the properties of a copy of `mol` without its hydrogens.
pub fn calc_qed_properties(mol: &ROMol) -> Result<QedProperties> {
    let patterns = patterns()?;
    let mut mol = mol.clone();
    remove_hs(&mut mol, &RemoveHsParameters::default(), true)?;

    let ps = SubstructMatchParameters::default();
    let mut hba = 0;
    for p in &patterns.acceptors {
        hba += substruct_match(&mol, p, &ps)?.len();
    }
    let mut no_aliphatic = delete_substructs(&mol, &patterns.aliphatic_rings, false, false)?;
    let arom = find_sssr(&mut no_aliphatic, false, false)?.len();
    let first_only = SubstructMatchParameters {
        max_matches: 1,
        ..SubstructMatchParameters::default()
    };
    let mut alerts = 0;
    for p in &patterns.alerts {
        if !substruct_match(&mol, p, &first_only)?.is_empty() {
            alerts += 1;
        }
    }
    Ok([
        get_avg_mol_wt(&mol, false)?,
        crippen::calc_crippen_descriptors(&mut mol, true, false)?.0,
        hba as f64,
        f64::from(calc_num_hbd(&mol)?),
        mol_surf::calc_tpsa(&mut mol, false, false)?,
        f64::from(calc_num_rotatable_bonds(
            &mol,
            NumRotatableBondsOptions::Strict,
        )?),
        arom as f64,
        f64::from(alerts),
    ])
}

/// `calcQED(props, weights)`
pub fn calc_qed_from_properties(props: &QedProperties, weights: &QedProperties) -> f64 {
    let (mut t, mut w_sum) = (0.0, 0.0);
    for ((&x, &w), &p) in props.iter().zip(weights).zip(&ADS_PARAMETERS) {
        t = fmuladd(w, ads(x, p).ln(), t);
        w_sum += w;
    }
    (t / w_sum).exp()
}

/// `calcQED(mol, weights)`
pub fn calc_qed(mol: &ROMol, weights: &QedProperties) -> Result<f64> {
    Ok(calc_qed_from_properties(
        &calc_qed_properties(mol)?,
        weights,
    ))
}
