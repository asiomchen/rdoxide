//! The `fr_*` fragment counts (upstream `GraphMol/Descriptors/FragmentDescriptors.{h,cpp}`).

use std::sync::OnceLock;

use crate::graphmol::romol::ROMol;
use crate::graphmol::smiles_parse::smarts::{SmartsParserParams, mol_from_smarts};
use crate::graphmol::substruct::{SubstructMatchParameters, substruct_match};
use crate::{RDKitError, Result};

pub const FRAGMENT_DESCRIPTORS_VERSION: &str = "1.0.0";

/// One row of `$RDBASE/Data/FragmentDescriptors.csv`.
#[derive(Clone, Copy, Debug)]
pub struct FragmentDef {
    pub name: &'static str,
    pub description: &'static str,
    pub smarts: &'static str,
}

const fn def(name: &'static str, description: &'static str, smarts: &'static str) -> FragmentDef {
    FragmentDef {
        name,
        description,
        smarts,
    }
}

/// The fragment patterns, in the order of [`calc_fragment_descriptors`].
#[rustfmt::skip]
pub const FRAGMENT_DEFS: [FragmentDef; 85] = [
    def("fr_C_O", r"Number of carbonyl O", r"[CX3]=[OX1]"),
    def("fr_C_O_noCOO", r"Number of carbonyl O, excluding COOH", r"[C!$(C-[OH])]=O"),
    def("fr_Al_OH", r"Number of aliphatic hydroxyl groups", r"[C!$(C=O)]-[OH]"),
    def("fr_Ar_OH", r"Number of aromatic hydroxyl groups", r"c[OH1]"),
    def("fr_methoxy", r"Number of methoxy groups -OCH3", r"[OX2](-[#6])-[CH3]"),
    def("fr_oxime", r"Number of oxime groups", r"[CX3]=[NX2]-[OX2]"),
    def("fr_ester", r"Number of esters", r"[#6][CX3](=O)[OX2H0][#6]"),
    def("fr_Al_COO", r"Number of aliphatic carboxylic acids", r"C-C(=O)[O;H1,-]"),
    def("fr_Ar_COO", r"Number of aromatic carboxylic acids", r"c-C(=O)[O;H1,-]"),
    def("fr_COO", r"Number of carboxylic acids", r"[#6]C(=O)[O;H,-1]"),
    def("fr_COO2", r"Number of carboxylic acids", r"[CX3](=O)[OX1H0-,OX2H1]"),
    def("fr_ketone", r"Number of ketones", r"[#6][CX3](=O)[#6]"),
    def("fr_ether", r"Number of ether oxygens (including phenoxy)", r"[OD2]([#6])[#6]"),
    def("fr_phenol", r"Number of phenols", r"[OX2H]-c1ccccc1"),
    def("fr_aldehyde", r"Number of aldehydes", r"[CX3H1](=O)[#6]"),
    def("fr_quatN", r"Number of quaternary nitrogens", r"[$([NX4+]),$([NX4]=*)]"),
    def("fr_NH2", r"Number of Primary amines", r"[NH2,nH2]"),
    def("fr_NH1", r"Number of Secondary amines", r"[NH1,nH1]"),
    def("fr_NH0", r"Number of Tertiary amines", r"[NH0,nH0]"),
    def("fr_Ar_N", r"Number of aromatic nitrogens", r"n"),
    def("fr_Ar_NH", r"Number of aromatic amines", r"[nH]"),
    def("fr_aniline", r"Number of anilines", r"c-[NX3;!$(N=*)]"),
    def("fr_Imine", r"Number of Imines", r"[Nv3](=C)-[#6]"),
    def("fr_nitrile", r"Number of nitriles", r"[NX1]#[CX2]"),
    def("fr_hdrzine", r"Number of hydrazine groups", r"[NX3]-[NX3]"),
    def("fr_hdrzone", r"Number of hydrazone groups", r"C=N-[NX3]"),
    def("fr_nitroso", r"Number of nitroso groups, excluding NO2", r"[N!$(N-O)]=O"),
    def("fr_N_O", r"Number of hydroxylamine groups", r"[N!$(N=O)](-O)-C"),
    def("fr_nitro", r"Number of nitro groups", r"[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]"),
    def("fr_azo", r"Number of azo groups", r"[#6]-N=N-[#6]"),
    def("fr_diazo", r"Number of diazo groups", r"[N+]#N"),
    def("fr_azide", r"Number of azide groups", r"[$(*-[NX2-]-[NX2+]#[NX1]),$(*-[NX2]=[NX2+]=[NX1-])]"),
    def("fr_amide", r"Number of amides", r"C(=O)-N"),
    def("fr_priamide", r"Number of primary amides", r"C(=O)-[NH2]"),
    def("fr_amidine", r"Number of amidine groups", r"C(=N)(-N)-[!#7]"),
    def("fr_guanido", r"Number of guanidine groups", r"C(=N)(N)N"),
    def("fr_Nhpyrrole", r"Number of H-pyrrole nitrogens", r"[nH]"),
    def("fr_imide", r"Number of imide groups", r"N(-C(=O))-C=O"),
    def("fr_isocyan", r"Number of isocyanates", r"N=C=O"),
    def("fr_isothiocyan", r"Number of isothiocyanates", r"N=C=S"),
    def("fr_thiocyan", r"Number of thiocyanates", r"S-C#N"),
    def("fr_halogen", r"Number of halogens", r"[#9,#17,#35,#53]"),
    def("fr_alkyl_halide", r"Number of alkyl halides", r"[CX4]-[Cl,Br,I,F]"),
    def("fr_sulfide", r"Number of thioether", r"[SX2](-[#6])-C"),
    def("fr_SH", r"Number of thiol groups", r"[SH]"),
    def("fr_C_S", r"Number of thiocarbonyl", r"C=[SX1]"),
    def("fr_sulfone", r"Number of sulfone groups", r"S(=,-[OX1;+0,-1])(=,-[OX1;+0,-1])(-[#6])-[#6]"),
    def("fr_sulfonamd", r"Number of sulfonamides", r"N-S(=,-[OX1;+0,-1])(=,-[OX1;+0,-1])-[#6]"),
    def("fr_prisulfonamd", r"Number of primary sulfonamides", r"[NH2]-S(=,-[OX1;+0,-1])(=,-[OX1;+0,-1])-[#6]"),
    def("fr_barbitur", r"Number of barbiturate groups", r"C1C(=O)NC(=O)NC1=O"),
    def("fr_urea", r"Number of urea groups", r"C(=O)(-N)-N"),
    def("fr_term_acetylene", r"Number of terminal acetylenes", r"C#[CH]"),
    def("fr_imidazole", r"Number of imidazole rings", r"n1cncc1"),
    def("fr_furan", r"Number of furan rings", r"o1cccc1"),
    def("fr_thiophene", r"Number of thiophene rings", r"s1cccc1"),
    def("fr_thiazole", r"Number of thiazole rings", r"c1scnc1"),
    def("fr_oxazole", r"Number of oxazole rings", r"c1ocnc1"),
    def("fr_pyridine", r"Number of pyridine rings", r"n1ccccc1"),
    def("fr_piperdine", r"Number of piperdine rings", r"N1CCCCC1"),
    def("fr_piperzine", r"Number of piperzine rings", r"N1CCNCC1"),
    def("fr_morpholine", r"Number of morpholine rings", r"O1CCNCC1"),
    def("fr_lactam", r"Number of beta lactams", r"N1C(=O)CC1"),
    def("fr_lactone", r"Number of cyclic esters (lactones)", r"[C&R1](=O)[O&R1][C&R1]"),
    def("fr_tetrazole", r"Number of tetrazole rings", r"c1nnnn1"),
    def("fr_epoxide", r"Number of epoxide rings", r"O1CC1"),
    def("fr_unbrch_alkane", r"Number of unbranched alkanes  of at least 4 members (excludes halogenated alkanes)", r"[CR0;D2,D1][CR0;D2][CR0;D2][CR0;D2,D1]"),
    def("fr_bicyclic", r"Bicyclic", r"[R2][R2]"),
    def("fr_benzene", r"Number of benzene rings", r"c1ccccc1"),
    def("fr_phos_acid", r"Number of phosphoric acid groups", r"[$(P(=[OX1])([$([OX2H]),$([OX1-]),$([OX2]P)])([$([OX2H]),$([OX1-]),$([OX2]P)])[$([OX2H]),$([OX1-]),$([OX2]P)]),$([P+]([OX1-])([$([OX2H]),$([OX1-]),$([OX2]P)])([$([OX2H]),$([OX1-]),$([OX2]P)])[$([OX2H]),$([OX1-]),$([OX2]P)])]"),
    def("fr_phos_ester", r"Number of phosphoric ester groups", r"[$(P(=[OX1])([OX2][#6])([$([OX2H]),$([OX1-]),$([OX2][#6])])[$([OX2H]),$([OX1-]),$([OX2][#6]),$([OX2]P)]),$([P+]([OX1-])([OX2][#6])([$([OX2H]),$([OX1-]),$([OX2][#6])])[$([OX2H]),$([OX1-]),$([OX2][#6]),$([OX2]P)])]"),
    def("fr_nitro_arom", r"Number of nitro benzene ring substituents", r"[$(c1(-[$([NX3](=O)=O),$([NX3+](=O)[O-])])ccccc1)]"),
    def("fr_nitro_arom_nonortho", r"Number of non-ortho nitro benzene ring substituents", r"[$(c1(-[$([NX3](=O)=O),$([NX3+](=O)[O-])])ccccc1);!$(cc-!:*)]"),
    def("fr_dihydropyridine", r"Number of dihydropyridines", r"[$([NX3H1]1-C=C-C-C=C1),$([Nv3]1=C-C-C=C-C1),$([Nv3]1=C-C=C-C-C1),$([NX3H1]1-C-C=C-C=C1)]"),
    def("fr_phenol_noOrthoHbond", r"Number of phenolic OH excluding ortho intramolecular Hbond substituents", r"[$(c1(-[OX2H])ccccc1);!$(cc-!:[CH2]-[OX2H]);!$(cc-!:C(=O)[O;H1,-]);!$(cc-!:C(=O)-[NH2])]"),
    def("fr_Al_OH_noTert", r"Number of aliphatic hydroxyl groups excluding tert-OH", r"[$(C-[OX2H]);!$([CX3](-[OX2H])=[OX1]);!$([CD4]-[OX2H])]"),
    def("fr_benzodiazepine", r"Number of benzodiazepines with no additional fused rings", r"[c&R2]12[c&R1][c&R1][c&R1][c&R1][c&R2]1[N&R1][C&R1][C&R1][N&R1]=[C&R1]2"),
    def("fr_para_hydroxylation", r"Number of para-hydroxylation sites", r"[$([cH]1[cH]cc(c[cH]1)~[$([#8,$([#8]~[H,c,C])])]),$([cH]1[cH]cc(c[cH]1)~[$([#7X3,$([#7](~[H,c,C])~[H,c,C])])]),$([cH]1[cH]cc(c[cH]1)-!:[$([NX3H,$(NC(=O)[H,c,C])])])]"),
    def("fr_allylic_oxid", r"Number of allylic oxidation sites excluding steroid dienone", r"[$(C=C-C);!$(C=C-C-[N,O,S]);!$(C=C-C-C-[N,O]);!$(C12=CC(=O)CCC1C3C(C4C(CCC4)CC3)CC2)]"),
    def("fr_aryl_methyl", r"Number of aryl methyl sites for hydroxylation", r"[$(a-[CH3]),$(a-[CH2]-[CH3]),$(a-[CH2]-[CH2]~[!N;!O]);!$(a(:a!:*):a!:*)]"),
    def("fr_Ndealkylation1", r"Number of XCCNR groups", r"[$(N(-[CH3])-C-[$(C~O),$(C-a),$(C-N),$(C=C)]),$(N(-[CH2][CH3])-C-[$(C~O),$(C-a),$(C-N),$(C=C)])]"),
    def("fr_Ndealkylation2", r"Number of tert-alicyclic amines (no heteroatoms, not quinine-like bridged N)", r"[$([N&R1]1(-C)CCC1),$([N&R1]1(-C)CCCC1),$([N&R1]1(-C)CCCCC1),$([N&R1]1(-C)CCCCCC1),$([N&R1]1(-C)CCCCCCC1)]"),
    def("fr_alkyl_carbamate", r"Number of alkyl carbamates (subject to hydrolysis)", r"C[NH1]C(=O)OC"),
    def("fr_ketone_Topliss", r"Number of ketones excluding diaryl, a,b-unsat. dienones, heteroatom on Calpha", r"[$([CX3](=[OX1])(C)([c,C]));!$([CX3](=[OX1])([CH1]=C)[c,C])]"),
    def("fr_ArN", r"Number of N functional groups attached to aromatics", r"[$(a-[NX3H2]),$(a-[NH1][NH2]),$(a-C(=[OX1])[NH1][NH2]),$(a-C(=[NH])[NH2])]"),
    def("fr_HOCCN", r"Number of C(OH)CCN-Ctert-alkyl or  C(OH)CCNcyclic", r"[$([OX2H1][CX4][CX4H2][NX3&R1]),$([OH1][CX4][CX4H2][NX3][CX4](C)(C)C)]"),
];

fn patterns() -> Result<&'static [ROMol]> {
    static PATTERNS: OnceLock<Vec<ROMol>> = OnceLock::new();
    if let Some(p) = PATTERNS.get() {
        return Ok(p);
    }
    let mut res = Vec::with_capacity(FRAGMENT_DEFS.len());
    for def in &FRAGMENT_DEFS {
        res.push(
            mol_from_smarts(def.smarts, &SmartsParserParams::default())?.ok_or_else(|| {
                RDKitError::invariant(format!("could not parse fragment SMARTS {}", def.smarts))
            })?,
        );
    }
    Ok(PATTERNS.get_or_init(|| res))
}

fn count_matches(mol: &ROMol, pattern: &ROMol, count_unique: bool) -> Result<u32> {
    let ps = SubstructMatchParameters {
        uniquify: count_unique,
        ..SubstructMatchParameters::default()
    };
    Ok(substruct_match(mol, pattern, &ps)?.len() as u32)
}

/// `calcFragmentDescriptors`: the number of matches of each pattern.
pub fn calc_fragment_descriptors(mol: &ROMol, count_unique: bool) -> Result<Vec<u32>> {
    patterns()?
        .iter()
        .map(|p| count_matches(mol, p, count_unique))
        .collect()
}

/// `calcFragmentDescriptor`: the number of matches of the pattern called `name`.
pub fn calc_fragment_descriptor(mol: &ROMol, name: &str, count_unique: bool) -> Result<u32> {
    let idx = FRAGMENT_DEFS
        .iter()
        .position(|d| d.name == name)
        .ok_or_else(|| RDKitError::Key(name.to_string()))?;
    count_matches(mol, &patterns()?[idx], count_unique)
}
