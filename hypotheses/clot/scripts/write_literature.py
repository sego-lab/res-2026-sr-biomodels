"""Write hypotheses/clot/data/literature.json: published evidence for and against the mechanisms
asserted by the candidate structures, and the assessment of each candidate.

    <python> hypotheses/clot/scripts/write_literature.py

Every record was retrieved from PubMed on 2026-10-15 (search and metadata: PMID, DOI, authors,
journal, volume, pages, abstract). Quotations are verbatim from the PubMed abstracts; a DOI is
given where the PubMed record carries one. Reads hypotheses/clot/data/summary.json (the
candidates, their coefficient signs, the classes holding across donors) and refits.json (the
coefficient signs of the best holding structure of each class, on the donors where it is adequate).

A candidate's v' terms are read as mechanisms (term families in clot_common.FAMILIES):

  E1  constant       growth starts from rest at a constant acceleration, independent of the clot
                     and of the measured thrombin curve (initiation)
  E2  rate, c > 0    the stiffening rate accelerates itself (positive feedback)
  E3  amplitude, > 0 the clot already formed drives further growth in proportion to its amount
  E4  y*v, c < 0     the clot already formed shuts its own growth off (self-limitation)
  E5  all            no transport delay: the 8.6-19.9 min offset is the lag phase of
                     self-accelerating growth
  E6  no u term      the trajectory does not follow the measured thrombin time course once
                     growth has started
  E7  u terms        thrombin modulates the growth (thrombin*state family)
  E8  u, u^2, ...    the measured thrombin curve drives the growth directly (thrombin family), as in
                     the published model

Each citation carries a relation to its element: SUPPORTS, CONTRADICTS or QUALIFIES (true but
measured in a different system or a different quantity from TEG amplitude in recalcified plasma).
"""

from __future__ import annotations

import re

import clot_common as C


def cit(ref: str, pmid: str, doi: str, kind: str, finding: str, relation: str) -> dict:
    return {"ref": ref, "pmid": pmid, "doi": doi, "kind": kind, "finding": finding, "relation": relation}


ELEMENTS = [
    {"id": "E1", "family": "constant", "sign": None,
     "claim": "Growth starts from rest at a slow, nearly constant rate before any feedback takes over (initiation).",
     "citations": [
         cit("Brummel KE, Paradis SG, Butenas S, Mann KG. 2002. Blood 100:148-152", "12070020",
             "10.1182/blood.v100.1.148", "experimental (tissue factor-initiated whole blood, 20 donors)",
             "\"TAT complex formation ... showed an initiation phase (up to 4.6 +/- 0.6 minutes) in which thrombin "
             "was generated at an average rate of 0.93 +/- 0.3 nM/min\"; \"the initial activation of thrombin "
             "substrates occurs during the initiation phase at less than 2 nM thrombin (0.2%).\"",
             "SUPPORTS"),
         cit("Mann KG, Brummel K, Butenas S. 2003. J Thromb Haemost 1:1504-1514", "12871286",
             "10.1046/j.1538-7836.2003.00298.x", "review of experimental work",
             "\"During an initiation phase, small amounts of factor (F)Xa, FIXa and thrombin are generated.\"",
             "SUPPORTS"),
     ]},
    {"id": "E2", "family": "rate", "sign": 1,
     "claim": "The rate of clot stiffening accelerates itself: products of the reaction raise the rate of the reaction.",
     "citations": [
         cit("Gailani D, Broze GJ. 1991. Science 253:909-912", "1652157", "10.1126/science.1652157",
             "experimental (purified proteins)",
             "\"A revised model of coagulation is proposed in which factor XI is activated by thrombin.\"; \"part of "
             "this effect is due to autoactivation of factor XI by activated factor XI.\"",
             "SUPPORTS"),
         cit("Mann KG, Brummel K, Butenas S. 2003. J Thromb Haemost 1:1504-1514", "12871286",
             "10.1046/j.1538-7836.2003.00298.x", "review of experimental work",
             "thrombin \"activates the procofactors FV and FVIII to the activated cofactors which ... generate the "
             "bulk of FXa and thrombin during a propagation phase.\"",
             "SUPPORTS"),
         cit("Greenberg CS, Miraglia CC. 1985. Blood 66:466-469", "2861869", "",
             "experimental (afibrinogenemic plasma)",
             "\"Fibrin polymers derived from des A fibrinogen and des A,B fibrinogen increased sixfold the rate of "
             "thrombin-catalyzed factor XIIIa formation\"; \"fibrin polymers accelerate thrombin-catalyzed plasma "
             "factor XIIIa formation.\"",
             "SUPPORTS"),
         cit("Ruf W, Bender A, Lane DA, Preissner KT, Selmayr E, Muller-Berghaus G. 1988. Biochim Biophys Acta "
             "965:169-175", "3365451", "10.1016/0304-4165(88)90053-0", "experimental (purified fibrinogens)",
             "\"Thrombin preferentially cleaves fibrinopeptides A (FPA) from fibrinogen resulting in the formation of "
             "desAA-fibrin from which most of the fibrinopeptides B (FPB) are then released with an enhanced rate\"; "
             "\"small fibrin polymers, but not desAA-fibrin monomers, act as optimal substrates for the release of "
             "FPB by thrombin.\"",
             "SUPPORTS"),
         cit("Ryan EA, Mockros LF, Weisel JW, Lorand L. 1999. Biophys J 77:2813-2826", "10545379",
             "10.1016/S0006-3495(99)77113-4", "experimental (purified fibrinogen, rheometry)",
             "\"the FXIIIa-catalyzed cross-linking reaction ... seems to augment clot rigidity most likely by the "
             "stiffening of existing fibers.\"",
             "QUALIFIES"),
         cit("Zhu S, Lu Y, Sinno T, Diamond SL. 2016. J Biol Chem 291:23027-23035", "27605669",
             "10.1074/jbc.M116.754671", "experimental (whole blood under flow)",
             "\"The increased thrombin flux after 500 s was blocked by anti-FXIa antibody (O1A6), consistent with "
             "thrombin-feedback activation of FXI.\"",
             "QUALIFIES"),
     ]},
    {"id": "E3", "family": "amplitude", "sign": 1,
     "claim": "The clot already formed drives further fibrin formation in proportion to its amount.",
     "citations": [
         cit("Weitz JI, Hudoba M, Massel D, Maraganore J, Hirsh J. 1990. J Clin Invest 86:385-391", "2384594",
             "10.1172/JCI114723", "experimental (fibrin clots in citrated plasma)",
             "\"Incubation of thrombin with citrated plasma results in concentration-dependent FPA generation, which "
             "reaches a plateau within minutes. In contrast, there is progressive FPA generation when fibrin clots "
             "are incubated with citrated plasma.\"",
             "SUPPORTS"),
         cit("Crossen J, Shankar KN, Diamond SL. 2023. Biophys J 122:697-712", "36635963",
             "10.1016/j.bpj.2023.01.008", "experimental (microfluidic clots)",
             "\"Perfusion of AF647-fibrinogen over washed fluorescein isothiocyanate (FITC)-fibrin clots resulted in "
             "an intense red layer around, but not within, the original FITC-fibrin\"; \"thrombin within fibrin is "
             "... not accessible to fresh fibrinogen.\"",
             "QUALIFIES"),
     ]},
    {"id": "E4", "family": "amplitude*rate", "sign": -1,
     "claim": "The clot already formed shuts its own growth off: formed fibrin removes thrombin from further conversion, "
              "and the final strength is set by the available fibrinogen.",
     "citations": [
         cit("de Bosch NB, Mosesson MW, Ruiz-Saez A, Echenagucia M, Rodriguez-Lemoin A. 2002. Thromb Haemost "
             "88:253-258", "12195697", "", "experimental (afibrinogenemic and defibrinated plasma)",
             "\"thrombin generation in afibrinogenemic or in Reptilase defibrinated normal plasma was higher than in "
             "normal plasma\"; repletion with fibrinogen 1 \"resulted in moderately reduced thrombin generation by "
             "29-37%\"; with fibrinogen 2 it \"reduced thrombin generation by 57-67%.\"",
             "SUPPORTS"),
         cit("Mosesson MW. 2003. Thromb Haemost 89:9-12", "12540947", "", "review",
             "\"fibrin formation (Antithrombin I) inhibits thrombin generation in clotting blood by sequestering "
             "thrombin\"",
             "SUPPORTS"),
         cit("Stief TW, Wieczerzak A, Renz H. 2007. Blood Coagul Fibrinolysis 18:105-112", "17287625",
             "10.1097/MBC.0b013e32801010ce", "experimental (plasma, extrinsic thrombin generation)",
             "\"Supplemented purified fibrinogen resulted in decreased thrombin generation\"; \"Fibrinogen seems to "
             "act as antithrombin I; thrombin might be entrapped in the nascent fibrin.\"",
             "SUPPORTS"),
         cit("Zhu S, Lu Y, Sinno T, Diamond SL. 2016. J Biol Chem 291:23027-23035", "27605669",
             "10.1074/jbc.M116.754671", "experimental (whole blood under flow)",
             "\"The majority (>85%) of generated thrombin was captured by intrathrombus fibrin\"; \"fibrin localizing "
             "thrombin via its antithrombin-I activity as a potentially self-limiting hemostatic mechanism.\"",
             "SUPPORTS"),
         cit("Naski MC, Shafer JA. 1991. J Biol Chem 266:13003-13010", "2071587", "",
             "kinetic model fitted to fibrinopeptide release data (purified proteins)",
             "the model \"predicts a direct relationship between the plasma concentration of fibrinogen and the "
             "amount of fibrin produced by a bolus of alpha-thrombin.\"",
             "SUPPORTS"),
         cit("Glidden PF, Malaska C, Herring SW. 2000. Clin Appl Thromb Hemost 6:226-233", "11030529",
             "10.1177/107602960000600408", "experimental (fibrin sealant clots, thromboelastograph)",
             "\"the shear strength of fibrin sealant clots was measured and shown to correlate with the fibrinogen, "
             "but not the thrombin, concentration in the sealant.\"",
             "SUPPORTS"),
         cit("Kelchtermans H, Pelkmans L, Bouwhuis A, et al. 2016. Thromb Haemost 116:134-145", "27074907",
             "10.1160/TH15-10-0801", "experimental (defibrinated plasma and whole blood under shear flow)",
             "\"Increasing fibrinogen concentrations in defibrinated plasma resulted in increased thrombin generation "
             "and fibrin formation.\"",
             "CONTRADICTS"),
     ]},
    {"id": "E5", "family": None, "sign": None,
     "claim": "No transport delay is needed: the offset between thrombin and measurable stiffness is the lag phase of "
              "a self-accelerating assembly.",
     "citations": [
         cit("Weisel JW, Nagaswami C. 1992. Biophys J 63:111-128", "1420861", "10.1016/S0006-3495(92)81594-1",
             "kinetic model compared with turbidity and electron microscopy",
             "\"The lag period observed in turbidity profiles cannot be accurately simulated by such a model, but can "
             "be simulated by modifying the model such that oligomers must reach a minimum length before they "
             "aggregate.\"",
             "SUPPORTS"),
         cit("Mann KG, Brummel K, Butenas S. 2003. J Thromb Haemost 1:1504-1514", "12871286",
             "10.1046/j.1538-7836.2003.00298.x", "review of experimental work",
             "\"The clotting process (fibrin formation) occurs at the inception of the propagation phase when only "
             "5-10 nM thrombin has been produced.\"",
             "SUPPORTS"),
     ]},
    {"id": "E6", "family": None, "sign": None,
     "claim": "Once growth has started, the trajectory does not follow the measured thrombin time course.",
     "citations": [
         cit("Mann KG, Brummel K, Butenas S. 2003. J Thromb Haemost 1:1504-1514", "12871286",
             "10.1046/j.1538-7836.2003.00298.x", "review of experimental work",
             "\"the vast majority (greater than 95%) of thrombin is produced after clotting during the propagation "
             "phase of thrombin generation.\"",
             "SUPPORTS"),
         cit("Brummel KE, Paradis SG, Butenas S, Mann KG. 2002. Blood 100:148-152", "12070020",
             "10.1182/blood.v100.1.148", "experimental (tissue factor-initiated whole blood, 20 donors)",
             "\"Most thrombin (96%) is formed well after clotting occurs.\"",
             "SUPPORTS"),
         cit("Schmidt DE, Chaireti R, Bruzelius M, et al. 2019. Thromb Res 178:34-40", "30959280",
             "10.1016/j.thromres.2019.03.022", "clinical (84 warfarin-treated patients, 87 controls; CAT and ROTEM)",
             "\"The reduced thrombin generation of VKA-treated patients was accurately reflected by tissue-factor "
             "activated ROTEM (EXTEM) clotting time prolongation\"; \"Clot strength or clot formation kinetics were "
             "only weakly affected by thrombin generation.\"",
             "SUPPORTS"),
         cit("Wolberg AS, Allen GA, Monroe DM, Hedner U, Roberts HR, Hoffman M. 2005. Br J Haematol 131:645-655",
             "16351642", "10.1111/j.1365-2141.2005.05820.x", "experimental (plasma, cell-based model)",
             "\"Low FIX delayed the clot formation onset and reduced the fibrin polymerisation rate.\"",
             "CONTRADICTS"),
         cit("Wolberg AS. 2007. Blood Rev 21:131-142", "17208341", "10.1016/j.blre.2006.11.001", "review",
             "\"the thrombin concentration present at the time of gelation profoundly influences fibrin clot "
             "structure.\"",
             "CONTRADICTS"),
         cit("Ryan EA, Mockros LF, Weisel JW, Lorand L. 1999. Biophys J 77:2813-2826", "10545379",
             "10.1016/S0006-3495(99)77113-4", "experimental (purified fibrinogen, rheometry)",
             "\"At constant fibrinogen but varying thrombin and calcium concentrations, maximal rigidities were "
             "established in samples (both cross-linked and noncross-linked) which displayed a balance between large "
             "fiber sizes and great branching.\"",
             "CONTRADICTS"),
         cit("Ghetmiri DE, Venturi AJ, Cohen MJ, Menezes AA. 2024. Nat Commun 15:314", "38182562",
             "10.1038/s41467-023-44231-w", "model fitted to the ten records analysed here",
             "the published model k3 y'' + y' = k1 u(t - k2), driven only by the measured thrombin curve, fits all "
             "ten records (R-squared 0.998294 to 0.999899 in this study's integration)",
             "CONTRADICTS"),
     ]},
    {"id": "E7", "family": "thrombin*state", "sign": None,
     "claim": "Thrombin modulates the rate of clot growth through its interaction with the forming clot.",
     "citations": [
         cit("Wolberg AS. 2007. Blood Rev 21:131-142", "17208341", "10.1016/j.blre.2006.11.001", "review",
             "\"Clots formed in the presence of low thrombin concentrations are composed of thick fibrin fibers ... "
             "while, clots formed in the presence of high thrombin concentrations are composed of thin fibers\"",
             "SUPPORTS"),
         cit("Greenberg CS, Miraglia CC. 1985. Blood 66:466-469", "2861869", "",
             "experimental (afibrinogenemic plasma)",
             "\"Des A,B fibrinogen reduced by 20- to 40-fold the thrombin concentration required to activate factor "
             "XIII.\"",
             "SUPPORTS"),
     ]},
    {"id": "E8", "family": "thrombin", "sign": None,
     "claim": "The measured thrombin curve drives the growth directly, as in the published model (here without its "
              "delay).",
     "citations": [
         cit("Ghetmiri DE, Venturi AJ, Cohen MJ, Menezes AA. 2024. Nat Commun 15:314", "38182562",
             "10.1038/s41467-023-44231-w", "model fitted to the ten records analysed here",
             "with its input delay, a drive linear in the measured thrombin curve fits all ten records (R-squared "
             "0.998294 to 0.999899 in this study's integration)",
             "SUPPORTS"),
         cit("Naski MC, Shafer JA. 1991. J Biol Chem 266:13003-13010", "2071587", "",
             "kinetic model fitted to fibrinopeptide release data (purified proteins)",
             "\"This model quantitatively accounts for the time dependence of alpha-thrombin-catalyzed release of "
             "fibrinopeptides A and B concurrent with the inactivation of alpha-thrombin by AT\"",
             "SUPPORTS"),
         cit("Mann KG, Brummel K, Butenas S. 2003. J Thromb Haemost 1:1504-1514", "12871286",
             "10.1046/j.1538-7836.2003.00298.x", "review of experimental work",
             "\"The clotting process (fibrin formation) occurs at the inception of the propagation phase when only "
             "5-10 nM thrombin has been produced.\"",
             "QUALIFIES"),
     ]},
]


def monomial_of(name: str) -> tuple[int, int, int]:
    """Exponents (y, v, u) of a monomial name such as 'y**2*v' ('1' gives (0, 0, 0))."""
    e = {"y": 0, "v": 0, "u": 0}
    for var, power in re.findall(r"([yvu])(?:\*\*(\d+))?", name):
        e[var] = int(power) if power else 1
    return e["y"], e["v"], e["u"]


def applicable(candidate: dict) -> list[str]:
    """Element ids a candidate asserts, from its terms and the signs of its refitted coefficients
    (a signed element applies only when the sign is the same on all ten donors)."""
    signs = {monomial_of(n): s for n, s in candidate["coefficient_signs"].items()}
    fams = {C.family(m) for m in signs}
    out = []
    for e in ELEMENTS:
        if e["family"] is None:
            continue
        hits = [m for m in signs if C.family(m) == e["family"]]
        if e["family"] == "rate":
            hits = [m for m in hits if m == (0, 1, 0)]
        if hits and (e["sign"] is None or all(signs[m] == [e["sign"]] for m in hits)):
            out.append(e["id"])
    out.append("E5")
    if not fams & {"thrombin", "thrombin*state"}:
        out.append("E6")
    return sorted(out)


def tally(ids: list[str]) -> dict:
    return {e["id"]: {rel: sum(x["relation"] == rel for x in e["citations"])
                      for rel in ("SUPPORTS", "CONTRADICTS", "QUALIFIES")}
            for e in ELEMENTS if e["id"] in ids}


def main() -> int:
    summary = C.read_json(C.DATA / "summary.json")
    refits = {r["id"]: r for r in C.read_json(C.DATA / "refits.json")["structures"]}
    assessed = []
    for c in summary["alternatives"]["candidates"]:
        ids = applicable(c)
        assessed.append({"id": c["id"], "name": c["name"], "class": c["class"], "coefficient_signs":
                         c["coefficient_signs"], "elements": ids, "tally": tally(ids),
                         "assessment": ASSESSMENT.get(c["name"], "")})
    # every class with a structure holding across donors, read from its best holding structure
    # (largest N, then fewest terms), with the signs of its refitted coefficients on its adequate donors
    classes = []
    for name in summary["alternatives"]["refit"]["classes_holding"]:
        best = min((h for h in summary["alternatives"]["refit"]["holding"] if h["class"] == name),
                   key=lambda h: (-h["N"], h["n_terms"]))
        r = refits[best["id"]]
        signs = {C.monomial_name(tuple(m)): sorted({int((f["c"][k] > 0) - (f["c"][k] < 0))
                                                     for f in r["fits"] if f["adequate"]})
                 for k, m in enumerate(r["monomials"])}
        ids = applicable({"coefficient_signs": signs})
        classes.append({"class": name, "structure": best["id"], "name": best["name"], "N": best["N"],
                        "coefficient_signs": signs, "elements": ids, "tally": tally(ids)})
    C.write_json(C.DATA / "literature.json", {
        "retrieved": "2026-10-15", "source": "PubMed (search and article metadata; quotations from abstracts)",
        "elements": ELEMENTS, "candidates": assessed, "classes_holding": classes, "summary": SUMMARY})
    return 0


_E5_E6 = (
    "No transport delay (E5): supported by fibrin-assembly kinetics, in which the turbidity lag arises because "
    "oligomers must reach a minimum length before they aggregate (Weisel and Nagaswami 1992), and by clotting "
    "occurring at the onset of the propagation phase (Mann et al. 2003). No dependence on the measured thrombin "
    "curve once growth has started (E6): contested. Most thrombin forms after clotting (Brummel et al. 2002: 96 "
    "per cent; Mann et al. 2003: more than 95 per cent), and in warfarin-treated patients reduced thrombin "
    "generation lengthened clotting time while clot strength and formation kinetics were only weakly affected "
    "(Schmidt et al. 2019); but lower thrombin generation in factor IX deficiency slowed fibrin polymerisation "
    "(Wolberg et al. 2005), thrombin concentration at gelation sets fibrin structure (Wolberg 2007) and clot "
    "rigidity (Ryan et al. 1999), and the published model fits the same ten records with thrombin as the only "
    "drive. Fitted per donor, the candidate absorbs a donor's thrombin level into its coefficients; what it "
    "asserts is that the time course of the measured thrombin curve is not needed to describe the stiffening, "
    "which these records (one thrombin curve per donor, no perturbation) cannot decide.")
_E2 = (
    "Self-acceleration (E2, positive v coefficient on all ten donors): supported by thrombin's feedback activation "
    "of factor XI (Gailani and Broze 1991) and of factors V and VIII (Mann et al. 2003), and by fibrin polymers "
    "accelerating their own processing: a sixfold faster thrombin activation of factor XIII (Greenberg and "
    "Miraglia 1985) and faster fibrinopeptide B release from fibrin oligomers (Ruf et al. 1988). ")
_E4 = (
    "Self-limitation by the clot already formed (E4, negative coefficient on all ten donors): supported by fibrin "
    "sequestering thrombin and lowering thrombin generation in plasma by 29 to 67 per cent (de Bosch et al. 2002; "
    "Mosesson 2003; Stief et al. 2007) and capturing more than 85 per cent of thrombin in whole-blood clots "
    "(Zhu et al. 2016), and by fibrin mass and clot strength following fibrinogen rather than thrombin (Naski and "
    "Shafer 1991; Glidden et al. 2000); contradicted by one study under shear flow in which more fibrinogen raised "
    "thrombin generation (Kelchtermans et al. 2016). ")

ASSESSMENT: dict[str, str] = {
    "v + y + y*v": (
        "v' = c0 v + c1 y + c2 y v: growth seeded and sustained in proportion to the clot already formed, "
        "self-accelerating, and shut off by the clot. " + _E2 +
        "Growth in proportion to the clot already formed (E3, positive y coefficient on all ten donors): supported "
        "by clot-bound thrombin continuing to release fibrinopeptide A from plasma fibrinogen while fluid-phase "
        "thrombin's release plateaus within minutes (Weitz et al. 1990); new fibrin forms around existing clots "
        "(Crossen et al. 2023). " + _E4 + _E5_E6),
    "1 + v + y*v": (
        "v' = c0 + c1 v + c2 y v: a constant seed, self-acceleration, and shut-off by the clot; its first "
        "integral, v = c0 (t - t0) + c1 (y - y0) + (c2/2)(y^2 - y0^2), is logistic growth of y with a slow linear "
        "drift. Seed (E1, positive constant on all ten donors): supported by the initiation phase, in which "
        "thrombin forms slowly (0.93 nM/min) and its substrates are activated below 2 nM thrombin before the "
        "propagation phase (Brummel et al. 2002). " + _E2 + _E4 + _E5_E6),
    "1 + v + y**2*v": (
        "v' = c0 + c1 v + c2 y^2 v: as 1 + v + y*v, with the shut-off quadratic in the clot already formed. Seed "
        "(E1) and self-acceleration (E2) as for 1 + v + y*v. " + _E2 + _E4 +
        "No report found distinguishes a shut-off linear in the amount of clot from one quadratic in it. " + _E5_E6),
}

SUMMARY = (
    "Three structures with three coefficients per donor, as many as the published model has parameters, "
    "describe all ten records about as well as the published model: v + y + y*v, 1 + v + y*v and 1 + v + y**2*v. "
    "Each asserts self-accelerating clot stiffening that the clot already formed shuts off, without a transport "
    "delay and without the measured thrombin curve; they differ in the seed (constant, or in proportion to the "
    "clot) and in whether the shut-off is linear or quadratic in the amount of clot. Each element has supporting "
    "experimental reports: thrombin feedback activation of factors V, VIII and XI; fibrin-accelerated factor XIII "
    "activation and fibrinopeptide B release; continued fibrin formation by clot-bound thrombin; thrombin "
    "sequestration by fibrin (antithrombin I) and fibrinogen-limited clot mass and strength; and lag phases "
    "produced by fibrin assembly kinetics. The evidence is contested on one element: that stiffening after "
    "initiation does not follow the measured thrombin time course. No report establishes the functional forms "
    "(linear in v, y v or y^2 v); the reports establish the processes. The published structure excludes these "
    "feedbacks (its rate does not depend on the clot already formed) and represents the assembly lag as a fixed "
    "delay; its authors describe it as phenomenological and control-oriented (Ghetmiri et al. 2024).")


if __name__ == "__main__":
    raise SystemExit(main())
