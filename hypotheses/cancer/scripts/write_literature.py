"""Write hypotheses/cancer/data/literature.json: the literature records and the assessment text.

    .venv/bin/python hypotheses/cancer/scripts/write_literature.py

Every citation below was retrieved from PubMed on 2026-10-05 (get_article_metadata: PMID, PMCID,
DOI, authors, journal, volume, pages and abstract). A finding taken from full text rather than the
abstract was checked against the PMC full text (Flanagan 2021 PMC7615049, Yum 2021 PMC7614896,
Zhou 2018 PMC7377352, Budhu 2010 PMC2812553). Quotes are verbatim from those records. Reads
hypotheses/cancer/data/unrecovered.json for the coefficients of the front candidate A3.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
U = json.loads((ROOT / "hypotheses/cancer/data/unrecovered.json").read_text())
OUT = ROOT / "hypotheses/cancer/data/literature.json"

p7 = next(p for p in U["pairs"] if p["model_id"] == "BIOMD0000001023" and p["pool"] == "s80007")
a3 = next(f for f in p7["front"] if f["n_params"] == 5 and f["node_count"] == 17)
num = dict((m, float(c)) for c, m in re.findall(
    r"([-+]?\s*[\d.]+(?:e[-+]?\d+)?)\*(Immune_cells\*Normal_cells|Normal_cells\*\*2|Normal_cells\*Tumor_cells|Normal_cells)(?=[\s)+-])",
    a3["expr"].replace("- ", "-").replace("+ ", "+")))
K3 = float(re.search(r"/\(Normal_cells \+ ([\d.]+)\)", a3["expr"]).group(1))
A3 = {"r": num["Normal_cells"] / K3, "g": -num["Normal_cells*Tumor_cells"] / K3,
      "e": -num["Immune_cells*Normal_cells"] / K3, "c": -num["Normal_cells**2"] / K3, "K": K3,
      "L_over_L_star": a3["L_over_L_star"]}
A3["Ncap"] = A3["r"] / A3["c"]


def cit(ref, pmid, pmcid, doi, kind, finding, relation):
    return {"ref": ref, "pmid": pmid, "pmcid": pmcid, "doi": doi, "kind": kind, "finding": finding,
            "relation": relation}


L1 = {
    "id": "E1",
    "claim": "Tumor-induced loss of normal cells is bounded per tumor cell, i.e. saturates in normal-cell density (element of A1 and A3; first-order form in A2)",
    "citations": [
        cit("van Neerven SM et al. 2021. Nature 594:436-441", "34079128", "", "10.1038/s41586-021-03558-4",
            "experimental (mouse intestine, organoids)",
            "Apc-mutant intestinal stem cells eliminate wild-type neighbours: &ldquo;Apc-mutant ISCs function as bona fide supercompetitors by secreting WNT antagonists, thereby inducing differentiation of neighbouring wild-type ISCs.&rdquo;",
            "SUPPORTS"),
        cit("Flanagan DJ et al. 2021. Nature 594:430-435", "34079124", "PMC7615049", "10.1038/s41586-021-03525-z",
            "experimental (mouse intestine, organoids)",
            "NOTUM from Apc-mutant clones &ldquo;actively inhibited the proliferation of surrounding wild-type crypt cells and drove their differentiation&rdquo;. Full text: wild-type crypts &ldquo;immediately adjacent&rdquo; to mutant clones were smaller than those &ldquo;at least two- crypt- diameters away (Remote)&rdquo;. The effect is confined to a neighbourhood.",
            "SUPPORTS"),
        cit("Yum MK et al. 2021. Nature 594:442-447", "34079126", "PMC7614896", "10.1038/s41586-021-03605-0",
            "experimental (mouse intestine, Red2Onco lineage tracing)",
            "Crypts expressing oncogenic KRAS or PI3K &ldquo;secrete BMP ligands that suppress local stem cell activity&rdquo;. Full text: wild-type clones in crypts neighbouring mutant crypts showed accelerated drift, while clones &ldquo;remote (&gt;2 crypt diameters)&rdquo; did not. The authors also note possible &ldquo;long-range paracrine signals&rdquo;.",
            "SUPPORTS"),
        cit("Levayer R, Dupont C, Moreno E. 2016. Curr Biol 26:670-677", "26898471", "PMC4791483", "10.1016/j.cub.2015.12.072",
            "experimental (Drosophila pupal notum)",
            "&ldquo;activation of the oncogene Ras in clones was sufficient to compress the neighboring tissue and eliminate cells up to several cell diameters away from the clones.&rdquo; Elimination range is bounded.",
            "SUPPORTS"),
        cit("Moreno E, Basler K. 2004. Cell 117:117-129", "15066287", "", "10.1016/s0092-8674(04)00262-4",
            "experimental (Drosophila imaginal discs)",
            "Cells with higher dMyc behave as &ldquo;super-competitors&rdquo;: &ldquo;a novel mode of clonal expansion that causes, but also relies on, the killing of surrounding cells.&rdquo;",
            "SUPPORTS"),
        cit("de la Cova C et al. 2004. Cell 117:107-116", "15066286", "", "10.1016/s0092-8674(04)00214-4",
            "experimental (Drosophila wing)",
            "&ldquo;local expression of the Drosophila growth regulator dMyc ... induces cell competition and leads to the death of nearby wild-type cells&rdquo;, executed through hid.",
            "SUPPORTS"),
    ],
    "synthesis": (
        "Six experimental studies show that transformed cells suppress, displace or kill normal neighbours through a mechanism confined to a neighbourhood. "
        "Three are in mouse intestine (2021), where wild-type crypts adjacent to mutant clones are affected and crypts more than two to three crypt diameters away are not. "
        "Three are in Drosophila, with elimination up to several cell diameters from Ras clones. "
        "A removal mechanism with a bounded range limits the number of normal cells one tumor cell can affect per unit time. That is the saturating form of A1, &gamma;NT/(1 + N/K), and to first order A2. "
        "None of these studies measures removal rate against normal-cell density, so the hyperbolic form and the value of K are inferred, not measured. "
        "In the mammalian studies the agent is a secreted WNT antagonist (NOTUM) or BMP ligand that suppresses proliferation and drives differentiation. This matches the authors' wording for &gamma;, tumor cells that &ldquo;inhibit or attack&rdquo; normal cells. "
        "No study supports the sign change of the literal A2 term above K<sub>T</sub>; that sign change is an artefact of the first-order form."),
}

L2 = {
    "id": "E2",
    "claim": "Immune-mediated loss of cells saturates in target-cell density: bounded per-effector killing (element of A1 and A3)",
    "citations": [
        cit("LeFever AV, Truitt RL. 1986. J Immunogenet 13:275-285", "3493298", "", "10.1111/j.1744-313x.1986.tb01112.x",
            "experimental (cloned murine CTL, in vitro)",
            "Lysis of normal and leukaemic targets analysed as enzyme kinetics: &ldquo;Vmax (the maximal rate of target cell lysis achieved by a given effector population) and Km (the target cell number resulting in 1/2Vmax) values were determined over a wide range of target and effector cell concentrations.&rdquo; Both were proportional to effector number.",
            "SUPPORTS"),
        cit("Callewaert DM et al. 1983. Scand J Immunol 17:479-487", "6857157", "", "10.1111/j.1365-3083.1983.tb00815.x",
            "experimental (human NK and antibody-dependent cytotoxicity, in vitro)",
            "Cytotoxicity measured as an enzyme-like reaction with &ldquo;Vmax, the maximal rate of target cell lysis ... and KMapp, the apparent Michaelis constant&rdquo;. KMapp was approximately equal to the effector-cell concentration.",
            "SUPPORTS"),
        cit("Halle S et al. 2016. Immunity 44:233-245", "26872694", "PMC4846978", "10.1016/j.immuni.2016.01.010",
            "experimental (two-photon imaging in mice) with a model fitted to it",
            "&ldquo;On average, one CTL killed 2-16 virus-infected cells per day as determined by real-time imaging and by mathematical modeling.&rdquo; Per-effector killing capacity is bounded in vivo.",
            "SUPPORTS"),
        cit("Breart B et al. 2008. J Clin Invest 118:1390-1397", "18357341", "PMC2268880", "10.1172/JCI34388",
            "experimental (intravital imaging, mouse tumor)",
            "&ldquo;the killing of 1 target cell by an individual CTL took an extended period of time, 6 hours on average, which suggested that the slow rate of killing intrinsically limits the efficiency of antitumor T cell responses.&rdquo; A handling time.",
            "SUPPORTS"),
        cit("Bhat R, Watzl C. 2007. PLoS One 2:e326", "17389917", "PMC1828617", "10.1371/journal.pone.0000326",
            "experimental (human NK cells, in vitro)",
            "&ldquo;on an average, a single IL-2 activated NK cell can kill four target cells&rdquo;; serial killing depletes perforin and granzyme B.",
            "SUPPORTS"),
        cit("Weigelin B et al. 2021. Nat Commun 12:5217", "34471116", "PMC8410835", "10.1038/s41467-021-25282-3",
            "experimental (live imaging in vitro and in mouse melanoma) with statistical models",
            "CTL often fail to kill in 1:1 conjugation; &ldquo;3 serial hits delivered with decay intervals below 50 min discriminate between tumor cell death or survival&rdquo;. Killing depends on the local CTL density.",
            "SUPPORTS"),
        cit("de Pillis LG, Radunskaya AE, Wiseman CL. 2005. Cancer Res 65:7950-7958; data from Diefenbach A et al. 2001. Nature 413:165-171 (PMID 11557981, PMC3900321, doi:10.1038/35093109) and Dudley ME et al. 2002. Science 298:850-854 (PMID 12242449, PMC1764179, doi:10.1126/science.1076514)",
            "16140967", "", "10.1158/0008-5472.CAN-05-0564",
            "model fitted to named experimental data (chromium-release lysis, tumor growth)",
            "Interaction functions fitted by least squares to CD8<sup>+</sup> T-tumor and NK-tumor lysis data. &ldquo;The new functional forms developed show that there is a clear distinction between the dynamics of NK and CD8+ T cells&rdquo;. The CD8<sup>+</sup> term saturates in the effector:target ratio; the NK term is mass action.",
            "LIMITS"),
        cit("Ganusov VV, Barber DL, De Boer RJ. 2011. PLoS One 6:e15959; data from Barber DL, Wherry EJ, Ahmed R. 2003. J Immunol 171:27-31 (PMID 12816979, doi:10.4049/jimmunol.171.1.27)",
            "21283669", "PMC3025913", "10.1371/journal.pone.0015959",
            "model fitted to named experimental data (in vivo killing of peptide-pulsed targets, mouse spleen)",
            "&ldquo;the killing of targets follows the law of mass-action, i.e., the death rate of individual target cells remains proportional to the frequency (or the total number) of specific CD8 T cells in the spleen despite the fact that effector cell densities and effector to target ratios vary about a 1000-fold.&rdquo;",
            "CONTRADICTS"),
        cit("Budhu S et al. 2010. J Exp Med 207:223-235", "20065066", "PMC2812553", "10.1084/jem.20091279",
            "experimental (collagen-fibrin gels, mouse melanoma)",
            "Full text: &ldquo;Killing of SIINFEKL-B16 cells depended on OT-1 cell concentration and was unrelated to the effector/target cell ratio&rdquo;; at a fixed OT-1 concentration about 98 per cent of targets were killed in 24 h across the target concentrations tested.",
            "CONTRADICTS"),
        cit("Gadhamsetty S et al. 2014. Biophys J 106:1780-1791", "24739177", "PMC4008826", "10.1016/j.bpj.2014.01.048",
            "simulation only (cellular Potts model); not counted as evidence",
            "&ldquo;the total killing rate saturates both with the CTL and the target cell densities&rdquo; in simulated lymphoid tissue. Listed because it is often cited for this form; it contains no experimental data.",
            "LIMITS"),
    ],
    "synthesis": (
        "Bounded per-effector killing is measured directly: 2 to 16 targets per CTL per day in vivo, about 6 h per kill, about 4 targets per activated NK cell, and several sublethal hits per kill. "
        "In vitro lysis follows Michaelis&ndash;Menten kinetics in target number (Vmax, Km). "
        "Against this, in mouse spleen and in collagen&ndash;fibrin gels the per-target death rate was proportional to effector concentration and independent of the effector:target ratio over about 1000-fold ranges, which is mass action in the target. "
        "The evidence supports saturation at high target load and mass action at the target densities of those assays. "
        "It does not decide which regime applies to the model's normal-cell compartment, which the authors describe as holding the abnormal cells that &eta; acts on. "
        "This element of A1 is contested, not established."),
}

L3 = {
    "id": "E3",
    "claim": "Normal-cell proliferation has no finite carrying capacity; per-capita proliferation declines hyperbolically with density (element of A1 only)",
    "citations": [
        cit("Zhou X et al. 2018. Cell 172:744-757.e17", "29398113", "PMC7377352", "10.1016/j.cell.2018.01.015",
            "experimental (mouse fibroblasts and macrophages, culture)",
            "Carrying capacity measured as the cell number at which proliferation (EdU) reaches zero, from linear regressions of proliferation on cell number. Full text: &ldquo;Doubling the area of the well doubled the cell number at which proliferation reached zero&rdquo;. Fibroblast proliferation fell with density; macrophage proliferation was &ldquo;largely density-independent&rdquo;.",
            "CONTRADICTS"),
        cit("Puliafito A et al. 2012. PNAS 109:739-744", "22228306", "PMC3271933", "10.1073/pnas.1007809109",
            "experimental (MDCK epithelium, long-term tracking)",
            "Mitotic rate measured against cell size: &ldquo;complete arrest of mitosis occurs when cell area falls below a critical value&rdquo;, a finite saturation density.",
            "CONTRADICTS"),
        cit("Streichan SJ et al. 2014. PNAS 111:5586-5591", "24706777", "PMC3992650", "10.1073/pnas.1323016111",
            "experimental (MDCK epithelium, stretch and compression)",
            "A G1&ndash;S checkpoint &ldquo;prevents cells from entering S phase if the available space remains below a characteristic threshold because of crowding.&rdquo;",
            "CONTRADICTS"),
        cit("Gudipaty SA et al. 2017. Nature 543:118-121", "28199303", "PMC5334365", "10.1038/nature21407",
            "experimental (mammalian epithelia, zebrafish)",
            "&ldquo;mammalian epithelial cell division occurs in regions of low cell density where cells are stretched&rdquo;; crowding instead triggers extrusion. Cell number is held at a set point.",
            "CONTRADICTS"),
        cit("Eisenhoffer GT et al. 2012. Nature 484:546-549", "22504183", "PMC4593481", "10.1038/nature10999",
            "experimental (human, canine and zebrafish epithelia)",
            "&ldquo;overcrowding due to proliferation and migration induces extrusion of live cells to control epithelial cell numbers.&rdquo;",
            "CONTRADICTS"),
    ],
    "synthesis": (
        "Five experimental studies of non-transformed cells (mammalian epithelia and fibroblasts; zebrafish epidermis in two of them) show a finite saturation density or homeostatic cell number. "
        "Mitosis stops below a critical cell area, a space-dependent G1&ndash;S checkpoint operates, and crowding triggers extrusion. "
        "Zhou et al. measured a carrying capacity proportional to culture area and estimated it from a linear decline of proliferation with cell number, a logistic description; they did not test a hyperbolic form. "
        "A1's proliferation term rN/(1 + N/K), with no finite capacity, is contradicted. "
        "The deposited model, A2 and A3 keep a finite capacity, which these studies support. They do not calibrate its value in the model's relative units. "
        "Macrophages in the same study were largely density-independent, so the capacity is cell-type specific."),
}

verdict_html = f"""
<div class="col">
<p><strong>Question.</strong> For one unrecovered equation, is there an alternative returned by symbolic regression that describes different biology from the deposited equation and is supported by citable experimental evidence?</p>
<p><strong>Answer: yes, for BIOMD0000001023 N, with one returned alternative (A2) and one candidate the search found but did not return (A3).</strong></p>
</div>
<div class="tablewrap"><table><thead><tr><th class="l">Element</th><th class="l">Deposited</th><th class="l">A1 (s80008, returned)</th><th class="l">A2 (s80007, s80009, returned)</th><th class="l">A3 (s80007 front, not returned)</th><th class="l">Evidence</th></tr></thead><tbody>
<tr><td class="l">Tumor-induced loss</td><td class="l">mass action &gamma;NT</td><td class="l">saturating &gamma;NT/(1 + N/K)</td><td class="l">first-order saturating &gamma;NT(1 &minus; N/K<sub>T</sub>)</td><td class="l">saturating &gamma;NT/(1 + N/K)</td><td class="l"><span class="pill sup">supported</span> E1, form inferred</td></tr>
<tr><td class="l">Immune-induced loss</td><td class="l">mass action &eta;NI</td><td class="l">saturating &eta;NI/(1 + N/K)</td><td class="l">mass action &eta;NI</td><td class="l">saturating &eta;NI/(1 + N/K)</td><td class="l"><span class="pill lim">contested</span> E2</td></tr>
<tr><td class="l">Carrying capacity</td><td class="l">finite (3.34&times;10<sup>5</sup>)</td><td class="l">none</td><td class="l">finite</td><td class="l">finite ({A3['Ncap']:.0f})</td><td class="l"><span class="pill con">A1 contradicted</span> E3</td></tr>
</tbody></table></div>
<div class="col">
<ol>
<li><strong>A2 is defensible.</strong> It is the deposited equation with one new mechanism: the loss of normal cells caused by tumor cells is bounded per tumor cell, so the per-normal-cell loss rate falls as normal cells become more numerous.
That mechanism has citable experimental support (E1): bounded-range elimination or suppression of normal neighbours by transformed cells in mouse intestine (PMID 34079128, 34079124, 34079126) and in Drosophila (PMID 26898471, 15066287, 15066286).
Its other elements are those of the deposited equation, and its finite carrying capacity is supported (E3).
Three qualifications apply. (i) The support is for a bounded neighbourhood of action; no cited study measures the loss rate against normal-cell density, so the functional form is inferred. (ii) A2 must be read as the first-order form of the saturation, valid for N &laquo; K<sub>T</sub>; its literal term changes sign at K<sub>T</sub>, and nothing supports that. (iii) K<sub>T</sub> and A2's crowding coefficient (about 600 times the deposited value) were fitted to estimator error and have no experimental calibration.</li>
<li><strong>A1 is not defensible as written.</strong> Its saturating tumor term has the same support as A2's, and its saturating immune term is contested (E2). But it removes the carrying capacity of normal cells, which five experimental studies contradict (E3).</li>
<li><strong>A3, found but not returned, combines both.</strong> On the s80007 front at 5 free coefficients the search also found
dN/dt = N(r &minus; &gamma;T &minus; &eta;I &minus; cN)/(1 + N/K) with r = {A3['r']:.4f}, &gamma; = {A3['g']:.4f}, &eta; = {A3['e']:.4f}, c = {A3['c']:.2e}, K = {A3['K']:.0f}, at L/L* = {A3['L_over_L_star']:.4f}.
Its tumor and immune terms saturate in N and its proliferation has a finite capacity ({A3['Ncap']:.0f}). Every element is supported or, for the immune term, contested, and none is contradicted.
V5lex selected A2 instead, at the same coefficient count, because A2's tree has fewer nodes (15 against 17).</li>
<li><strong>What this does not show.</strong> The data cannot discriminate any of these from the deposited equation: they were generated by it, and the alternatives were selected because they absorb central-difference error (Figure 2).
The literature makes the alternative <em>admissible</em> as a hypothesis. Only the measurement in section 5 could <em>favour</em> it: the per-normal-cell loss rate at fixed tumor load across a 10<sup>2</sup>&ndash;10<sup>3</sup>-fold range of normal-cell density.</li>
</ol>
</div>
"""

doc = {
    "retrieved": "2026-10-05",
    "source_note": "PubMed metadata for every PMID; PMC full text for findings marked 'Full text'.",
    "A3": A3,
    "summary_finding": (
        "Tumor-induced loss that saturates in normal-cell density fits experiments showing that transformed cells suppress or eliminate normal neighbours only within a bounded range "
        "(three mouse-intestine studies, three Drosophila studies); no study measures the functional form. "
        "Bounded per-effector immune killing is measured, but in vivo and tissue-like assays also show mass-action killing at their target densities. "
        "A finite carrying capacity of non-transformed cells is measured in five studies, which contradicts A1's proliferation term"),
    "verdict_short": (
        "One returned alternative is defensible: A2 (s80007, s80009), the deposited equation with tumor-induced loss saturating in normal-cell density, read as the first-order form. "
        "A1 (s80008) is not, because it removes the carrying capacity. A form combining A1's saturation with a finite capacity (A3) was found on the s80007 front but not returned"),
    "verdict_html": verdict_html,
    "claims": [L1, L2, L3],
}
OUT.write_text(json.dumps(doc, indent=1))
print("wrote", OUT.relative_to(ROOT), "A3", {k: round(v, 6) for k, v in A3.items()})
