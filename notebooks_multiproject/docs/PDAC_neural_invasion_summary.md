# Integrated single-cell and spatial transcriptomics uncover distinct cellular subtypes involved in neural invasion in pancreatic cancer

**Chen M-M, Gao Q, Ning H, et al. — *Cancer Cell* 43, 1656–1676 (8 September 2025)**
DOI: [10.1016/j.ccell.2025.06.020](https://doi.org/10.1016/j.ccell.2025.06.020) · Open access (CC BY-NC)
Lead contact: Zemin Zhang (Peking University / BIOPIC); co-corresponding: M-M Chen (Shenzhen Bay Laboratory), Q Zhang and R Chen (Guangdong Provincial People's Hospital)

---

## 1. Question and rationale

The pancreas is densely innervated, and PDAC has the highest rate of neural invasion (NI) of any cancer — reported at 80–100% — with NI acting as an independent predictor of poor prognosis, local recurrence, metastasis and pain. Despite this, the cells that live *inside* and *immediately around* tumour-associated nerves had never been systematically characterised in human tissue, largely because neurons are hard to capture transcriptomically and suitable clinical material is scarce. The study asks: **which cells surround non-invaded versus invaded nerves, which cells live inside nerves, and which cancer and neural subpopulations actively drive invasion?**

## 2. Cohort and design

- **25 treatment-naive PDAC patients, 62 samples** (tumour, matched adjacent normal, peripheral blood).
- NI graded by two independent pathologists on H&E using a per-nerve severity score: 0 = non-invaded, 1 = epineural association (ENA), 2 = perineural invasion (PNI), 3 = endoneural invasion (ENI); the sample score is the average over all nerves and sections. Patients split by DBSCAN + Gaussian mixture model into **low-NI (n = 8, median score 0.02)** and **high-NI (n = 17, median 0.83)**.
- Critically, **NI score did not correlate with tumour size or TNM stage** in this cohort — so the contrasts below are not simply a proxy for tumour stage.
- Modalities: scRNA-seq + scTCR-seq on 13 fresh tumours, 8 adjacent normals, 12 bloods; snRNA-seq on 8 archived FFPE tumours (used to bolster the low-NI group); 10x Visium spatial transcriptomics (ST) on 16 FFPE + 5 frozen tumours; multiplex IHC (mIHC) on parallel sections; plus in vitro assays and an external ST validation cohort.
- Yield: **199,184 single cells + 32,005 single nuclei**, 44 immune / 14 stromal / 9 ductal subsets, 6,503 TCR clonotypes from 105,339 T cells, and **81,714 ST spots across 21 sections** (median 8,705 UMIs and 4,220 genes per spot). ST clustering gave **12 spatial niches** (TLS, endocrine, peri-vascular, plasma-enriched, TAM-enriched, CAF-enriched, non-malignant pancreas, nerve, and four malignant-ductal niches). sc/sn data were mapped onto ST by RCTD deconvolution; Schwann cells fell predominantly into the nerve niche, an internal validity check.
- mIHC showed nerve bundles contained TH+ sympathetic and CGRP+ sensory neurons, with ChAT+ parasympathetic fibres rare; both sympathetic- and sensory-dominant nerves were susceptible to invasion.

## 3. Principal findings

### 3.1 Malignant subpopulations differ in nerve-invading potential

Nine ductal clusters were resolved; D01_Ductal-CFTR had near-normal inferred CNV and normal ductal markers, the rest were malignant. Aligning to published classical/basal schemes: **D09_Ductal-CEACAM6 = basal-like**, **D08_Ductal-CEACAM5 = classical**, **D04_Ductal-GABRP and D05_Ductal-PRSS1 = intermediate**, and **D02_Ductal-APOA2 = neuroendocrine-like**. Morphology read off ST spots that were >80% one subtype matched these assignments (tubular glands for classical, sheets of pleomorphic anaplastic cells for basal-like, neuroendocrine cytology for APOA2).

- **D02_Ductal-APOA2 was exclusive to the low-NI group**, formed its own spatial niche, scored lowest for EMT, and was defined by lipid/cholesterol metabolism genes (APOA2, APOA1, ALB) — consistent with earlier work linking cholesterol depletion to a basal switch and EMT.
- Near invaded nerves (within one ST spot), **D09_Ductal-CEACAM6 and D04_Ductal-GABRP were the most prevalent**. CEACAM6 cells had the highest EMT score, elevated WNT and integrin/ameboidal-migration programmes, and upregulated ECM-degrading CTSA/CTSB. GABRP cells scored highest on a curated NI-related gene set.
- No GAD65+ GABAergic neurons were detected even where GABRP+ cancer cells were abundant, supporting a GABA-independent, **KCNN4-synergistic** mechanism; mIHC confirmed GABRP/KCNN4 co-expression. The two subtypes therefore represent **divergent invasion strategies**, not one route.

### 3.2 Low-NI tumours are organised around tertiary lymphoid structures

Low-NI tissues were enriched for germinal-centre B cells (B03_GCB-RGS13), plasmablasts and IgG plasma cells, and — by ST — for naive B, GCB and CXCL13+ Tfh-like cells, i.e. the building blocks of **tertiary lymphoid structures (TLSs)**. PCA on niche composition separated low-NI samples as a distinct cluster, with higher TLS, plasma-enriched and peri-vascular niche fractions. CD8_Temra-CX3CR1 effector-memory cells were enriched in low-NI tumours and, by STARTRAC, showed both the strongest clonal expansion and the highest blood-to-tumour migration of any T subset there, localising to TLS, plasma and peri-vascular niches. High-NI tumours instead showed more FOXP3+ Tregs and exhausted CD8 T cells (localised in ductal niches), more NLRP3+ inflammatory TAMs, more myCAF (F01_myCAF-MMP11) and tumour-like CAF (F03_tCAF-MME), and fewer progenitor-like CAFs (DPT/CFD/PI16).

### 3.3 Two opposing peri-neural microenvironments

Comparing the ~200 µm shell around nerves (523 invaded vs 230 non-invaded nerve spots):

| | **Non-invaded nerves** | **Invaded nerves** |
|---|---|---|
| Enriched cells | GCB, CXCL13+ Tfh, LAMP3+ cDC | NLRP3+ macrophages, CXCL8+ neutrophils, myCAF, tCAF |
| Niches approaching the nerve | TLS and plasma-enriched fractions rise with proximity | no such gradient |
| CAF phenotype (mIHC) | PI16+ FAP-low progenitor-like | CD138+ FAP-high myCAF |
| Signalling (COMMOT) | CXCL, CCL, IL-16, BAFF, APRIL, IL-2, LIGHT, CD40 — adaptive immune support | IL-10, TGF-β, IL-1 — immunosuppression plus innate inflammation |

Of 141 non-invaded nerve fibres across 9 tumours, 90 were TLS-associated (within 100 µm); the association collapsed for invaded nerves, and was weaker for non-invaded nerves in adjacent normal tissue — so these **nerve–TLS structures (NTSs) are tumour-associated**. About half of all intratumoural TLSs had a nerve fibre within 100 µm. mIHC showed **CXCL12 from LUM+ nerve-associated fibroblasts alongside CXCR4+ CD20+ B cells**, a plausible (though not functionally proven) recruitment axis for TLS assembly.

### 3.4 What lives inside the nerve

Schwann cells, myeloid cells and fibroblasts dominate tumour-associated nerves.

- **F07_Fibro-NRP2 — a distinct endoneurial fibroblast.** LUM+/DCN+ like other fibroblasts but uniquely expressing axonogenesis genes NGFR, NRP2, AUTS2, RGMA; mapped inside nerves by ST and spatially adjacent to Schwann cells by MISTy; APOD+ confirmed by mIHC. Pathways point to axonogenesis, stem-cell differentiation, vasculogenesis and myeloid homeostasis.
- **Macrophage switch.** Non-invaded nerves are dominated by tissue-resident-like **M08_Macro-LYVE1**; invaded nerves lose these and gain **M10_Macro-SPP1** (SPP1+/TREM2+, enriched for synapse pruning, phagocytosis, angiogenesis). RNA velocity and PAGA both suggest SPP1+ cells arise from the LYVE1+ resident pool rather than from infiltrating monocytes, which were sparse — i.e. a local repair-like response to invasion.
- **Three Schwann subsets.** S01_Schwann-ABCA8 (myelinating: MPZ, MBP, EGR2); S03_Schwann-SERPINA3 (AP-1 family JUNB/JUND/FOS, GFAP, CCL2 — a repair phenotype, significantly increased in invaded nerve spots); and S02_Schwann-TGFBI.

### 3.5 TGFBI+ Schwann cells sit at the invading edge and promote migration

This is the central mechanistic claim.

1. **Location.** S02_Schwann-TGFBI rises and S01_Schwann-ABCA8 falls with proximity to malignant niches; mIHC puts TGFBI+ SOX10+ Schwann cells in direct contact with invading cancer cells along the invading edge.
2. **Phenotype.** High ECM genes (FN1, COL12A1, CCN3, TGFBI) and growth factors (FGF5, MDK, BTC); pathways for cadherin binding, focal adhesion, integrin signalling, and neuron projection/migration.
3. **Induction.** SCENIC regulons implicate TGF-β-linked TFs RUNX1, TFAP2A, SMAD1. CytoSig and NicheNet both rank **TGF-β1** top (HGF second, but HGF was barely expressed near invaded nerves). CellChat and expression data point to **NLRP3+ macrophages and MMP11+ myCAFs — the same cells enriched around invaded nerves — as the TGF-β1 source**, confirmed by mIHC.
4. **Function in vitro.** Using sNF96.2 Schwann cells (shown by ssGSEA against bulk RNA-seq to match the S02 signature rather than S01 or S03): PANC-1 migrated preferentially toward sNF96.2 cells; TGF-β1 treatment raised TGFBI/FN1 and lowered ABCA8, and the TGF-βRI inhibitor **SB505124 abolished both the induction and the enhanced PANC-1 migration/invasion**. Supernatant from TGF-β1-treated Schwann cells accelerated PANC-1 and MIA PaCa-2 random migration. Notably, **recombinant TGFBI protein alone had only a slight effect**, so TGFBI is a marker of the state rather than demonstrably the effector — additional secreted mediators are implied.
5. **Clinical correlate.** Schwann cells in external NI-positive samples resembled S02; the S02 signature stratified poor survival in a published cohort (N = 136) and in TCGA.

## 4. Interpretation

The paper reframes neural invasion as a property of a **local three-way ecosystem** — cancer cell state, nerve-intrinsic glial/fibroblast state, and a surrounding immune-stromal compartment — rather than a bilateral cancer–nerve conversation. Two contrasting configurations emerge: nerves wrapped in TLS-like adaptive immunity with progenitor-like CAFs and resident LYVE1+ macrophages stay uninvaded; nerves surrounded by NLRP3+ inflammatory TAMs, CXCL8+ neutrophils and myCAFs, bathed in TGF-β and IL-1, acquire TGFBI+ Schwann cells at the invading edge and are invaded. That places **TGF-β blockade, NLRP3/IL-1 signalling, and the GABRP–KCNN4 axis** as candidate intervention points, and makes the nerve–TLS structure an interesting target for immune-based strategies. The concordance between molecular subtype and H&E morphology also suggests image-based AI classification could be feasible.

## 5. Stated limitations

Neurons themselves could not be profiled (somata sit in ganglia and axonal RNA is scarce), so no neuronal transcriptome is reported; "normal" comparisons used adjacent pancreas, which may already be inflamed; canonical iCAF/apCAF subtypes were not recovered; the Schwann-cell mechanism rests on in vitro assays with a single cell line pair and in situ staining, without in vivo or real-time validation. Causality for the CXCL12–CXCR4/TLS axis and for the macrophage LYVE1→SPP1 trajectory is inferred, not demonstrated.

## 6. Methods and resources at a glance

Cell Ranger 7.1.0 / Space Ranger 2.1.0 (GRCh38); Seurat 4.3.0 (QC: 200–6,000 genes, <25,000 UMIs, <25% mitochondrial reads; 3,000 HVGs; Louvain at resolution 1); BBKNN for sc/sn batch correction and Harmony for ST; inferCNV for malignancy; spacexr/RCTD for deconvolution; COMMOT, CellChat, NicheNet, CytoSig for communication; mistyR for spatial co-localisation; pySCENIC for regulons; miloR and Ro/e for differential abundance; STARTRAC for TCR dynamics; scVelo and PAGA for trajectories; GSVA/irGSEA/AUCell/clusterProfiler/scMetabolism for scoring.

**Data:** processed matrices and scTCR at GEO **GSE278694**; raw FASTQs at GSA-Human **HRA008568**; code at `github.com/PDAC-zhanglab/PDAC`; browsable atlas at `pdac.cancer-pku.cn`. External datasets used: GSE212964 (sNF96.2 bulk RNA-seq), GSE214295 (Schwann cells in NI+ samples).

**Supplementary files accompanying this summary:**

| File | Content |
|---|---|
| mmc1.pdf | Figures S1–S8 with legends |
| mmc2.xlsx | Table S1 — cohort and donor metadata (sheets S1A–S1C) |
| mmc3.xlsx | Table S2 — DEGs for all cell subsets (per-compartment sheets) |
| mmc4.xlsx | Table S3 — gene lists for gene-set scoring |
| mmc5.xlsx | Table S4 — MISTy cell-subset interaction strengths |
| mmc6.xlsx | Table S5 — S02_Schwann-TGFBI DEGs used for survival analysis |
| mmc7.pdf | Full article including supplementary material |
