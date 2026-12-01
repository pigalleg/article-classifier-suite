<p align="center">
  <img src="logo_v1.png" alt="article_classifier_logo" width="200"/>
</p>

# Article Classifier Suite

Code, data and results for the paper *"Does Power System Research Address Industry Needs?
LLM-Based Analysis of IEEE Publications, 2000–2026"*.

The paper measures how power system research relates to the needs of system operators (SOs).
It analyses 31,223 papers published in the six IEEE Power and Energy Society (PES) Transactions
between 2000 and July 2026. SO needs are represented by the 48 research questions of the
[G-PST Research Agenda 2025](https://globalpst.org/2025-g-pst-research-agenda/), which was
developed together with SOs worldwide. The analysis has three parts:

1. **Alignment.** How closely do papers address the SO priority questions? A panel of five
   large language models (LLMs) scores 6,005 IEEE Transactions on Power Systems (TPWRS)
   abstracts from 2015–2026 against each question.
2. **Involvement.** How often do SOs co-author these papers? Author affiliations of all 31,223
   papers are matched against curated lists of SOs, grid companies and SO-owned research
   institutes.
3. **Uptake.** How often do SOs cite these papers? References in 84 public SO documents are
   matched to the IEEE PES corpus.

The main findings are:

- Over 20% of recent TPWRS papers have high affinity with at least one SO priority question.
- About 8% of recent papers across the six Transactions have an author at an SO or grid
  company, and these papers come mostly from a few large state-owned utilities.
- SOs rarely cite IEEE research: the 84 documents from 9 SOs contain 674 citations, of which
  24 are IEEE PES Transactions papers.

## Methodology

<p align="center">
  <img src="methodology_flowchart.png" alt="Methodology: inputs, three analyses (alignment, SO involvement, uptake) and outputs" width="800"/>
</p>

The inputs (1) include the IEEE PES publications, the SO research priority questions, expert
reference labels, and SO documents. Three complementary analyses follow. In the alignment
analysis (2), a panel of five LLMs scores the affinity between publication abstracts and the
48 research questions. The SO involvement analysis (3) matches author affiliations against
LLM-curated reference lists of SOs, grid companies, and SO-owned research institutes. The
uptake analysis (4) matches references in SO documents to the IEEE PES corpus. The outputs (5)
show how well IEEE research aligns with operator priorities, how often operators help write
it, and how often they cite it. Steps performed by LLMs are shown in teal.

## Repository structure

```
article-classifier-suite/
├── article-alignment-classifier/   (2) alignment: LLM affinity scoring of abstracts against the research questions
├── SO-involvement-in-authorship/   (3) involvement: papers with authors from SOs, grid companies and their institutes
├── research-uptake-by-SO/          (4) uptake: citations of IEEE PES papers in SO documents
├── readme_figures/                 fixed copies of the figures shown in this README
├── methodology_flowchart.png
└── logo_v1.png
```

Each analysis is a separate project with its own environment, scripts, data and README.

| Folder | What it does | Main outputs |
|---|---|---|
| [`article-alignment-classifier/`](article-alignment-classifier/) | Scores each abstract–question pair from 0 to 119 with five LLMs (Claude Haiku 4.5, DeepSeek V4 Flash, Gemini 3.1 Flash-Lite, Gemma 4 31B, GPT-5.4 mini), takes the mean, and maps it to six affinity levels from Low to High+. Also contains the prompts, few-shot examples and the benchmark against expert labels. | Scores for every TPWRS paper and question; programme-level coverage by year (Figs. 2–4 of the paper) |
| [`SO-involvement-in-authorship/`](SO-involvement-in-authorship/) | Matches every author affiliation against reference lists of SOs, grid companies and SO-owned research institutes, built with an LLM and reviewed by hand. The matching itself is rule-based and calls no LLM. | One row per paper with its SO flags; top organisations; Fig. 5 |
| [`research-uptake-by-SO/`](research-uptake-by-SO/) | Collects technical reports, roadmaps and white papers from SO websites, extracts their reference lists, and matches the references to the IEEE PES corpus by DOI. | Citation counts by SO, journal, year and programme; Tables V–VI and Fig. 6 |

## Data

| Data | Where |
|---|---|
| IEEE PES corpus: title, abstract, authors, affiliations, DOI, journal and year of every paper in TPWRS, TPWRD, TSG, TSTE, TEC and TEMPR, exported from IEEE Xplore | `article-alignment-classifier/data/raw/*_ieee.csv`; a copy without abstracts is in `SO-involvement-in-authorship/data/ieee_papers.csv` |
| G-PST Research Agenda 2025: 48 questions in six programmes (IBR, Stability, DER, CROF, Services, Planning) | `article-alignment-classifier/data/raw/Research Agenda 2025.xlsx`, cleaned in `data/processed/` |
| Expert labels: 105 TPWRS abstracts classified independently by two experts | `article-alignment-classifier/data/raw/Abstracts Evaluation Template - *.xlsx` and `data/processed/affinity_calibration/` |
| LLM scores of the TPWRS abstracts, one folder per year | `article-alignment-classifier/data/results/affinity_benchmark/`, versioned with DVC (see [`docs/dvc-setup.md`](article-alignment-classifier/docs/dvc-setup.md)) |
| SO documents: the list of documents with their URLs, the extracted references and their classification | `research-uptake-by-SO/data/interim/`. The PDFs are not stored and can be downloaded again from their URLs. |

## Getting started

Clone the repository and work inside one project folder. Each README gives the full steps.

**Alignment** (Python 3.10). Scoring calls the LLM APIs and needs credentials; see the
[setup guide](article-alignment-classifier/docs/setup.md). The paper's figures can be redrawn
from the stored scores without calling any LLM:

```bash
cd article-alignment-classifier
pip install -r requirements.txt
dvc pull data/results/affinity_benchmark/tpwrs_2015_tpwrs_2015.dvc   # ... one per year, 2015-2026
python scripts/util/generate_article_figures.py
```

**Involvement** (Python 3.11). No LLM is called:

```bash
cd SO-involvement-in-authorship
pip install -r requirements.txt
python scripts/03_classify_papers.py
python scripts/04_top_organisations.py
python scripts/05_plot_figure.py
```

**Uptake** (Python 3.11, conda). This re-runs the analysis on the committed citation data and
checks that the published results are reproduced exactly:

```bash
cd research-uptake-by-SO
conda env create -f environment.yml
conda activate so-involvement
python scripts/verify_outputs.py
```

## Results

<p align="center">
  <img src="readme_figures/alignment_headline.png" alt="Share of TPWRS papers per year with Moderate-or-better, High-or-better and Low affinity to the G-PST Research Agenda questions" width="500"/>
</p>

**Alignment.** Share of TPWRS papers per year whose best-matching research question reaches
Moderate-or-better or High-or-better affinity, or stays Low. More than 80% of papers reach
Moderate-or-better throughout 2015–2026, and the High-or-better share has grown in recent
years. Numbers in brackets give the papers analysed each year; 2026 covers January–July only.

<p align="center">
  <img src="readme_figures/alignment_by_programme.png" alt="Share of TPWRS papers per year by affinity level, one panel per research programme" width="500"/>
</p>

**Alignment by programme.** Share of TPWRS papers per year at each affinity level, Low to High+,
for each of the six research programmes. CROF and Stability have the broadest coverage; IBR and
DER the narrowest. The values in brackets show the change between 2015–2017 and 2024–2026.

<p align="center">
  <img src="readme_figures/so_involvement.png" alt="SO involvement in IEEE publications: papers per year, share with SO-affiliated authors, and SO-affiliated papers by journal and year" width="800"/>
</p>

**Involvement.** (a) Research papers per year in the six Transactions, (b) share of papers with
at least one author from an SO or grid company, or from an SO-owned research institute, and
(c) papers with an SO or grid-company author by journal and year. Over 2000–2026, 8.6% of
papers have an author at an SO or grid company and 5.1% at an SO-owned research institute.

<p align="center">
  <img src="readme_figures/uptake_citations_by_programme.png" alt="Citations in SO documents by research programme, split into IEEE PES Transactions, other journals and conferences, and other sources" width="500"/>
</p>

**Uptake.** Citations in SO documents by the research programme of the citing document. Of the
674 citations, 24 (3.6%) are IEEE PES Transactions papers; most are reports, standards and
other operational material.

## Authors and acknowledgements

- **Pablo Gallegos G.**, Department of Electrical and Electronic Engineering, Imperial College London
- **Andrey Churkin**, Dyson School of Design Engineering, Imperial College London
- **Gabriel Covarrubias Maureira**, Department of Electrical and Electronic Engineering, Imperial College London
- **Abdelrahman Ayad**, National Laboratory of the Rockies, Golden, CO, USA
- **Mark O'Malley**, Department of Electrical and Electronic Engineering, Imperial College London

This work was supported by the Leverhulme International Professorship (grant LIP-2020-002) and
by the Electric Power Innovation for a Carbon-free Society (EPICS) Centre (UKRI project
EP/Y025946/1).

## References

1. P. Gallegos G., A. Churkin, G. Covarrubias Maureira, A. Ayad, and M. O'Malley, "Does Power
   System Research Address Industry Needs? LLM-Based Analysis of IEEE Publications, 2000–2026,"
   arXiv, 2026. [Link to be added]
2. Global Power System Transformation Consortium (G-PST), "G-PST Research Agenda 2025," G-PST,
   Tech. Rep., 2025. [Online]. Available: https://globalpst.org/2025-g-pst-research-agenda/
