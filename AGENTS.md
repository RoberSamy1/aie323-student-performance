# Student Academic Performance and Risk Analysis

## Project context

This is Project 3 for AIE323 Data Mining. The team uses the Portuguese-course subset of the UCI Student Performance dataset to estimate final grades and risk categories before first-period grades are available, describe cohort behavior groups, and demonstrate the results in Streamlit. The assignment reference is `Data_Mining_Guided_Project.pdf`. Project 3 is on page 2, and the general requirements, deployment standards, and submission deliverables apply as well.

Start with [README.md](README.md) for setup, [PROJECT_OVERVIEW.ipynb](PROJECT_OVERVIEW.ipynb) for the team walkthrough, and [the final report](Student_Academic_Performance_Final_Report.pdf) for the methodology and evidence. Resolve file paths relative to this folder so any teammate can reproduce the project.

## Data and model contracts

- Keep `student-por.csv` as the semicolon-delimited source. It has 649 records and 33 columns. Credit Paulo Cortez (2008), UCI Machine Learning Repository, DOI `10.24432/C5TG7T`, CC BY 4.0. [Dataset documentation](https://archive.ics.uci.edu/dataset/320/student%2Bperformance)
- `G3` is the observed final grade on a 0–20 scale and the regression target. The classification labels use observed `G3` at training time. High risk is 0–9 (100 records), near pass threshold is 10–11 (201), and lower risk is 12–20 (348). The original study puts the pass mark at 10 and identifies 10–11 as the lowest passing band.
- The prototype uses `age`, `failures`, `traveltime`, `Medu`, `Fedu`, `nursery`, and `reason`. Their availability at intake is a hypothesis to verify prospectively. Keep `school`, `sex`, and `address` for subgroup audits. Exclude `G1`, `G2`, `G3`, total absences, and questionnaire fields with unclear timing from the supervised inputs.
- Use `student_preprocessing.py` for the label definitions, 519/130 stratified split with seed 42, feature engineering, and reusable pipelines. Fit imputation, encoding, scaling, and optional feature selection inside each training fold. Use the test split for final evaluation. The candidate features are the higher parent-education code and a flag for a commute of at least 30 minutes combined with a past failure.
- Keep clustering descriptive. It uses the full historical cohort and seven behavior fields, including recorded total absences. Apply `log1p` to absences, then standardize the inputs. Fit K-means from behavior alone. Use PCA for the two-dimensional view and summarize grades only after assigning groups.

## Evidence map

| File | What it establishes |
| --- | --- |
| `01-data-understanding.ipynb` | Dataset source, dictionary, `G3`, and checks for missing values, duplicate rows, and unusual values |
| `02-exploratory-data-analysis.ipynb` | Ten interpreted charts and the grade-band rationale |
| `03-preprocessing-and-feature-engineering.ipynb` | Intake, audit, and deferred field roles, shared split, fitted encoders, and input checks |
| `04-classification-models.ipynb` | Majority baseline, logistic regression, decision tree, and random forest. Five-fold tuning, ANOVA top 60% comparison, confusion matrix, subgroup errors, and permutation importance |
| `05-regression-models.ipynb` | Training-median baseline, ridge, random forest, and errors by observed grade |
| `06-student-behavior-clustering.ipynb` | K-means for two through six groups, stability across seeds, behavior profiles, and grade context |
| `07-ai-assistant-and-insights.ipynb` | Local retrieval checks, five actionable findings, limitations, and three testable improvements |
| `student_preprocessing.py`, `app_models.py`, `streamlit_app.py` | Shared preprocessing, notebook-selected model settings, input validation, and app interface |
| `project_assistant.py` | Source-linked TF-IDF evidence search and fallback responses |

## Latest verified results

- Classifier selected by training macro F1. Logistic regression scored **0.505** in cross-validation, versus 0.504 for the random forest. Selected settings use the engineered inputs, top 60% of encoded features, `C=1`, and no class weighting. Holdout macro F1 was **0.333** versus **0.233** for the majority baseline. It caught **1 of 20** high-risk cases, with 5% recall and 25% precision.
- Ridge regression uses the engineered inputs and `alpha=10`. Holdout MAE was **2.29** grade points versus **2.36** for the median baseline. Mean signed error was **+5.28** points for the 20 test grades below 10.
- K-means produced groups of **455** and **194** records. Silhouette was **0.221** and mean agreement across the tested seeds was **1.000 ARI**. Below-pass shares of **12.09%** and **23.20%** were calculated after grouping.
- The local app has Prediction, What-If Analysis, Behavior Groups, and Project Assistant tabs. What-If uses the last submitted Prediction profile and changes one field at a time. It shows all grade-band ranges with baseline and scenario percentages. Explain its outputs as model estimates and sensitivity to inputs. Use hypothetical profiles for the demo.

## Reproduce and maintain

- Use Python 3.14 and install `requirements.txt` in an isolated environment as described in the README. Select that environment as the Jupyter kernel. Run each numbered notebook from the top. Keep the original CSV and helper modules next to the notebooks. Use `from IPython.display import display as show_output` for rich notebook output.
- Start Streamlit with the same environment by running `python -m streamlit run streamlit_app.py` from the project root. The Windows VS Code launch option is **Student Performance Lab**.
- If the data or selected models change, rerun the affected notebooks, compare saved results with the app, then update the assistant's evidence, report, README, overview, and this handoff together. Keep the grade bands, metric precision, and evaluated sample sizes consistent.

## Submission progress

- [x] Data understanding, EDA, preprocessing, classification, regression, and clustering notebooks
- [x] Source-linked assistant, five insights, and prioritized future work
- [x] Local Streamlit app and labeled What-If comparison
- [x] Team guides, in-cell code comments, and final PDF report
- [x] Publish the organized GitHub repository with source, dependencies, and setup steps
- [x] Deploy the app and verify access without signing in. [Public Streamlit app](https://aie323-student-performance-cjqfbznshtm982rykmkrv4.streamlit.app/)
- [x] Prepare the presentation and record a 3–5 minute app demo
- [ ] Confirm field measurement dates and validate on a new cohort before real-world use
