# Student Academic Performance and Risk Analysis

AIE323 Data Mining · Project 3

This project explores how early-year information might help estimate final Portuguese grades and identify students who could benefit from support. It compares academic-risk classifiers and numerical grade regressors, explores behavior groups in a historical cohort, and demonstrates the results in Streamlit.

Start with [the project overview](PROJECT_OVERVIEW.ipynb), use the [final report](Student_Academic_Performance_Final_Report.pdf) for the methodology and results, or share [AGENTS.md](AGENTS.md) with a coding assistant for the project handoff.

## Dataset and outcomes

The unmodified `student-por.csv` contains 649 records and 33 columns from two Portuguese secondary schools. The outcome is `G3`, the final Portuguese grade on a 0–20 scale. The three risk bands follow the original study's pass mark and lowest passing band.

| Risk band | Observed final grade | Records |
| --- | --- | ---: |
| High risk | 0–9 | 100 |
| Near pass threshold | 10–11 | 201 |
| Lower risk | 12–20 | 348 |

The supervised models use seven intake candidates and a shared split of 519 training and 130 test records. First- and second-period grades, total absences, and fields with unclear timing are excluded from the supervised inputs. The clustering notebook uses behavior fields, including total absences, for historical cohort analysis.

Cortez, P. (2008). *Student Performance* [Dataset], UCI Machine Learning Repository. [Dataset documentation](https://archive.ics.uci.edu/dataset/320/student%2Bperformance) · [DOI 10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The app downloads the CSV from UCI at first launch. Before running the notebooks, run `python fetch_dataset.py` in the project environment. Run notebook cells to regenerate their outputs.

## Run the notebooks

Open the project folder in VS Code with the Python and Jupyter extensions. From PowerShell in the project folder, set up the tested Python 3.14 environment.

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux with Python 3.14 installed, use the following commands from a terminal.

```bash
python3.14 -m venv .venv314
./.venv314/bin/python -m pip install -r requirements.txt
```

Select the `.venv314` interpreter as the Jupyter kernel. Keep the CSV and helper modules next to the notebooks. Open each numbered notebook and choose **Run All**. The cells include comments explaining the logic, and the Markdown describes how to interpret the outputs. The first notebook also contains a pandas installation cell. The setup above installs the pinned pandas version before that cell runs.

| Notebook | What to follow |
| --- | --- |
| [01 Data Understanding](01-data-understanding.ipynb) | Read the source file, understand all 33 columns, identify `G3`, and review data quality |
| [02 Exploratory Data Analysis](02-exploratory-data-analysis.ipynb) | Read the ten charts and the reasoning behind the grade bands |
| [03 Preprocessing and Feature Engineering](03-preprocessing-and-feature-engineering.ipynb) | Reproduce the shared split, prepare the inputs, and verify the leakage checks |
| [04 Classification Models](04-classification-models.ipynb) | Compare four approaches including the baseline, tune the classifiers, and inspect errors with three diagrams |
| [05 Regression Models](05-regression-models.ipynb) | Compare the median baseline, ridge regression, and random forest, then inspect error by grade band |
| [06 Student Behavior Clustering](06-student-behavior-clustering.ipynb) | Choose a K-means solution and interpret the behavior profiles and PCA view |
| [07 Project Assistant and Insights](07-ai-assistant-and-insights.ipynb) | Ask questions of the local assistant and review five findings, limitations, and three improvements |

## Run the Streamlit app

On Windows, run the command below from the project folder. You can also select **Student Performance Lab** in VS Code's **Run and Debug** panel and press **F5**.

```powershell
.\.venv314\Scripts\python.exe -m streamlit run .\streamlit_app.py
```

On macOS or Linux, run `./.venv314/bin/python -m streamlit run streamlit_app.py`. Open the **Local URL** printed in the terminal, usually [http://localhost:8501](http://localhost:8501).

- **Prediction** accepts a hypothetical intake profile and shows a numerical grade estimate, the most likely risk band, and all three band probabilities.
- **What-If Analysis** compares the last submitted profile with a one-field change. Use the labeled **Baseline** and **Scenario** columns to compare probabilities for the same grade band. The grade estimate comes from a separate model. Differences describe the model's sensitivity to a changed input.
- **Behavior Groups** shows group sizes, grade summaries, and differences in behavior profiles across the historical cohort.
- **Project Assistant** searches reviewed project evidence and points to the supporting notebook. In Notebook 07, edit the `question` string and rerun the question cell to try it outside the app.

`streamlit_app.py` displays the interface. `app_models.py` fits the selected settings and calculates cohort summaries. `student_preprocessing.py` holds the shared split and transformations. `project_assistant.py` stores the reviewed notes and implements local text search. The app caches the fitted models after startup.

## Key results

| Task | Result |
| --- | --- |
| Classification | Logistic regression led training validation with macro F1 of 0.505. Holdout macro F1 was 0.333 versus 0.233 for the majority baseline. It caught 1 of 20 actual high-risk cases. |
| Regression | Ridge averaged 2.29 grade points of absolute error on the holdout versus 2.36 for the training-median baseline. It overpredicted grades below 10 by 5.28 points on average. |
| Clustering | The two-group solution covers 455 and 194 records with a silhouette of 0.221. Grade comparisons summarize the groups after fitting. |

These estimates come from a historical two-school sample. Use hypothetical inputs for demonstrations. The model needs prospective validation before it can inform individual support decisions.

## Submission status

The notebooks, final PDF report, and local app are available here. The [captioned app demo](Student-Performance-Demo.mp4) and presentation are ready. [Open the public Streamlit app](https://aie323-student-performance-cjqfbznshtm982rykmkrv4.streamlit.app/). For a Streamlit Community Cloud deployment, use the published repository, choose `streamlit_app.py` as the entry point, and preserve the tested Python and dependency settings. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
