"""Student Performance Lab, a Streamlit application for the AIE323 project."""

from html import escape
from pathlib import Path
import re

# pyrefly: ignore[missing-import]
import altair as alt
import pandas as pd
# pyright: ignore[reportMissingImports]
import streamlit as st

from app_models import (
    DEFAULT_PROFILE,
    INTAKE_FIELDS,
    AppModels,
    Estimate,
    load_app_models,
)
from fetch_dataset import get_dataset
from project_assistant import EXAMPLE_QUESTIONS, ProjectAssistant
from student_preprocessing import RISK_BINS, RISK_LABELS


PROJECT_DIR = Path(__file__).resolve().parent
RISK_COLORS = ["#a1433e", "#a56822", "#14796e"]
SCENARIO_COLORS = ["#365877", "#087f73"]
RISK_BANDS = {
    label: f"{lower + 1}–{upper}"
    for label, lower, upper in zip(RISK_LABELS, RISK_BINS[:-1], RISK_BINS[1:], strict=True)
}

PAGE_STYLE = """
<style>
.block-container {max-width: 82rem; padding-top: 2.5rem; padding-bottom: 3.5rem;}
.lab-hero {
    position: relative; overflow: hidden; display: flex; justify-content: space-between;
    align-items: center; gap: 1.5rem; padding: 2.25rem 2.6rem; border-radius: 1.5rem;
    background: radial-gradient(ellipse at 92% 18%, #257265 0%, transparent 54%),
                linear-gradient(120deg, #102e2b 0%, #164b43 100%);
    color: white; margin-bottom: .75rem;
}
.lab-hero::after {
    content: ""; position: absolute; right: -5rem; bottom: -11rem;
    width: 25rem; height: 25rem; border-radius: 50%; pointer-events: none;
    border: 1px solid rgba(235,255,248,.18);
    box-shadow: 0 0 0 2.25rem rgba(235,255,248,.03), 0 0 0 4.5rem rgba(235,255,248,.035);
}
.lab-hero h1 {color: white; margin: 0 0 .7rem; padding: 0; font-size: clamp(2rem, 4.3vw, 3rem);
    font-weight: 730; letter-spacing: -.045em; line-height: 1.08;}
.lab-hero p {color: #d9eee8; margin: 0; max-width: 34rem; font-size: 1rem; line-height: 1.55;}
.lab-sample {position: relative; z-index: 1; flex: 0 0 auto; min-width: 10.4rem;
    padding: .85rem 1.15rem; border: 1px solid rgba(231,255,246,.24); border-radius: 1rem;
    background: rgba(232,250,245,.085);}
.lab-sample strong {display: block; font-size: 1.95rem; color: white; line-height: 1.2;}
.lab-sample span {display: block; font-size: .875rem; color: #d9eee8; margin-top: .24rem;}
[data-testid="stTab"] {font-size: 1rem; font-weight: 650; padding: .72rem .35rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 1rem; background: white;}
.lab-result {display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: .3rem 0 .5rem;}
.lab-value {padding: .9rem 1rem; background: #eaf4ef; border: 1px solid #d3e5dc; border-radius: .8rem;}
.lab-value span {display: block; color: #36534d; font-size: .875rem; margin-bottom: .25rem;}
.lab-value strong {display: block; color: #142e2a; font-size: 1.5rem; line-height: 1.18;}
.lab-risk-table {width: 100%; table-layout: fixed; border-collapse: collapse; margin: .35rem 0 .75rem;}
.lab-risk-table th, .lab-risk-table td {padding: .62rem .45rem; text-align: left; vertical-align: middle;}
.lab-risk-table thead th {font-size: .875rem; color: #36534d; border-bottom: 2px solid #d5e3dd;}
.lab-risk-table thead th:first-child {width: 41%;}
.lab-risk-table tbody th, .lab-risk-table tbody td {border-bottom: 1px solid #e2ebe6;}
.lab-risk-table tbody th {font-size: .96rem; font-weight: 700; line-height: 1.25; overflow-wrap: anywhere;}
.lab-risk-range {display: block; margin-top: .19rem; font-size: .875rem; font-weight: 400; color: #36534d;}
.lab-risk-percent {display: block; color: #142e2a; font-size: 1rem; font-variant-numeric: tabular-nums;}
.lab-risk-track {display: block; margin-top: .31rem; height: .38rem; background: #e0ebe5;
    border-radius: .35rem; overflow: hidden;}
.lab-risk-track span {display: block; height: 100%; border-radius: inherit;}
@media (max-width: 700px) {
    .block-container {padding: 1.6rem 1rem 2rem;}
    .lab-hero {align-items: flex-start; flex-direction: column; padding: 1.45rem;}
    .lab-sample {padding: .6rem .85rem;}
    .lab-value strong {font-size: 1.18rem;}
}
</style>
"""


@st.cache_resource(show_spinner="Preparing the project models")
def get_models(csv_path: str, modified_at: int) -> AppModels:
    # The modification time makes the cached result depend on the dataset version.
    return load_app_models(csv_path)


@st.cache_resource
def get_assistant() -> ProjectAssistant:
    return ProjectAssistant()


def intake_input(field: str, current, key: str):
    label, options = INTAKE_FIELDS[field]
    return st.selectbox(
        label, options=list(options), index=list(options).index(current),
        format_func=options.__getitem__, key=key,
    )


def assessment_card(estimate: Estimate):
    safe_label = escape(estimate.risk)
    st.html(
        f'<div class="lab-result"><div class="lab-value"><span>Estimated final grade</span>'
        f'<strong>{estimate.grade:.1f} / 20</strong></div>'
        f'<div class="lab-value"><span>Risk category</span><strong>{safe_label}</strong></div></div>'
    )


def probability_chart(estimate: Estimate):
    data = pd.DataFrame({"Risk": RISK_LABELS, "Probability": list(estimate.probabilities.values())})
    base = alt.Chart(data).encode(
        y=alt.Y("Risk:N", title=None, sort=RISK_LABELS, axis=alt.Axis(labelLimit=155, labelPadding=8)),
        x=alt.X("Probability:Q", title=None, scale=alt.Scale(domain=[0, 1.13]),
                axis=alt.Axis(format="%", values=[0, .25, .50, .75, 1])),
        tooltip=[alt.Tooltip("Risk:N"), alt.Tooltip("Probability:Q", format=".1%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=19).encode(
        color=alt.Color("Risk:N", scale=alt.Scale(domain=RISK_LABELS, range=RISK_COLORS), legend=None)
    )
    labels = base.mark_text(align="left", dx=6, color="#203b37", fontSize=12).encode(
        text=alt.Text("Probability:Q", format=".1%")
    )
    st.altair_chart((bars + labels).properties(height=150), width="stretch")


def show_prediction(models: AppModels):
    current = st.session_state.setdefault("baseline_profile", DEFAULT_PROFILE.copy())
    inputs, output = st.columns([1.1, 1.0], gap="large")
    with inputs:
        with st.container(border=True):
            st.subheader("Student profile")
            st.caption("Use a hypothetical profile. Enter only information available at intake.")
            with st.form("prediction_form", border=False):
                columns = st.columns(2)
                updated = {}
                for index, field in enumerate(INTAKE_FIELDS):
                    with columns[index % len(columns)]:
                        updated[field] = intake_input(field, current[field], f"predict_{field}")
                submitted = st.form_submit_button("Estimate grade and risk", type="primary")
    if submitted:
        try:
            models.predict(updated)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["baseline_profile"] = updated
            current = updated

    with output:
        with st.container(border=True):
            st.subheader("Model estimates")
            st.caption("Based on the last submitted profile. A sample profile is loaded at startup.")
            estimate = models.predict(current)
            assessment_card(estimate)
            st.markdown("**Risk probabilities**")
            probability_chart(estimate)
            st.caption("Risk scores are uncalibrated estimates. Grade and risk come from separate models.")
    evaluation = models.evaluation
    with st.expander("What did these models achieve on the test set?"):
        st.write(
            f"On {evaluation.test_records} held-out records, the classifier reached "
            f"{evaluation.macro_f1:.3f} macro F1 and caught only "
            f"{evaluation.high_risk_caught} of {evaluation.high_risk_total} high-risk cases. "
            f"The grade model averaged {evaluation.grade_mae:.2f} grade points of absolute error."
        )
        st.write("This is a classroom prototype. Individual support decisions require independent evidence.")


def scenario_risk_table(baseline: Estimate, scenario: Estimate):
    """Compare both profiles using grade bands and visible probability labels."""
    rows = []
    for risk, accent in zip(RISK_LABELS, RISK_COLORS, strict=True):
        cells = []
        for estimate, color in zip((baseline, scenario), SCENARIO_COLORS, strict=True):
            probability = estimate.probabilities[risk]
            cells.append(
                f'<td><strong class="lab-risk-percent">{probability:.1%}</strong>'
                f'<span class="lab-risk-track" aria-hidden="true">'
                f'<span style="width: {probability:.2%}; background: {color}"></span></span></td>'
            )
        rows.append(
            f'<tr><th scope="row"><span style="color: {accent}">{escape(risk)}</span>'
            f'<span class="lab-risk-range">{RISK_BANDS[risk]} out of 20</span></th>'
            + "".join(cells) + "</tr>"
        )
    st.html(
        '<table class="lab-risk-table" aria-label="Probability by final grade band">'
        '<thead><tr><th scope="col">Final grade band</th><th scope="col">Baseline</th>'
        '<th scope="col">Scenario</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
    )


def show_what_if(models: AppModels):
    current = st.session_state["baseline_profile"]
    st.subheader("Compare a one-field change")
    st.caption("The baseline is the last submitted Prediction profile. Try a replacement for one intake field.")
    control, results = st.columns([0.78, 1.22], gap="large")
    with control:
        with st.container(border=True):
            field = st.selectbox(
                "Field to change", options=list(INTAKE_FIELDS), index=list(INTAKE_FIELDS).index("traveltime"),
                format_func=lambda value: INTAKE_FIELDS[value][0], key="scenario_field",
            )
            label, options = INTAKE_FIELDS[field]
            alternative = next(value for value in options if value != current[field])
            st.caption(f"Baseline value: {options[current[field]]}")
            changed_value = st.selectbox(
                "Scenario value", options=list(options), index=list(options).index(alternative),
                format_func=options.__getitem__, key=f"scenario_value_{field}",
            )
            st.caption("Read the difference as a change in the model estimate. Actual effects require evidence from real interventions.")
    initial = models.predict(current)
    scenario = models.predict({**current, field: changed_value})
    risk_change = (scenario.probabilities[RISK_LABELS[0]] - initial.probabilities[RISK_LABELS[0]]) * 100
    grade_change = scenario.grade - initial.grade
    with results:
        with st.container(border=True):
            st.markdown(f"**{label}** · {options[current[field]]} → {options[changed_value]}")
            before, after = st.columns(2)
            with before:
                st.metric("Baseline grade", f"{initial.grade:.1f} / 20")
                st.caption(f"Most likely band · {initial.risk} ({RISK_BANDS[initial.risk]} / 20)")
            with after:
                st.metric("Scenario grade", f"{scenario.grade:.1f} / 20",
                          delta=f"{grade_change:+.2f} grade points", delta_color="off")
                st.caption(f"Most likely band · {scenario.risk} ({RISK_BANDS[scenario.risk]} / 20)")
            st.markdown("**Probability by final grade band**")
            st.caption("Each percentage estimates the chance of a final grade in that band. "
                       "The highest percentage determines the risk label. The grade estimate uses a separate model.")
            scenario_risk_table(initial, scenario)
            st.write(f"Change in the chance of scoring below 10 · **{risk_change:+.1f} percentage points**")


def show_behavior(models: AppModels):
    st.subheader("Behavior groups")
    st.caption("The groups were formed from seven behavior fields. Final grades were added afterward for context.")
    group_summary = models.group_summary
    selection = st.selectbox("Show group", ["All groups", *group_summary.index], key="behavior_group")
    visible = group_summary if selection == "All groups" else group_summary.loc[[selection]]
    count = int(visible["Students"].sum())
    average = (visible["Mean_grade"] * visible["Students"]).sum() / count
    below_share = visible["Below_pass"].sum() / count

    columns = st.columns(3)
    columns[0].metric("Students", f"{count:,}")
    columns[1].metric("Mean observed grade", f"{average:.2f} / 20")
    columns[2].metric("Observed grades below 10", f"{below_share:.1%}")
    bars_column, profile_column = st.columns([0.83, 1.17], gap="large")
    with bars_column:
        with st.container(border=True):
            st.markdown("**Share below the pass mark**")
            share_limit = max(.32, min(1.0, 1.2 * group_summary["Below_pass_share"].max()))
            bars = alt.Chart(visible.reset_index()).mark_bar(cornerRadiusEnd=4, color="#167a70", height=25).encode(
                y=alt.Y("Group:N", title=None, sort=list(visible.index)),
                x=alt.X("Below_pass_share:Q", title="Share of group", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, share_limit])),
                tooltip=["Group:N", "Students:Q", alt.Tooltip("Below_pass_share:Q", title="Below pass", format=".1%")],
            ).properties(height=145)
            st.altair_chart(bars, width="stretch")
    with profile_column:
        with st.container(border=True):
            st.markdown("**Behavior profile relative to the cohort**")
            profile = models.behavior_profiles.loc[visible.index]
            long = profile.reset_index().melt(id_vars="Group", var_name="Behavior", value_name="Deviation")
            extent = max(1.0, models.behavior_profiles.abs().max().max())
            heat = alt.Chart(long).mark_rect().encode(
                y=alt.Y("Group:N", title=None, sort=list(visible.index)),
                x=alt.X("Behavior:N", title=None, sort=list(profile.columns),
                        axis=alt.Axis(labelAngle=-25, labelLimit=125)),
                color=alt.Color("Deviation:Q", title="Standard deviations",
                                scale=alt.Scale(domain=[-extent, 0, extent],
                                                range=["#3b648d", "#f5f8f5", "#b25927"]),
                                legend=alt.Legend(orient="top")),
                tooltip=["Group:N", "Behavior:N", alt.Tooltip("Deviation:Q", format="+.2f")],
            ).properties(height=145)
            st.altair_chart(heat, width="stretch")
    st.caption("These group averages describe the historical cohort. Causal questions require a separate study.")


def show_assistant():
    st.subheader("Project assistant")
    st.caption("Ask about the dataset, models, results, or limitations. Answers come from reviewed project notes.")
    assistant = get_assistant()
    with st.form("assistant_form", border=True):
        question = st.text_input("Question", placeholder=EXAMPLE_QUESTIONS[2], max_chars=280,
                                 key="assistant_question")
        asked = st.form_submit_button("Ask the project assistant", type="primary")
    if asked:
        if question.strip():
            st.session_state["assistant_answer"] = assistant.answer(question)
        else:
            st.session_state.pop("assistant_answer", None)
            st.info("Enter a question about the project.")
    if answer := st.session_state.get("assistant_answer"):
        # Notebook paths identify evidence in the repository, where the links can be opened.
        readable = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (`\2`)", answer)
        with st.container(border=True):
            st.markdown(readable)


def main():
    st.set_page_config(page_title="Student Performance Lab", layout="wide")
    st.html(PAGE_STYLE)
    try:
        dataset = get_dataset()
        models = get_models(str(dataset), dataset.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        st.error("The app could not load the project dataset. Check that the original student-por.csv is beside the app.")
        st.stop()

    count = int(models.group_summary["Students"].sum())
    st.html(
        '<header class="lab-hero"><div><h1>Student Performance Lab</h1>'
        '<p>Explore early grade and risk estimates for the Portuguese course, compare hypothetical profiles, '
        'and examine patterns across the historical cohort.</p></div>'
        f'<div class="lab-sample"><strong>{count:,}</strong><span>Student records</span></div></header>'
    )
    prediction, scenarios, behavior, assistant = st.tabs(
        ["Prediction", "What-If Analysis", "Behavior Groups", "Project Assistant"]
    )
    with prediction:
        show_prediction(models)
    with scenarios:
        show_what_if(models)
    with behavior:
        show_behavior(models)
    with assistant:
        show_assistant()
    st.caption(
        "Classroom project · [UCI Student Performance dataset]"
        "(https://archive.ics.uci.edu/dataset/320/student%2Bperformance) · CC BY 4.0"
    )


if __name__ == "__main__":
    main()
