"""Local project Q&A over verified results from the student performance notebooks."""

from argparse import ArgumentParser
from dataclasses import dataclass
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_UNDERSTANDING = "01-data-understanding.ipynb"
EDA = "02-exploratory-data-analysis.ipynb"
PREPROCESSING = "03-preprocessing-and-feature-engineering.ipynb"
CLASSIFICATION = "04-classification-models.ipynb"
REGRESSION = "05-regression-models.ipynb"
CLUSTERING = "06-student-behavior-clustering.ipynb"


@dataclass(frozen=True)
class ProjectNote:
    key: str
    title: str
    search_text: str
    evidence: str
    sources: tuple[tuple[str, str], ...]
    action: str = ""

    def markdown(self):
        """Format the evidence, optional action, and links for a notebook or app."""
        parts = [f"**{self.title}**", self.evidence]
        if self.action:
            parts.append(f"**Action.** {self.action}")
        links = ", ".join(f"[{label}]({path})" for label, path in self.sources)
        parts.append(f"**Project sources.** {links}")
        return "\n\n".join(parts)


INSIGHTS = (
    ProjectNote(
        key="high-risk-recall",
        title="Measure whether alerts catch students below the pass mark",
        search_text="high risk recall alert flagged missed detection catch false negative precision confusion matrix",
        evidence=(
            "The selected logistic regression model flagged 1 of 20 actual high-risk cases on "
            "the 130-record holdout. It predicted high risk four times, so high-risk precision "
            "was 25% and recall was 5%. It missed 19 cases."
        ),
        sources=(("Classification test results and confusion matrix", CLASSIFICATION),),
        action=(
            "Set a recall target and a minimum acceptable precision with the team. Choose any "
            "alert threshold using out-of-fold training predictions, then verify both measures "
            "on a fresh cohort before using alerts to prioritize support."
        ),
    ),
    ProjectNote(
        key="past-failures",
        title="Review prior course difficulties during intake",
        search_text="prior past previous class failures failure history repeats academic records intake outreach",
        evidence=(
            "A final grade below 10 occurred in 51 of 549 records with past-failure code 0 "
            "(9.3%) and 32 of 70 records with code 1 (45.7%). Codes 2 and 3 had only 16 and 14 "
            "records, so their rates have greater uncertainty."
        ),
        sources=(("EDA chart on past failure codes", EDA),),
        action=(
            "Review documented prior course difficulties during a supportive intake conversation. "
            "Use the student's current circumstances to decide whether to offer tutoring."
        ),
    ),
    ProjectNote(
        key="home-area",
        title="Audit support access and model errors by home area",
        search_text="rural urban home area address school demographic disparity fairness subgroup accessibility access",
        evidence=(
            "44 of 197 rural records (22.3%) and 56 of 452 urban records (12.4%) were below the "
            "pass mark. Home area is an audit field. School composition and other differences "
            "may contribute to the observed gap."
        ),
        sources=(("EDA chart on home area", EDA), ("Classification error audit", CLASSIFICATION)),
        action=(
            "Compare access to academic support and check missed-alert rates by home area and "
            "school. Report each denominator and use a larger cohort for subgroup comparisons."
        ),
    ),
    ProjectNote(
        key="grade-error",
        title="Report grade-estimate error for the lowest grade band",
        search_text="ridge regression numerical grade score prediction mae rmse r2 median baseline overpredict error bias lowest below grade",
        evidence=(
            "Held-out mean absolute error was 2.29 grade points for ridge regression and 2.36 "
            "for the training-median baseline. For the 20 records with actual grades below 10, "
            "ridge overpredicted by 5.28 points on average."
        ),
        sources=(("Regression metrics and errors by actual grade band", REGRESSION),),
        action=(
            "Include below-pass error and signed bias alongside overall MAE in the report. "
            "Validate prediction intervals on new data before displaying a grade estimate "
            "as early-support information."
        ),
    ),
    ProjectNote(
        key="behavior-groups",
        title="Use behavior groups to plan cohort-level exploration",
        search_text="clustering clusters cluster kmeans k-means behavior groups silhouette ari pca group sizes patterns alcohol social attendance",
        evidence=(
            "K-means produced two groups of 455 and 194 students. The silhouette was 0.221. "
            "After memberships were fixed, the below-pass shares were 12.09% and 23.20%. "
            "The group profiles differed most on reported weekday and weekend alcohol codes."
        ),
        sources=(("Clustering profiles, PCA chart, and grade context", CLUSTERING),),
        action=(
            "Use the profiles to frame a cohort-level discussion about voluntary study and "
            "support options. Check whether similar groups recur in another cohort before "
            "planning services around them."
        ),
    ),
)


NOTES = (
    ProjectNote(
        key="dataset",
        title="The Portuguese-course dataset",
        search_text="dataset data source uci student performance csv sample rows columns fields dataset license portuguese g3 target DOI",
        evidence=(
            "The Portuguese-course CSV has 649 records and 33 columns from two secondary schools. "
            "G3 is the final Portuguese grade on a 0–20 scale. The data are from the UCI Student "
            "Performance dataset, DOI 10.24432/C5TG7T, licensed CC BY 4.0."
        ),
        sources=(("Data understanding and column dictionary", DATA_UNDERSTANDING),),
    ),
    ProjectNote(
        key="grade-bands",
        title="How the three risk categories are defined",
        search_text="grade bands risk categories labels boundaries cutoffs passing threshold high risk near threshold lower risk counts",
        evidence=(
            "Final grades of 0–9 map to High risk (100 records), 10–11 to Near pass threshold "
            "(201), and 12–20 to Lower risk (348). The original study's pass mark and lowest "
            "passing band informed the thresholds."
        ),
        sources=(("EDA risk-band definitions and counts", EDA),),
    ),
    ProjectNote(
        key="leakage",
        title="Prediction timing and leakage controls",
        search_text="prevent leakage preprocessing cutoff early warning timing future information g1 g2 absences train test split folds intake",
        evidence=(
            "The prototype estimates risk before the first-period grade is available. It uses "
            "seven intake candidates and excludes G1, G2, the final grade G3, and the recorded "
            "absence total. The shared split has 519 training and 130 test records. Preprocessing "
            "and optional feature selection are fitted inside the training folds."
        ),
        sources=(("Preprocessing and prediction cutoff", PREPROCESSING), ("Classification training diagram", CLASSIFICATION)),
    ),
    ProjectNote(
        key="classifier-comparison",
        title="Why logistic regression was selected",
        search_text="classification model won best classifier model selected comparison logistic regression decision tree random forest macro f1 accuracy cross-validation",
        evidence=(
            "Logistic regression led the training cross-validation comparison with macro F1 "
            "of 0.505, close to the random forest at 0.504. Its held-out macro F1 was 0.333 "
            "versus 0.233 for the majority-class baseline. Both had 53.8% accuracy."
        ),
        sources=(("Classification model comparison and held-out results", CLASSIFICATION),),
    ),
    ProjectNote(
        key="project-status",
        title="Project setup and delivery status",
        search_text="project status progress what remains run notebooks setup installation python dependencies readme documentation deployment public app github report demo",
        evidence=(
            "The local notebooks cover data understanding, EDA, preprocessing, classification, "
            "regression, clustering, and project insights. Follow the README to run the notebooks "
            "and local app. The report is available. The public app URL, GitHub repository, presentation, and recorded demo are pending."
        ),
        sources=(("Project README and notebook map", "README.md"),),
    ),
    ProjectNote(
        key="limitations",
        title="Limits of the project evidence",
        search_text="limitations caveats future work validity generalization cohort validation sample measurement assumptions cutoff external schools",
        evidence=(
            "The historical sample comes from two schools. The CSV lacks a verified intake "
            "timestamp for every candidate field. The test set has 20 below-pass cases, and "
            "the clustering is descriptive. A later cohort with timestamped intake features "
            "would support a stronger validation."
        ),
        sources=(("Limitations and prioritized improvements", "07-ai-assistant-and-insights.ipynb"),),
    ),
    *INSIGHTS,
)

EXAMPLE_QUESTIONS = (
    "Where does the dataset come from?",
    "Why are G1 and G2 excluded to prevent leakage?",
    "How many high-risk cases did the classifier catch?",
    "What was the numerical grade regression error?",
    "How many behavior clusters were selected?",
)
FALLBACK = (
    "I don’t have a verified project note for that question. Try asking about the dataset, "
    "risk bands, preprocessing, classifier errors, grade predictions, or behavior groups."
)
MIN_SIMILARITY = 0.20
INDIVIDUAL_REQUEST = re.compile(r"\b(?:my (?:son|daughter|child|student)|this student|a student with)\b", re.IGNORECASE)
INDIVIDUAL_RESPONSE = (
    "This assistant summarizes cohort results. Ask about the regression or classification "
    "evaluation for evidence on grade or risk estimates."
)


class ProjectAssistant:
    """Match a question to a curated project note using TF-IDF and cosine similarity."""

    def __init__(self):
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        documents = [f"{note.title} {note.search_text}" for note in NOTES]
        self._index = self._vectorizer.fit_transform(documents)

    def find(self, question: str):
        """Return the closest supported note or None when the question has little overlap."""
        if not question.strip():
            return None
        encoded = self._vectorizer.transform([question])
        scores = cosine_similarity(encoded, self._index)[0]
        match = int(scores.argmax())
        if scores[match] < MIN_SIMILARITY:
            return None
        return NOTES[match]

    def answer(self, question: str):
        if INDIVIDUAL_REQUEST.search(question):
            return INDIVIDUAL_RESPONSE
        note = self.find(question)
        return note.markdown() if note else FALLBACK


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*", help="A question about the project evidence")
    args = parser.parse_args()
    if not args.question:
        parser.print_help()
        print("\nExample questions:")
        for question in EXAMPLE_QUESTIONS:
            print(f"- {question}")
        return
    print(ProjectAssistant().answer(" ".join(args.question)))


if __name__ == "__main__":
    main()
