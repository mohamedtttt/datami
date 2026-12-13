# app.py - Student performance predictor (Gradio)
# Needs model.joblib (made by the notebook) in the same folder.
# Run:  python app.py      (or in Colab:  demo.launch(share=True))

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
bundle = joblib.load(os.path.join(HERE, "model.joblib"))

clf = bundle["classifier"]          # predicts Low / Medium / High performance
reg = bundle["regressor"]           # predicts G3 (0-20)
COLS = bundle["columns"]            # raw columns, in the training order
typical = bundle["typical"]         # most common / median value of each column
top_features = bundle["top_features"]
abs_cap = bundle["absence_cap"]
km, km_scaler, km_cols, km_names = (bundle["kmeans"], bundle["km_scaler"],
                                    bundle["km_cols"], bundle["km_names"])
group_data = bundle["group_data"]   # the 649 students with their level and group
metrics = bundle["metrics"]

COLORS = {"Low": "#d1495b", "Medium": "#edae49", "High": "#2a9d8f"}
YN = ["yes", "no"]
JOBS = ["teacher", "health", "services", "at_home", "other"]

# name: (label, kind, options or (min, max), explanation, tab)
SPEC = {
    "G1": ("First period grade (G1)", "num", (0, 20), "0-20", "grades"),
    "G2": ("Second period grade (G2)", "num", (0, 20), "0-20", "grades"),
    "studytime": ("Weekly study time", "num", (1, 4), "1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h", "grades"),
    "absences": ("Number of absences", "num", (0, 93), "school absences", "grades"),
    "failures": ("Past class failures", "num", (0, 3), "0 to 3", "grades"),
    "schoolsup": ("Extra school support", "cat", YN, "", "grades"),
    "famsup": ("Family educational support", "cat", YN, "", "grades"),
    "paid": ("Paid extra classes", "cat", YN, "", "grades"),
    "higher": ("Wants higher education", "cat", YN, "", "grades"),
    "goout": ("Going out with friends", "num", (1, 5), "1 very low - 5 very high", "life"),
    "freetime": ("Free time after school", "num", (1, 5), "1 very low - 5 very high", "life"),
    "Dalc": ("Workday alcohol", "num", (1, 5), "1 very low - 5 very high", "life"),
    "Walc": ("Weekend alcohol", "num", (1, 5), "1 very low - 5 very high", "life"),
    "health": ("Health status", "num", (1, 5), "1 very bad - 5 very good", "life"),
    "famrel": ("Family relationship quality", "num", (1, 5), "1 bad - 5 excellent", "life"),
    "romantic": ("In a relationship", "cat", YN, "", "life"),
    "activities": ("Extra-curricular activities", "cat", YN, "", "life"),
    "internet": ("Internet at home", "cat", YN, "", "life"),
    "traveltime": ("Travel time to school", "num", (1, 4), "1: <15min, 2: 15-30, 3: 30-60, 4: >1h", "life"),
    "school": ("School", "cat", ["GP", "MS"], "", "background"),
    "sex": ("Sex", "cat", ["F", "M"], "", "background"),
    "age": ("Age", "num", (15, 22), "", "background"),
    "address": ("Home address", "cat", ["U", "R"], "U urban, R rural", "background"),
    "famsize": ("Family size", "cat", ["LE3", "GT3"], "LE3: 3 or less, GT3: more than 3", "background"),
    "Pstatus": ("Parents live", "cat", ["T", "A"], "T together, A apart", "background"),
    "Medu": ("Mother's education", "num", (0, 4), "0 none ... 4 higher education", "background"),
    "Fedu": ("Father's education", "num", (0, 4), "0 none ... 4 higher education", "background"),
    "Mjob": ("Mother's job", "cat", JOBS, "", "background"),
    "Fjob": ("Father's job", "cat", JOBS, "", "background"),
    "reason": ("Reason for choosing the school", "cat", ["course", "home", "reputation", "other"], "", "background"),
    "guardian": ("Guardian", "cat", ["mother", "father", "other"], "", "background"),
    "nursery": ("Attended nursery", "cat", YN, "", "background"),
}
assert set(SPEC) == set(COLS), "SPEC and the model columns are different"


def add_features(df):
    # same new columns as in the notebook
    df = df.copy()
    df["parent_edu"] = (df["Medu"] + df["Fedu"]) / 2
    df["alcohol_avg"] = (df["Dalc"] + df["Walc"]) / 2
    df["grade_avg"] = (df["G1"] + df["G2"]) / 2
    return df


def prepare(row):
    df = pd.DataFrame([row])[COLS]
    df["absences"] = df["absences"].clip(upper=abs_cap)
    return add_features(df)


def p_low(row_list):
    X = pd.concat([prepare(r) for r in row_list])
    return clf.predict_proba(X)[:, list(clf.classes_).index("Low")]


def explain(row):
    # what-if: put one answer back to the typical value and see how P(Low) moves
    base = p_low([row])[0]
    rows, names = [], []
    for c in top_features:
        if row[c] != typical[c]:
            r = dict(row)
            r[c] = typical[c]
            rows.append(r)
            names.append(f"{SPEC[c][0]} = {row[c]} (typical {typical[c]})")
    if not rows:
        return None
    effect = (base - p_low(rows)) * 100
    out = pd.Series(effect, index=names).sort_values(key=abs).tail(8)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(out.index, out.values, color=["#d1495b" if v > 0 else "#2a9d8f" for v in out.values])
    ax.axvline(0, color="grey", lw=1)
    ax.set_xlabel("change in chance of Low performance (percentage points)")
    ax.set_title("Factors that moved this prediction")
    fig.tight_layout()
    return fig


def predict(*values):
    row = dict(zip(COLS, values))
    # check the inputs
    for c in COLS:
        kind, opt = SPEC[c][1], SPEC[c][2]
        v = row[c]
        if v is None or v == "":
            raise gr.Error(f"Please fill in: {SPEC[c][0]}")
        if kind == "num":
            if not (opt[0] <= v <= opt[1]):
                raise gr.Error(f"{SPEC[c][0]} must be between {opt[0]} and {opt[1]}")
            row[c] = int(v)
        elif v not in opt:
            raise gr.Error(f"{SPEC[c][0]} must be one of {opt}")
    X = prepare(row)
    proba = dict(zip(clf.classes_, clf.predict_proba(X)[0]))
    level = max(proba, key=proba.get)
    grade = float(np.clip(reg.predict(X)[0], 0, 20))
    zrow = pd.DataFrame([[row[c] if c != "absences" else np.log1p(min(row[c], abs_cap)) for c in km_cols]],
                        columns=km_cols)
    z = km_scaler.transform(zrow)
    group = km_names[int(km.predict(z)[0])]
    if level == "Low":
        risk = "HIGH academic risk"
    elif level == "Medium":
        risk = "MEDIUM academic risk"
    else:
        risk = "LOW academic risk"
    text = (f"### Predicted level: {level} performance\n"
            f"**Academic risk:** {risk}\n\n"
            f"**Predicted final grade (G3):** {grade:.1f} / 20\n\n"
            f"**Behaviour group:** {group}\n\n"
            f"_This is only an estimate from 649 students in two Portuguese schools. "
            f"It is not a final judgment about the student._")
    return {k: float(v) for k, v in proba.items()}, text, explain(row)


def group_chart(by):
    t = pd.crosstab(group_data[by], group_data["level"], normalize="index")[["Low", "Medium", "High"]] * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    t.plot(kind="bar", stacked=True, ax=ax, color=[COLORS[c] for c in t.columns], rot=0)
    ax.set_ylabel("% of students")
    ax.set_title(f"Performance level by {by}")
    fig.tight_layout()
    return fig


def cluster_view():
    prof = group_data.groupby("group")[["studytime", "failures", "absences", "goout", "Walc", "G3"]].mean().round(2)
    prof["students"] = group_data["group"].value_counts()
    prof["% Low performance"] = (group_data.assign(l=group_data.level == "Low")
                                 .groupby("group")["l"].mean() * 100).round(1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(prof.index, prof["% Low performance"], color="#d1495b")
    ax.set_ylabel("% Low performance")
    ax.set_title("Share of Low performance in each behaviour group")
    fig.tight_layout()
    return prof.reset_index(), fig


with gr.Blocks(title="Student Performance Predictor") as demo:
    gr.Markdown("# Student Performance and Academic Risk Predictor\n"
                "Enter a student's data. The app predicts the performance level (Low / Medium / High), "
                "the final grade, the academic risk, and which factors affected the result.\n\n"
                "**Important:** the results are estimates, not definitive judgments about any student.")
    with gr.Tab("Predict a student"):
        inputs = {}
        tabs = [("Grades and study", "grades"), ("Social life and health", "life"), ("Background", "background")]
        for title, key in tabs:
            with gr.Accordion(title, open=(key == "grades")):
                with gr.Row():
                    for c, (label, kind, opt, info, tab) in SPEC.items():
                        if tab != key:
                            continue
                        if kind == "num":
                            inputs[c] = gr.Slider(opt[0], opt[1], value=typical[c], step=1, label=label, info=info)
                        else:
                            inputs[c] = gr.Dropdown(opt, value=typical[c], label=label)
        btn = gr.Button("Predict", variant="primary")
        with gr.Row():
            out_label = gr.Label(label="Probability of each level", num_top_classes=3)
            out_text = gr.Markdown()
        out_plot = gr.Plot(label="Why?")
        btn.click(predict, [inputs[c] for c in COLS], [out_label, out_text, out_plot])
    with gr.Tab("Student groups"):
        gr.Markdown("Groups found with K-Means using study time, failures, absences, going out and weekend alcohol "
                    "(grades were not used to make the groups).")
        table, fig = cluster_view()
        gr.Dataframe(table, label="Group profiles (averages)")
        gr.Plot(fig)
        by = gr.Dropdown(["failures", "studytime", "higher", "school", "goout", "Walc", "internet", "sex"],
                         value="failures", label="Compare performance levels by")
        chart = gr.Plot(group_chart("failures"))
        by.change(group_chart, by, chart)
    with gr.Tab("Model info"):
        gr.Markdown(metrics["text"])

if __name__ == "__main__":
    demo.launch()
