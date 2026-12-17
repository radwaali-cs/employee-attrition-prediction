import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from src.predict import bundle, predict

st.set_page_config(page_title="Attrition Analytics", layout="wide")
st.title("Employee Attrition Analytics")
st.caption("IBM HR Analytics sample data (fictional employees). For learning and portfolio use.")


@st.cache_data
def data():
    return pd.read_csv("data/hr_clean.csv")


df = data()
df["Left"] = (df["Attrition"] == "Yes").astype(int)
with st.sidebar:
    st.header("Filters")
    dept = st.multiselect("Department", sorted(df.Department.unique()), default=sorted(df.Department.unique()))
    ot = st.multiselect("Overtime", ["Yes", "No"], default=["Yes", "No"])
f = df[df.Department.isin(dept) & df.OverTime.isin(ot)]
if f.empty:
    st.warning("No employees match these filters.")
    st.stop()

overview, segments, watchlist, scoring = st.tabs(["Overview", "Segments", "Risk watchlist", "What-if scoring"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Employees", len(f))
    b.metric("Attrition rate", f"{f.Left.mean():.1%}")
    c.metric("Median monthly income", f"{f.MonthlyIncome.median():,.0f}")
    d.metric("Median tenure (yrs)", f"{f.YearsAtCompany.median():.0f}")
    left, right = st.columns(2)
    by = left.selectbox("Attrition rate by", ["JobRole", "Department", "OverTime", "BusinessTravel", "TenureGroup", "MaritalStatus"])
    rate = f.groupby(by).Left.agg(["mean", "size"]).reset_index().sort_values("mean")
    left.plotly_chart(px.bar(rate, x="mean", y=by, hover_data=["size"], labels={"mean": "Attrition rate"}), width="stretch")
    right.plotly_chart(px.histogram(f, x="YearsAtCompany", color="Attrition", barmode="overlay", opacity=0.7,
                                    title="Tenure of leavers vs stayers"), width="stretch")

with segments:
    x = st.selectbox("Compare (numeric)", ["MonthlyIncome", "Age", "DistanceFromHome", "YearsSinceLastPromotion", "TotalWorkingYears"])
    st.plotly_chart(px.box(f, x="JobRole", y=x, color="Attrition"), width="stretch")
    st.plotly_chart(px.density_heatmap(f, x="JobRole", y="OverTime", z="Left", histfunc="avg", text_auto=".0%",
                                       color_continuous_scale="Reds", title="Attrition rate: overtime x role"),
                    width="stretch")

with watchlist:
    st.write("Highest-risk employees among the 294 **held-out** employees the model never trained on.")
    X = df.drop(columns=["Attrition", "Left"])
    _, Xte, _, _ = train_test_split(X, df["Left"], test_size=0.2, stratify=df["Left"], random_state=42)
    risk = pd.Series(bundle["model"].predict_proba(Xte[bundle["columns"]])[:, 1], index=Xte.index, name="Risk score")
    top = Xte.join(risk).join(df[["Attrition"]]).sort_values("Risk score", ascending=False).head(15)
    st.dataframe(top[["Risk score", "JobRole", "Department", "OverTime", "BusinessTravel",
                      "YearsAtCompany", "YearsSinceLastPromotion", "MonthlyIncome", "Attrition"]], width="stretch")
    st.caption("Use scores to start retention conversations, never to act against an employee. "
               "The Attrition column is shown only to check the model; it would be unknown in real use.")

with scoring:
    record = dict(bundle["example"])
    cols = st.columns(3)
    for i, c in enumerate(["Age", "MonthlyIncome", "YearsAtCompany", "YearsSinceLastPromotion", "DistanceFromHome", "JobLevel"]):
        record[c] = cols[i % 3].slider(c, int(df[c].min()), int(df[c].max()), int(record[c]))
    for i, c in enumerate(["OverTime", "BusinessTravel", "JobRole"]):
        options = sorted(df[c].unique())
        record[c] = cols[i].selectbox(c, options, index=options.index(record[c]))
    st.caption("Other fields use a sample employee's values.")
    result = predict(record)
    st.metric("Risk score (not a calibrated probability)", f"{result['risk_score']:.2f}")
    st.error("High risk") if result["high_risk"] else st.success("Lower risk")
