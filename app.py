"""
Job Market Intelligence and Skill Gap Analyzer - Streamlit app.

Run:  streamlit run app.py
(First run `python -m src.pipeline` so data/processed/ exists.)
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import analysis as an
from src.clean import LEVEL_ORDER

ROOT = Path(__file__).resolve().parent
CLEAN_CSV = ROOT / "data" / "processed" / "job_postings_clean.csv"
META_JSON = ROOT / "data" / "processed" / "meta.json"

st.set_page_config(page_title="Job Market Intelligence", page_icon="📊", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(CLEAN_CSV)
    meta = json.loads(META_JSON.read_text()) if META_JSON.exists() else {"source": "unknown", "synthetic": False}
    return df, meta


if not CLEAN_CSV.exists():
    st.error("Processed data not found. Run `python -m src.pipeline` first, then reload this page.")
    st.stop()

df, meta = load_data()

st.title("📊 Job Market Intelligence and Skill Gap Analyzer")
st.caption("Find out which skills employers ask for, and which ones you still need.")
if meta.get("synthetic"):
    st.warning("Demo mode: this dashboard is running on **synthetic sample data**, not real job-market "
               "statistics. See the README to load a real dataset.")

page = st.sidebar.radio(
    "Go to",
    ["Overview", "Skills in demand", "Salary", "Locations", "Experience levels", "Skill gap analyzer"],
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Data source: {meta.get('source')}")

all_roles = df["role"].value_counts().index.tolist()


def bar(data, index, value):
    """Bar chart helper: DataFrame -> indexed Series -> st.bar_chart."""
    st.bar_chart(data.set_index(index)[value])


if page == "Overview":
    k = an.kpis(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Job postings", f"{k['postings']:,}")
    c2.metric("Companies", f"{k['companies']:,}")
    c3.metric("Roles", k["roles"])
    c4.metric("Cities", k["cities"])
    c5.metric("Avg salary (LPA)", k["avg_salary_lpa"] if k["avg_salary_lpa"] == k["avg_salary_lpa"] else "n/a")

    left, right = st.columns(2)
    with left:
        st.subheader("Top 10 skills")
        bar(an.skill_demand(df, 10), "skill", "demand_pct")
    with right:
        st.subheader("Postings by role")
        bar(df["role"].value_counts().rename("postings").reset_index(), "role", "postings")

elif page == "Skills in demand":
    role = st.selectbox("Role", ["All roles"] + all_roles)
    data = an.skill_demand(df) if role == "All roles" else an.role_skill_demand(df, role)
    top_n = st.slider("How many skills to show", 5, 30, 15)
    st.subheader(f"Most demanded skills: {role}")
    bar(data.head(top_n), "skill", "demand_pct")
    st.caption("demand_pct = share of postings that ask for the skill.")
    st.dataframe(data.head(top_n), hide_index=True)

elif page == "Salary":
    if df["salary_lpa"].notna().sum() == 0:
        st.info("This dataset has no salary information, so salary charts are not available. "
                "Load a dataset that includes salaries to see them here.")
    else:
        st.subheader("Average salary by role (LPA)")
        sal = an.salary_by_role(df)
        bar(sal.dropna(subset=["avg_salary"]), "role", "avg_salary")
        st.dataframe(sal, hide_index=True)
        st.subheader("Average salary by experience level (LPA)")
        lv = an.salary_by_level(df)
        bar(lv.dropna(subset=["avg_salary"]), "experience_level", "avg_salary")

elif page == "Locations":
    st.subheader("Job postings by city")
    cities = an.jobs_by_city(df)
    bar(cities, "city", "postings")
    st.dataframe(cities, hide_index=True)

elif page == "Experience levels":
    st.subheader("Postings by experience level")
    bar(an.level_mix(df), "experience_level", "postings")
    level = st.selectbox("Top skills for", LEVEL_ORDER)
    st.subheader(f"Skills most requested at {level} level")
    bar(an.skills_by_level(df, level, 10), "skill", "demand_pct")

else:  # Skill gap analyzer
    st.subheader("Skill gap analyzer")
    st.write("Pick your target role and the skills you already have. The analyzer compares them with "
             "what the postings ask for and tells you what to learn first.")
    role = st.selectbox("Target role", all_roles)
    skill_options = an.role_skill_demand(df, role)["skill"].tolist()
    mine = st.multiselect("Skills I already have", sorted(set(skill_options) | set(an.skill_demand(df)["skill"])),
                          default=[s for s in ["Excel", "SQL", "Python"] if s in skill_options])
    extra = st.text_input("Other skills (comma separated)", "")
    user_skills = mine + [s for s in extra.split(",") if s.strip()]

    res = an.skill_gap(df, role, user_skills, top_n=10)
    c1, c2, c3 = st.columns(3)
    c1.metric("Postings analysed", f"{res['postings']:,}")
    c2.metric("Top-10 skills you have", f"{res['match_pct']:.0f}%")
    c3.metric("Demand-weighted match", f"{res['weighted_match_pct']:.0f}%")
    st.progress(min(int(res["weighted_match_pct"]), 100) / 100)

    left, right = st.columns(2)
    with left:
        st.markdown("**You already have**")
        st.dataframe(res["have"], hide_index=True)
    with right:
        st.markdown("**Missing (learn in this order)**")
        st.dataframe(res["missing"], hide_index=True)

    if res["recommendations"]:
        st.success("Recommended learning order: " + " → ".join(res["recommendations"][:5]))
    else:
        st.success("You have all of the top 10 skills for this role.")
    with st.expander("Full demand table for this role"):
        st.dataframe(res["table"], hide_index=True)
