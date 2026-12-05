"""
End-to-end pipeline:  raw CSV -> clean -> CSV + SQLite + website data + charts.

Usage:
    python -m src.pipeline                              # uses the synthetic sample
    python -m src.pipeline --raw data/raw/job_postings_real.csv --source "Kaggle LinkedIn jobs"
"""

import argparse
import json
import math
import sqlite3
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src import analysis as an  # noqa: E402
from src.clean import LEVEL_ORDER, clean_postings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "job_postings_sample.csv"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
DB_PATH = ROOT / "data" / "job_market.db"
SCHEMA = ROOT / "sql" / "schema.sql"


def _clean_json(obj):
    """Make an object JSON-safe (NaN -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if hasattr(obj, "item"):
        return _clean_json(obj.item())
    return obj


def build_database(df, db_path=DB_PATH, schema_path=SCHEMA):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(schema_path.read_text())
    postings = df[["job_id", "job_title", "role", "company", "city", "experience_level", "salary_lpa"]]
    postings = postings.astype(object).where(postings.notna(), None)
    con.executemany("INSERT INTO job_postings VALUES (?,?,?,?,?,?,?)", postings.values.tolist())
    skills = an.explode_skills(df)[["job_id", "skill"]].drop_duplicates()
    con.executemany("INSERT INTO job_skills VALUES (?,?)", skills.values.tolist())
    con.commit()
    con.close()
    return db_path


def build_site_data(df, source):
    """All numbers the static website needs, in one dictionary."""
    roles = df["role"].value_counts().index.tolist()
    role_skills = {r: an.role_skill_demand(df, r).query("demand_pct >= 1")[["skill", "demand_pct"]]
                   .to_dict("records") for r in roles}
    role_stats = {r: {"postings": int((df["role"] == r).sum()),
                      "avg_salary": df.loc[df["role"] == r, "salary_lpa"].mean()} for r in roles}
    overall = an.skill_demand(df)
    return _clean_json({
        "meta": {"source": source, "generated": date.today().isoformat(), "rows": int(len(df))},
        "kpis": an.kpis(df),
        "roles": roles,
        "all_skills": overall["skill"].tolist(),
        "top_skills": overall.head(15)[["skill", "demand_pct"]].to_dict("records"),
        "role_skills": role_skills,
        "role_stats": {r: {"postings": v["postings"], "avg_salary": round(v["avg_salary"], 1)
                           if v["avg_salary"] == v["avg_salary"] else None} for r, v in role_stats.items()},
        "salary_by_role": an.salary_by_role(df).to_dict("records"),
        "salary_by_level": an.salary_by_level(df).to_dict("records"),
        "jobs_by_city": an.jobs_by_city(df).to_dict("records"),
        "level_mix": an.level_mix(df).to_dict("records"),
        "skills_by_level": {l: an.skills_by_level(df, l)[["skill", "demand_pct"]].to_dict("records")
                            for l in LEVEL_ORDER},
    })


def make_charts(df, source, out_dir=REPORTS):
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=.95)
    note = f"Source: {source}"

    def finish(fig, name):
        fig.text(.99, .01, note, ha="right", va="bottom", fontsize=8, color="#666")
        fig.tight_layout(rect=(0, .03, 1, 1))
        fig.savefig(out_dir / name, dpi=140)
        plt.close(fig)

    top = an.skill_demand(df, 15)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=top, y="skill", x="demand_pct", color="#2f6fed", ax=ax)
    ax.set(title="Most demanded skills (% of postings)", xlabel="% of postings", ylabel="")
    finish(fig, "top_skills.png")

    sal = an.salary_by_role(df).dropna(subset=["avg_salary"])
    if not sal.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=sal, y="role", x="avg_salary", color="#12a594", ax=ax)
        ax.set(title="Average salary by role (LPA)", xlabel="LPA", ylabel="")
        finish(fig, "salary_by_role.png")

    city = an.jobs_by_city(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=city, y="city", x="postings", color="#f59e0b", ax=ax)
    ax.set(title="Job postings by city", xlabel="postings", ylabel="")
    finish(fig, "jobs_by_city.png")

    skills = an.skill_demand(df, 12)["skill"].tolist()
    rows = {r: an.role_skill_demand(df, r).set_index("skill")["demand_pct"].reindex(skills).fillna(0)
            for r in df["role"].unique()}
    heat = pd.DataFrame(rows).T
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(heat, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label": "% of postings"}, ax=ax)
    ax.set(title="Skill demand by role (%)", xlabel="", ylabel="")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    finish(fig, "skill_heatmap.png")


def run(raw_path=DEFAULT_RAW, source=None):
    raw_path = Path(raw_path)
    raw = pd.read_csv(raw_path)
    clean, report = clean_postings(raw)
    if source is None:
        source = "Synthetic sample data (not real statistics)" if "sample" in raw_path.name else raw_path.name

    PROCESSED.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED / "job_postings_clean.csv", index=False)
    (PROCESSED / "meta.json").write_text(json.dumps(
        _clean_json({"source": source, "synthetic": "sample" in raw_path.name, "cleaning_report": report}), indent=2))

    build_database(clean)
    site = build_site_data(clean, source)
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "data.json").write_text(json.dumps(site, indent=1))
    (DOCS / "data.js").write_text("window.JOB_DATA = " + json.dumps(site) + ";\n")
    make_charts(clean, source)
    return clean, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=DEFAULT_RAW, type=Path)
    ap.add_argument("--source", default=None, help="label shown in the app and charts")
    args = ap.parse_args()
    _, rep = run(args.raw, args.source)
    print("Cleaning report:")
    for k, v in rep.items():
        print(f"  {k:24s} {v:,}")
    print("Done: data/processed/, data/job_market.db, docs/data.js, reports/*.png")
