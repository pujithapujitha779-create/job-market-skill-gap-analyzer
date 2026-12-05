# Job Market Intelligence and Skill Gap Analyzer

A data analytics project that analyses job postings to find **which skills employers ask for most**, how salary and openings vary by role, experience and city, and then tells a job seeker **which skills they are missing** for a target role and what to learn first.

> **About the data:** the repository ships with a **synthetic sample dataset** (8,000+ generated postings) so everything runs out of the box. The numbers you see in the demo, charts and screenshots are illustrative and are **not real job-market statistics**. To get real insights, load a real dataset (see [Using real data](#using-real-data)).

![Skill gap analyzer screenshot](docs/screenshot-skill-gap.png)

## Features

- **Data cleaning pipeline (Pandas):** removes duplicates and unusable rows, standardises job titles into role families, normalises skill names (`MS Excel`, `powerbi`, `sklearn` become `Excel`, `Power BI`, `Scikit-learn`), parses salary ranges to LPA, maps experience text to levels and standardises city names.
- **Market analysis:** most demanded skills overall and per role, salary by role and experience level, openings by city, skills most requested at fresher level.
- **Skill gap analyzer:** choose a target role and the skills you have; get a match score, the skills you are missing ranked by demand, and a suggested learning order.
- **SQL layer:** schema and eight analysis queries (joins, CTE, window function) that run on SQLite and MySQL 8.
- **Two front ends:** an interactive **Streamlit app** and a static **website** (`docs/`) that can be hosted free on GitHub Pages.
- **Tests:** unit tests for cleaning, analysis logic and the SQL queries.

## How the skill gap analysis works

1. For the chosen role, demand for each skill = share of that role's postings that mention it.
2. The role's **top 10 skills** are compared with the skills the user selects.
3. **Match %** = how many of the top 10 the user has. **Demand-weighted match %** counts common skills more than rare ones.
4. Missing skills are ranked by demand, so the first one is the most valuable skill to learn next.

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, SQL (SQLite / MySQL), Streamlit, HTML/CSS/JavaScript, pytest.

## Project structure

```
job-market-skill-gap-analyzer/
├── app.py                      # Streamlit app
├── requirements.txt
├── src/
│   ├── generate_sample_data.py # creates the synthetic raw dataset
│   ├── load_real_data.py       # converts a real Kaggle dataset to the raw format
│   ├── clean.py                # cleaning and standardisation
│   ├── analysis.py             # demand, salary, city, skill-gap functions
│   └── pipeline.py             # raw CSV -> clean CSV, SQLite DB, website data, charts
├── sql/
│   ├── schema.sql
│   └── queries.sql
├── data/
│   ├── raw/                    # raw postings (sample included)
│   └── processed/              # cleaned data + cleaning report
├── docs/                       # static website (GitHub Pages)
├── reports/                    # generated charts
└── tests/
```

## Quick start

```bash
git clone https://github.com/pujithapujitha779-create/job-market-skill-gap-analyzer.git
cd job-market-skill-gap-analyzer

python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

python -m src.pipeline           # clean data, build DB, charts and website data
streamlit run app.py             # open the Streamlit app
```

To view the static website, open `docs/index.html` in your browser.

Run the tests with `python -m pytest`.

## Using real data

1. Download a real dataset from Kaggle, for example
   [1.3M LinkedIn Jobs & Skills (2024)](https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024).
2. Convert it and re-run the pipeline:

```bash
python -m src.load_real_data --postings linkedin_job_postings.csv --skills job_skills.csv --max-rows 50000
python -m src.pipeline --raw data/raw/job_postings_real.csv --source "Kaggle LinkedIn jobs 2024"
```

Column names vary between dataset versions, so check them against `COLUMN_MAP` in `src/load_real_data.py`. That dataset has no salary column, so salary charts stay empty; use a dataset with salaries if you need them. The cleaning rules in `src/clean.py` cover the six role families used here; extend `ROLE_KEYWORDS` to include other job titles.

## Publish the website on GitHub Pages

In the repository go to **Settings → Pages**, set **Source** to *Deploy from a branch*, choose branch `main` and folder **/docs**, and save. The site will be live at `https://<your-username>.github.io/<repo-name>/` after a minute.

## SQL

`sql/schema.sql` creates two tables (`job_postings`, `job_skills`). `sql/queries.sql` includes top skills, salary by role and level, openings by city, a skill-gap query for a candidate who knows Excel, SQL and Python, and the top 3 skills per role using `ROW_NUMBER()`. Open `data/job_market.db` (created by the pipeline) in any SQLite viewer to run them.

## Limitations and future work

- The bundled data is synthetic. Skill-demand probabilities in `generate_sample_data.py` are assumptions made for demonstration.
- Skills come from a structured skills column. Extracting skills from free-text job descriptions (NLP, TF-IDF) is a natural next step.
- Role mapping uses keyword rules, not a trained model.
- Possible extensions: course recommendations per missing skill, salary prediction, trend analysis over time.

## Author

**Pujitha G V**, B.E. Artificial Intelligence and Data Science, East Point College of Engineering and Technology.
