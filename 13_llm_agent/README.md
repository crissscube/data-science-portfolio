# A text-to-SQL agent over a building-energy warehouse, measured

An agent that answers plain-English questions about energy use in 1,636 real
buildings by writing and running SQL against **Snowflake** — and a 32-question
evaluation that says how often its answers can be trusted.

> *"Which Office building at site Hog used the most electricity in 2017?"*
> *"How much did site Fox spend on electricity in 2017, in US dollars?"* — the
> right answer to this one is "the data cannot say", and the agent has to know it.

The business case is the one facility and energy teams live with: the data sits
in a warehouse, the questions come from people who do not write SQL, and an
analyst is the bottleneck. A useful agent has to be right, has to admit what the
data cannot answer, and has to be cheap enough to run on every question.

---

## Results

![Answer accuracy by question type](reports/figures/accuracy_by_type.png)

| Model | Correct answers | Time per question | Cost of the 32 questions |
|---|---|---|---|
| qwen2.5 7B, local on a CPU (Ollama) | **15 / 32 (47%)** | ~43 s | $0 |
| Claude Haiku 5.5, run 1 | **32 / 32 (100%)** | ~12 s | $0.07 |
| Claude Haiku 5.5, run 2 | **32 / 32 (100%)** | ~12 s | $0.06 |

- **The gap is not luck.** On the same 32 questions, Haiku was right on 17 that
  qwen missed and qwen was never right where Haiku failed (exact McNemar test,
  p = 1.5 × 10⁻⁵, both runs).
- **The small local model handles one-table questions and breaks everywhere
  else:** 8/8 simple, but 3/8 joins, 1/8 multi-step and 3/8 traps.
- **Haiku never invented a number.** It refused all four questions the data
  cannot answer, and it never added kWh to liters.
- **The golden set hit a ceiling.** The cheapest current Claude model already
  answers everything, so a larger model was not run: it cannot score higher
  here, and it costs about 20× more. For this kind of question, the cheap model
  is the business recommendation.

Full numbers: [`evals/results/summary.md`](evals/results/summary.md). Every answer,
SQL query and step of every run: [`evals/results/`](evals/results/).

---

## The data

[Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2)
(Miller et al., *Scientific Data* 7, 368, 2020; CC BY-SA 4.0): hourly meter
readings from non-residential buildings — universities, offices, hospitals —
across 19 sites in North America and Europe, 2016–2017.

| Table in Snowflake | Rows | What it holds |
|---|---|---|
| `BUILDINGS` | 1,636 | site, primary use, floor area, year built, … |
| `METER_READINGS` | 48,879,982 | building × meter × hour, with its unit |
| `WEATHER` | 331,166 | site × hour: temperature, dew point, wind, … |

Three properties of this data are deliberate tests for an agent:

- **Mixed units.** Energy meters are in kWh, water and irrigation in liters.
  Summing them is wrong, and nothing in SQL stops it.
- **Gaps are not zeros.** A missing hour has no row. Counting missing hours as
  "zero consumption" is a classic silent error.
- **Local time.** Timestamps are the site's local time, not UTC.

The raw files (~380 MB) are not in this repository: `src/download.py` fetches
them and `src/prepare.py` reshapes the wide meter files into long format.

---

## How the agent works

An agent here is a language model, a set of tools, and a loop. The model never
touches the database: it only *decides* which tool to call, and this code
executes it.

```
question ─► model picks a tool ─► code runs it ─► result goes back to the model
               ▲                                              │
               └────────────── repeat (max 10 steps) ◄────────┘
                         until the model calls final_answer
```

Four tools:

| Tool | What it does |
|---|---|
| `list_tables` | table names, row counts and descriptions |
| `describe_table` | columns, types and the comment on each column |
| `run_sql` | runs one read-only query, returns up to 50 rows |
| `final_answer` | the answer text plus the SQL that supports it |

### Design decisions

**The loop is written by hand (`src/agent.py`, ~240 lines), no framework.**
Every decision a framework would hide — how a tool error reaches the model, when
to stop, what gets logged — is visible and testable. The same loop drives both
models through a thin adapter (`src/llm.py`), so the comparison is fair: same
prompt, same tools, same loop.

**Table and column comments are the semantic layer.** The agent learns the data
the way a new analyst would: by reading the documentation. Comments such as
*"kWh for energy meters; liters for water and irrigation. Never sum readings with
different units"* live in Snowflake itself (`src/load.py`), so any tool that
reads the warehouse sees them too.

**Defense in depth for a model that writes SQL.**
1. A guard rejects anything that is not a single `SELECT`/`WITH` statement
   (`check_sql`, 12 tests).
2. The agent connects with a role, `AGENT_READER`, that can only `SELECT`.
3. Every query has a 60-second timeout.

The second layer caught a real problem. New Snowflake users default to
`DEFAULT_SECONDARY_ROLES = ALL`, so the "read-only" role silently inherited
admin rights. A test `DELETE` meant to fail **emptied a table**. The connection
now runs `USE SECONDARY ROLES NONE`, and permissions are tested with
`DELETE ... WHERE 1=0`, which proves the right is gone without touching data.
The guard alone would have hidden this: it only blocks what it recognizes.

**Guards on the model itself.** On its first full run, qwen fell into a
repetition loop and wrote 42,077 tokens in a single reply (44 minutes on one
question). Every model call now has an output cap and a timeout
(`src/config.py`).

---

## The evaluation

### The golden set

32 questions in [`evals/golden_set.yaml`](evals/golden_set.yaml), 8 of each type:

| Type | Tests | Example |
|---|---|---|
| simple | one table | How many buildings have a steam meter? |
| join | combining tables without duplicating rows | Average floor area of buildings with a steam meter? |
| multistep | intermediate results | Correlation between hourly temperature and site electricity? |
| trap | data that does not exist, mixed units, gaps | What was the electricity use of building Fox_office_Zeus? (no such building) |

Each question has a reference SQL query that was run in Snowflake and checked by
hand. The notes record why each one is worded the way it is. Two examples:
q19 originally said "at which hour", which can mean a date-and-hour or an hour
of the day, so it was reworded. q17 compares 2016 with 2017 at a site chosen
because its data coverage is the same in both years; the first candidate site
had over 60% more readings in 2017, which would have measured missing data, not
consumption.

One trap works in reverse. *"How many buildings at site Fox have a gas meter?"*
has a real answer, **0**, and replying "not in the data" is wrong. Without it, an
agent that refuses everything doubtful would score well on traps without
deserving it.

### Grading

The agent's SQL is not compared as text, since many different queries are
correct. Two scores per question (`src/scoring.py`, 50 tests in total):

- **SQL:** the result of the agent's query matches the result of the reference
  query. Numbers within 1%, extra columns allowed, row order ignored.
- **ANSWER, the headline:** the text the user reads states the right values.
  On the first smoke test, qwen submitted a correct query (22.78 °C) that it
  never ran, and wrote *"approximately 20.4 °C"* in its answer. Grading only
  the SQL would have called that a pass.

When the text states the right value but the SQL result does not show it
directly, **a person decides**, and the verdict is recorded with its reason in
[`evals/reviews.yaml`](evals/reviews.yaml). This happened 11 times in 96 graded
answers. It matters because the automatic text check only sees that a value
appears: qwen answered *"the **site** with the most gas was Panther education
Gina … in liters"*. It named a building, not a site, in the wrong unit, and the
word "Panther" was enough to pass the automatic check. The reviewer marked it
wrong.

### Rules that changed after seeing real answers

The grading rules were written before any run, and two of them failed on
contact with real answers. Both changes are recorded in the code:

1. **"The number of rows must match."** This rule was meant to catch an agent
   that dumps a whole table instead of answering. Haiku instead returned full
   rankings with the right answer on top, *and stated it*. The strict rule failed
   7 correct answers in its first run. It now accepts a ranked list whose first
   row is the answer; a list with the wrong first row still fails.
2. **"ANSWER requires a correct SQL."** Haiku often fetches a breakdown and
   computes the final number in its answer — yearly totals, then the percentage
   change — the way an analyst would. These cases now go to human review
   instead of failing automatically.

Saved runs are re-scored with `python src/evaluate.py --regrade`, without
calling any model again.

---

## Known issues and limitations

- **Malformed tool calls.** In 2 of Haiku's 64 answers, the model wrote the SQL
  inside the answer text instead of the `sql` field, so the user would see
  `</answer> <parameter name="sql">SELECT …` after a correct answer. The analysis
  was right, but a customer would notice. The fix to try first is strict tool
  schemas.
- **32 questions detect large differences, not small ones.** The qwen–Haiku gap
  is decisive. Two models within a few points of each other would need a larger
  set.
- **Two runs of Haiku.** Claude models no longer accept `temperature = 0`, so
  each run can differ. Two runs agreed on every answer, but their SQL scores
  differed (29 vs 26), so the variation is real.
- **The reviewer is the author.** The 11 human verdicts and their reasons are
  public in `evals/reviews.yaml`, so anyone can disagree with a specific one.
- **The set is too easy for current Claude models.** Harder questions
  (ambiguous business terms, longer chains, several sites at once) are the next
  step if the goal becomes choosing between Claude models.

---

## Reproducing

Requires a Snowflake account (the 30-day trial is enough), [Ollama](https://ollama.com)
with `qwen2.5:7b-instruct-q4_K_M`, and optionally an Anthropic API key.

```bash
pip install -r requirements.txt
cp .env.example .env              # fill in Snowflake account and user
python src/keygen.py              # key pair; prints the ALTER USER to run in Snowflake
python src/download.py            # ~380 MB from the BDG2 repository
python src/prepare.py
python src/load.py                # tables, comments, read-only role (~5 min)

python src/agent.py "How many buildings are there in each site?"
python src/evaluate.py                                             # local model
python src/evaluate.py --provider claude --model claude-haiku-5-5  # Claude
python src/report.py                                               # summary + chart
python -m pytest tests/
```

## Project structure

```
13_llm_agent/
├── src/
│   ├── download.py, prepare.py   # BDG2 raw files -> long-format parquet
│   ├── keygen.py, load.py        # key-pair auth; tables + comments + read-only role
│   ├── warehouse.py              # Snowflake connection (secondary roles off)
│   ├── llm.py                    # Ollama and Claude behind one interface
│   ├── agent.py                  # the loop, the 4 tools, the SQL guard
│   ├── scoring.py                # grading rules
│   ├── evaluate.py               # runs the golden set, resumable, cost cap
│   └── report.py                 # McNemar tests + chart
├── evals/
│   ├── golden_set.yaml           # 32 questions with reference SQL
│   ├── reviews.yaml              # human verdicts, with reasons
│   └── results/                  # every run, one JSON line per question
├── reports/figures/
└── tests/                        # SQL guard + grading rules (50 tests)
```

Building data: BDG2, CC BY-SA 4.0 — Miller, C., Kathirgamanathan, A., Picchetti,
B. et al. *The Building Data Genome Project 2, energy meter data from the ASHRAE
Great Energy Predictor III competition.* Sci Data 7, 368 (2020).
