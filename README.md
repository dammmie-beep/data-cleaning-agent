# Data Cleaning Agent

An AI-powered data cleaning pipeline that automatically detects quality issues, generates pandas fix code using an LLM, validates the result, and produces audit reports — with a Streamlit UI and a FastAPI backend.

---

## How it works

```
Upload CSV/Excel
      │
      ▼
  profile(df)          ← detect nulls, type mismatches, outliers, string format issues
      │
      ▼
  Groq LLM             ← send profile + column schema → receive Python fix code
  (Llama 3.3 70B)
      │
      ▼
  execute_cleaning_code ← run code safely in isolated namespace
      │
      ▼
  validate(df)          ← pandera schema checks + duplicate check
      │
   passed? ──No──► retry (up to 3×, injecting previous errors into next prompt)
      │
     Yes
      │
      ▼
  Download cleaned CSV + HTML audit report + plain-text quality report
```

---

## Project structure

```
data-cleaning-agent/
├── agent/
│   ├── profiler.py      # detect nulls, type mismatches, IQR outliers, string formats
│   ├── cleaner.py       # execute LLM-generated code; normalize column names
│   ├── validator.py     # pandera schema validation + duplicate check
│   └── loop.py          # orchestrate profile → LLM → clean → validate → retry
├── llm/
│   └── groq_client.py   # Groq API client (Llama 3.3 70B, OpenAI-compatible)
├── report/
│   └── generator.py     # HTML audit report + plain-text quality report
├── app.py               # Streamlit frontend
├── api.py               # FastAPI backend (/upload, /clean, /download)
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Clone and set up the environment

```bash
git clone https://github.com/<your-username>/data-cleaning-agent.git
cd data-cleaning-agent

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Add your Groq API key

```bash
cp .env.example .env
# Edit .env and set your key:
# GROQ_API_KEY=gsk_...
```

Get a free key at [console.groq.com](https://console.groq.com).

### 3. Run the Streamlit UI

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), upload a CSV or Excel file, and click **Run Cleaning Pipeline**.

### 4. Run the FastAPI backend (optional)

```bash
uvicorn api:app --reload
```

API docs available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## What the profiler detects

| Issue type | Description |
|---|---|
| `null` | Missing / NaN values per column — count and % |
| `type_mismatch` | Object columns whose dominant type is numeric or datetime but contain un-coercible values |
| `outlier` | Values outside IQR fences (Q1 − 1.5·IQR / Q3 + 1.5·IQR) |
| `string_format` | Mixed case, leading/trailing whitespace, mixed date formats, mixed numeric formats, mixed boolean representations |
| `duplicate` | Fully-duplicated rows |

Every issue gets a severity rating: **high / medium / low**.

---

## Output files

| File | Contents |
|---|---|
| `cleaned_data.csv` | The cleaned DataFrame |
| `audit_report.html` | Full HTML report: profile table, generated code, validation result per attempt |
| `quality_report.txt` | Plain-text summary: issues found, actions taken, before/after row counts |

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/upload` | Upload a CSV/Excel file — returns a `file_id` |
| `POST` | `/clean?file_id=<id>` | Run the cleaning pipeline |
| `GET` | `/download/<id>/clean` | Download cleaned CSV |
| `GET` | `/download/<id>/report` | Download HTML audit report |

---

## Tech stack

| Library | Role |
|---|---|
| `pandas` | DataFrame manipulation |
| `pandera` | Schema validation |
| `groq` / `requests` | LLM API calls (Llama 3.3 70B via Groq) |
| `streamlit` | Web UI |
| `fastapi` + `uvicorn` | REST API |
| `python-dotenv` | Environment variable management |

---

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key |
