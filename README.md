# Hands-on with Google Gemini: Build a CSV Analyst (Free API Key)

In this workshop you will get a **free Gemini API key** from Google AI Studio and use **Google Gemini** to build a multi-agent CSV Data Analyst. No GPU, no large model download, and no credit card needed.

Chatting with Gemini is easy, but **Gemini 4 Hydrogen (`gemini-4-hydrogen`)** can do much more: it can call Python functions (tools), inspect real CSV files, route tasks across specialist agents, and generate charts. We will use **Google ADK** (Agent Development Kit) to connect Gemini directly to your CSV file and run an interactive web UI.

**Model:** Gemini 4 Hydrogen (`gemini-4-hydrogen`)  
**Time:** about 25 minutes  
**Level:** Beginner  
**Cost:** Free Tier (Google AI Studio API key)

## What you will build

```
You ask a question
        |
        v
csv_orchestrator  (the manager - gemini-4-hydrogen)
   |            |
   v            v
csv_analyst   csv_report_agent
(numbers)     (summary + charts)
   |            |
   +-- read_csv tool --> st.csv
```

## What you will learn

- How to get a **free Gemini API key** from **Google AI Studio** in under 2 minutes
- How to connect **Gemini 4 Hydrogen (`gemini-4-hydrogen`)** directly to **Google ADK**
- How **Gemini's native tool calling** lets an AI agent read CSV files and plot charts
- How to get reliable, factual answers using focused specialist agents and `temperature=0`

## Meet Google Gemini

**Gemini** is Google's family of frontier multimodal AI models built by Google DeepMind. With the **Gemini Developer API** in Google AI Studio, you can start building with a **Free Tier API key** right away — no cloud billing setup required.

In this workshop we use **`gemini-4-hydrogen`**: Google's fast, balanced Gemini 4 model with a **1M-token context window**, strong coding and agentic tool calling, and free-tier access in Google AI Studio.

### Why use Gemini with a Free API Key?

| Benefit | What it means for you |
|---------|-----------------------|
| **Free Tier** | Generate a free API key in Google AI Studio and call `gemini-4-hydrogen` at zero cost to learn and prototype. |
| **No heavy hardware** | Runs in Google's cloud — works smoothly even on a basic laptop with low RAM and no GPU. |
| **Fast & accurate** | Low latency responses with strong reasoning, fewer hallucinations, and a 1M-token context window. |
| **Native tool calling** | Gemini natively calls your Python functions to read CSV files, compute stats, or save charts — no extra LiteLLM wrapper needed. |
| **Production ready** | Start on the free tier today, and scale smoothly to paid tier or Vertex AI whenever your app grows. |

### Gemini or Gemma?

- **Gemini**: Google's cloud-hosted frontier models (like `gemini-4-hydrogen`), accessed via a free Gemini API key — fastest way to build without local hardware limits.
- **Gemma**: Open-weights models you download and run locally on your own machine when you need 100% offline privacy.

In this workshop we use **Gemini** with a **free API key** so everyone can run the exact same agent in minutes on any laptop.

> **Tip for data analysis agents:** Setting `temperature=0` keeps Gemini's answers deterministic and grounded in the CSV data, and splitting work into specialist roles keeps prompts clean and modular.

## Key words in 1 minute

| Word | Simple meaning |
|------|----------------|
| **Gemini (LLM)** | The AI "brain" (`gemini-4-hydrogen`) that understands your question and decides which tool or agent to call. |
| **Gemini API Key** | A free secret key from Google AI Studio that lets your Python code talk to the Gemini model. |
| **Tool** | A normal Python function that Gemini can call (for example, to read a CSV file or draw a chart). |
| **Agent** | Gemini paired with clear instructions and a list of Python tools it can use. |
| **Sub-agent** | A focused Gemini specialist (like number calculation vs. report writing) delegated to by a manager agent. |
| **ADK** | Google's Agent Development Kit — the Python framework we use to connect Gemini to tools, sub-agents, and a web UI. |

---

## Step 1: Get Your Free Gemini API Key

Before writing Python code, let's get your **free Gemini API key** from Google AI Studio:

1. Go to https://aistudio.google.com/apikey and sign in with your Google account.
2. Google AI Studio automatically creates a default project and API key for new users — or click **Create API key**.
3. Copy your key (it starts with `AIza...`).

> **Note:** `gemini-4-hydrogen` is available **free of charge** on the Gemini Developer API Free Tier (no credit card required). Never commit your `.env` file or API key to GitHub.

## Step 2: Set Up the CSV Use Case

Make sure you have **Python 3.10 or higher**.

1. Install the Python libraries:

```bash
pip install google-adk pandas matplotlib
```

Because Google ADK supports Gemini models natively via `google-genai`, you do not need Ollama or LiteLLM.

2. Create the project folder:

```
my_project/
  csv_agent/
    __init__.py
    agent.py
    st.csv
    .env
```

**`__init__.py`** (one line to load your agent file):

```python
from . import agent
```

**`.env`** (paste your free Gemini API key from Google AI Studio):

```env
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GOOGLE_API_KEY=YOUR_FREE_GEMINI_API_KEY
```

**`st.csv`** (sample data for Gemini to analyze — you can also replace this with your own CSV):

```csv
name,age,city,salary
Asha,21,Gwalior,30000
Ravi,24,Indore,45000
Meera,22,Bhopal,38000
Kabir,26,Delhi,60000
Sana,23,Pune,42000
```

## Step 3: Give Gemini a Tool to Read the CSV

By itself, an AI model only sees the text you send it — it cannot open files on your disk. However, **Gemini supports native tool calling**: if you give it a Python function, Gemini reads the function's **docstring** to understand what the function does and calls it automatically when needed.

Open `agent.py` and write the `read_csv` tool:

```python
from google.adk.agents import Agent
from google.genai import types

import pandas as pd
import os

MODEL_ID = "gemini-4-hydrogen"


def read_csv() -> str:
    """Read the st.csv file from the same folder as agent.py."""
    file_path = os.path.join(os.path.dirname(__file__), "st.csv")
    try:
        df = pd.read_csv(file_path)
        return df.to_string(index=False)
    except Exception as e:
        return f"Error reading CSV: {str(e)}"
```

**How Gemini uses this:** Always write a clear docstring (`"""Read the st.csv file..."""`). Gemini reads that description to decide when to call `read_csv()`.

## Step 4: Configure Gemini as a Data Analyst

Now let's connect `gemini-4-hydrogen` to the `read_csv` tool and give it clear instructions for answering number questions:

```python
csv_analyst = Agent(
    name="csv_analyst",
    model=MODEL_ID,
    generate_content_config=types.GenerateContentConfig(temperature=0),
    description="Specialist agent for analyzing CSV data.",
    instruction="""
    You are a CSV Data Analyst.
    ALWAYS use the read_csv tool before answering any question about the CSV.
    Answer questions like averages, maximum, minimum, counts and comparisons.
    Use only the information returned by the read_csv tool.
    Do not invent information.
    """,
    tools=[read_csv],
)
```

Two important settings for Gemini in ADK:

- **`model="gemini-4-hydrogen"`** : Pass the Gemini model name directly as a string. ADK automatically reads `GOOGLE_API_KEY` from your `.env` file.
- **`temperature=0`** : Keeps Gemini's output steady and factual, which is essential when working with numbers and CSV rows.

## Step 5: Test Gemini in the Browser (Optional)

Temporarily add this at the bottom of `agent.py`:

```python
root_agent = csv_analyst
```

Run from `my_project/`:

```bash
adk web
```

Open http://localhost:8000, pick `csv_agent`, and ask Gemini:

> What is the average age?

You will see Gemini call `read_csv`, inspect the 5 rows, and calculate the exact average age. Remove the temporary `root_agent = csv_analyst` line before the next step.

## Step 6: Let Gemini Create Charts & Reports

Gemini can also pass arguments to a Python function — for example, choosing which column to plot and what chart type to use. Add `create_chart` near `read_csv`:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def create_chart(column: str, chart_type: str = "bar") -> str:
    """Create a chart for one CSV column and save it as a PNG file.
    chart_type can be 'bar', 'hist' or 'line'."""
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "st.csv"))
    if column not in df.columns:
        return f"Column not found. Available columns: {list(df.columns)}"
    out = os.path.join(os.path.dirname(__file__), f"{column}_{chart_type}.png")
    fig, ax = plt.subplots()
    if chart_type == "hist":
        df[column].plot.hist(ax=ax)
    elif chart_type == "line":
        df[column].plot.line(ax=ax)
    else:
        df[column].value_counts().plot.bar(ax=ax)
    ax.set_title(f"{column} ({chart_type})")
    fig.savefig(out)
    plt.close(fig)
    return f"Chart saved at {out}"
```

Now configure a second Gemini specialist agent focused on writing summaries and generating charts:

```python
csv_report_agent = Agent(
    name="csv_report_agent",
    model=MODEL_ID,
    generate_content_config=types.GenerateContentConfig(temperature=0),
    description="Specialist agent for creating summaries and reports from CSV data.",
    instruction="""
    You are a CSV Report Specialist.
    ALWAYS use the read_csv tool first.
    Then:
    1. Understand the columns.
    2. Find useful statistics.
    3. Write a short summary with key findings.
    4. Use the create_chart tool to make one chart for an important column.
    Use only information from the CSV. Do not invent information.
    """,
    tools=[read_csv, create_chart],
)
```

## Step 7: Use Gemini to Route Questions

Finally, we use `gemini-4-hydrogen` as the main entry point (`root_agent`) that reads the user's question and routes it to either the analyst specialist or the report specialist:

```python
root_agent = Agent(
    name="csv_orchestrator",
    model=MODEL_ID,
    generate_content_config=types.GenerateContentConfig(temperature=0),
    description="Main manager for CSV questions. Delegates to specialists.",
    instruction="""
    You are the CSV Orchestrator. You have two specialists:

    1. csv_analyst: calculations, averages, max/min, counts, comparisons.
    2. csv_report_agent: summaries, reports, key findings, charts.

    Do NOT analyze the CSV yourself. Send the request to the right specialist.

    Examples:
    "What is the average age?"        -> csv_analyst
    "Who has the highest salary?"     -> csv_analyst
    "Give me a summary of the CSV."   -> csv_report_agent
    "Create a report with a chart."   -> csv_report_agent
    """,
    sub_agents=[csv_analyst, csv_report_agent],
)
```

## Step 8: Run and Test the Full Gemini System

```bash
adk web
```

Ask Gemini these questions in order:

| Question you ask | Which Gemini agent answers |
|------------------|----------------------------|
| How many students are there? | `csv_analyst` |
| Which student has the highest salary? | `csv_analyst` |
| Give me a summary of the CSV with a chart | `csv_report_agent` |

Open the **Trace/Events** tab in the left panel to watch how `gemini-4-hydrogen` routes your request, calls `read_csv` and `create_chart`, and writes the final response using your free Gemini API key.

![Browser view showing csv_orchestrator graph and agent response](imgs/After%20Run.png)

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `API key not valid` / `401` / `403` | Double-check `GOOGLE_API_KEY` in `csv_agent/.env`, remove extra spaces, and keep `GOOGLE_GENAI_USE_VERTEXAI=FALSE` |
| `429 Resource Exhausted` (rate limit) | The free tier has per-minute limits. Wait 30–60 seconds and try again, or switch `MODEL_ID` to `gemini-3.5-flash-lite` |
| Gemini answers without calling the tool | Keep `temperature=0` and keep "ALWAYS use the read_csv tool" in the instruction |
| Wrong specialist is picked | Make the `description` and routing examples of each role clearer |
| `csv_agent` not visible in the UI | Check `__init__.py` and run `adk web` from the parent folder (`my_project/`) |

## Ideas to try next with Gemini

1. **Try another Gemini model:** Change `MODEL_ID` to `gemini-3.5-flash-lite` for ultra-fast responses, or `gemini-4-neon` for deeper analysis, and compare the results.
2. **Bring your own CSV:** Replace `st.csv` with your own dataset (sales, attendance, marks) and test what insights Gemini finds.
3. **Add a data-cleaning specialist:** Create a third Gemini sub-agent that detects missing values and duplicate rows in the CSV.
4. **Try offline local mode:** Want 100% offline privacy later? Swap the model string for local Gemma 4 via Ollama + `LiteLlm`.

## Learn more

- Get a Free Gemini API Key (Google AI Studio): https://aistudio.google.com/apikey
- Gemini API Quickstart & Docs: https://aistudio.google.com/docs/get-started
- Google ADK Quickstart: https://google.github.io/adk-docs/get-started/quickstart/
- Using Gemini Models with ADK: https://google.github.io/adk-docs/agents/models/

---

*Created by Geeta Kakrani, Google Developer Expert (AI/ML).*
