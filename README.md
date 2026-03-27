# Rappi Ops Intelligence

An AI-powered operations intelligence chatbot for Rappi's logistics and delivery network.
It combines a **Streamlit** web interface, **OpenAI** function-calling, and **Pandas**-based
analytics to let operations managers explore metrics, detect anomalies, and generate executive
reports through natural language conversation.

---

## Project Structure

```
rappi-ops-intelligence/
├── data/
│   ├── raw/                  # Drop your CSV files here
│   └── processed/            # Cleaned and structured data (auto-generated)
├── src/
│   ├── bot/
│   │   ├── agent.py          # LLM orchestration and tool definitions
│   │   ├── memory.py         # Conversational history management
│   │   └── prompts.py        # System instructions and business context
│   ├── insights/
│   │   ├── analyzer.py       # Pandas logic for anomaly detection and KPIs
│   │   └── reporter.py       # Executive report generation
│   └── utils/
│       └── data_loader.py    # CSV reading and preprocessing utilities
├── app.py                    # Streamlit application entry point
├── requirements.txt          # Project dependencies
├── .env.example              # API key template (do NOT commit real keys)
└── README.md                 # This file
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/caaxgave/rappi-ops-intelligence.git
cd rappi-ops-intelligence
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Open .env and set your OPENAI_API_KEY
```

### 5. Add your CSV data

Place your operational CSV files inside `data/raw/`. The application will auto-detect
and load them at startup.

### 6. Run the application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Architecture

```
User ──► Streamlit UI (app.py)
              │
              ▼
         OpsAgent (src/bot/agent.py)
         │    │    │
         │    │    └── ConversationMemory (src/bot/memory.py)
         │    │
         │    └── Tool calls ──► DataLoader   (src/utils/data_loader.py)
         │                  ──► Analyzer      (src/insights/analyzer.py)
         │                  ──► Reporter      (src/insights/reporter.py)
         │
         └── OpenAI Chat Completions API
```

- **`app.py`** — Streamlit entry point. Renders the chat UI and a sidebar data explorer.
- **`src/bot/agent.py`** — Wraps OpenAI's function-calling API. Dispatches tool calls and
  maintains raw message history compatible with the API.
- **`src/bot/memory.py`** — Lightweight conversational memory with automatic history trimming.
- **`src/bot/prompts.py`** — System prompt and welcome message with Rappi-specific business context.
- **`src/insights/analyzer.py`** — Computes descriptive KPIs and detects anomalies using a
  modified Z-score method (robust to existing outliers).
- **`src/insights/reporter.py`** — Assembles a structured markdown executive report from
  the analyzer's output.
- **`src/utils/data_loader.py`** — CSV loading, batch discovery, and common preprocessing
  (deduplication, date-column parsing).

---

## Limitations

- **No persistent storage** — conversation history is kept in Streamlit's session state and
  is lost on page refresh.
- **OpenAI API dependency** — an active API key with sufficient quota is required.
- **CSV-only ingestion** — only flat CSV files are supported out of the box.
- **Anomaly detection is statistical** — the modified Z-score method works well for
  univariate numeric columns but does not capture multivariate or contextual anomalies.
- **LLM hallucination risk** — always verify LLM-generated recommendations against the raw data.

---

## Contributing

Pull requests are welcome. Please open an issue first to discuss significant changes.

## License

MIT
