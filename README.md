# KnowledgeAI

Ask questions across uploaded documents, investigate news and generate company research reports in one Streamlit app.

**Python · Streamlit · LangChain · LangGraph · FAISS**

## Try the three workspaces

| Workspace | Example request | How it works |
| --- | --- | --- |
| Document Assistant | “Which expenses require manager approval? Cite the policy and page.” | Searches uploaded PDF, TXT and DOCX files using local embeddings and FAISS. |
| News Intelligence | “What changed in India’s EV market this week? Include publication dates and links.” | A tool-calling agent selects sources such as Tavily, NewsAPI, Wikipedia and Yahoo Finance. |
| Financial Research | “Compare TCS and Infosys operating margins for the same fiscal year. Flag missing data.” | A LangGraph orchestrator plans independent tasks, dispatches workers and combines their findings into a report. |

## How financial research works

The planner generates tasks from the question. LangGraph’s `Send` API runs the same worker function with a different assignment for each task. The worker can request additional data through a tool-calling loop.

```mermaid
flowchart TD
    Q[Research question] --> P[Orchestrator]
    P -->|One Send per task| W[Research worker]
    W -->|Tool requested| T[Financial data or web search]
    T -->|Tool results| W
    W -->|Task complete| A[Collect worker findings]
    A -->|All tasks complete| S[Synthesize report]
    S --> R[Final report]
```

Open **Research Plan** to inspect the assignments and **Worker Findings** to compare the supporting research with the final report.

## Run locally

### 1. Clone the repository and install dependencies

On macOS or Linux, run the following commands from a terminal.

```bash
git clone https://github.com/mittalmayank470/KnowledgeAI.git
cd KnowledgeAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.venv\\Scripts\\Activate.ps1` before installing dependencies.

### 2. Configure API access

Create a local `.env` file in the repository root. Fill in the keys for the providers enabled in your backend. Keep this file out of Git.

```dotenv
GROQ_API_KEY=
TAVILY_API_KEY=
NEWS_API_KEY=
```

If your agent uses Google Gemini, also set `GOOGLE_API_KEY`. Provider quotas and charges depend on your account.

### 3. Start the app

```bash
python -m streamlit run frontend/app.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501).

## Test document retrieval

1. Save a text file containing “Meals above ₹750 require manager approval.”
2. Upload it in **Document Assistant** and select **Process documents**. The first run may download the `all-MiniLM-L6-v2` embedding model.
3. Ask “What is the meal approval threshold?” Check the answer against the file.
4. Ask “What is the hotel reimbursement limit?” The assistant should flag the missing information.

## Project structure

| Path | Responsibility |
| --- | --- |
| `frontend/app.py` | Navigation, uploads, session state and report views |
| `document_ssistant/rag.py` | Document loading, chunking, semantic retrieval and answer generation |
| `news_provider/` | News agent and search tools |
| `orchestrator/deep_report.py` | Research planning, worker dispatch and synthesis |
| `orchestrator/financial_agent.py` | Financial tool-calling loop |
| `orchestrator/financial_tools.py` | Data retrieval with yfinance and web search |

## Data handling and limitations

- Uploaded files are staged temporarily for indexing. The document index is kept in session memory. Relevant excerpts are sent to the configured model provider when answering questions. Use non-sensitive files for demos.
- Image-only PDFs need OCR before ingestion. Retrieval selects a few relevant passages, so broad summaries may miss material elsewhere in the document.
- Check citations against the originals. Verify financial figures, currencies and reporting periods against company filings before relying on a report.
