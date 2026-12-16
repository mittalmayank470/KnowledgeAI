import sys
sys.dont_write_bytecode = True

import streamlit as st
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from document_ssistant.rag import initialize_rag, get_answer
from news_provider.news_provider import get_news_answer
from orchestrator.deep_report import get_financial_report
from html import escape
import logging

st.set_page_config(page_title="KnowledgeAI", page_icon="✦", layout="wide",
                   initial_sidebar_state="expanded", menu_items={"About": "KnowledgeAI"})
st.markdown("""
<style>
.stApp,header[data-testid=stHeader],[data-testid=stBottom] > div{background:#121110;color:#f5f1e8}
[data-testid=stSidebar]{background:#191817;border-right:1px solid #38332d}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.48rem}
.block-container{max-width:1060px;padding-top:4.2rem;padding-bottom:6rem}
.brand{font-weight:750;color:#e3bb76;font-size:1.65rem;letter-spacing:-1px;margin-bottom:14px}
.section{color:#dfb574;font-size:.72rem;letter-spacing:.17em;font-weight:650;margin:18px 0 6px}
.stack{font-size:.84rem;padding:6px 0;color:#ddd6cc}
.stack b{color:#d4af76;display:inline-block;width:23px}
h1,h2,h3,p,label{color:inherit}
h1{font-size:1.8rem!important;letter-spacing:-.04em;border-bottom:1px solid #443d35;padding-bottom:18px!important;margin-bottom:10px!important}
.stButton button{border:1px solid #423c35;background:#201e1b;color:#faf4e9;border-radius:10px;min-height:42px}
.stButton button:hover{border-color:#dbb573;color:#efc57c}
.stButton button[kind=primary]{background:#dfb673;color:#16120d;border-color:#dfb673}
[data-testid=stSidebar] .stButton button{justify-content:flex-start;padding-left:14px}
[data-testid=stSidebar] .stButton button[kind=primary]{background:#403321;color:#f3c574;border-color:#69512f}
[data-testid=stSidebar] [data-testid=stFileUploaderDropzone]{background:#25221f;padding:8px}
[data-testid=stChatInput],.stTextArea textarea{background:#24211e;color:#faf5ec;border-radius:14px}
[data-testid=stChatInput]:focus-within{outline:1px solid #dbb573}
.ask{width:fit-content;margin:12px 0 8px auto;max-width:82%;background:#40372c;color:#fff6e8;padding:13px 19px;border-radius:17px 17px 4px 17px;white-space:pre-wrap;overflow-wrap:anywhere}
.byline{font-weight:650;font-size:1.05rem;margin-top:6px}
.byline span{color:#dfb673;margin-right:10px}
[data-testid=stMetric]{background:#1c1a18;padding:14px;border:1px solid #453e34;border-radius:12px}
[data-testid=stMetricValue],a,[aria-selected=true]{color:#e4bd7b!important}
[data-baseweb=tab-highlight]{background:#dfb673}
[data-testid=stCaptionContainer]{color:#bcb4a9}
@media(max-width:650px){h1{font-size:1.45rem!important}.block-container{padding-inline:1rem}.ask{max-width:94%}}

.topic{color:#edc584!important}
.topic{font-size:1.42rem;font-weight:650;overflow-wrap:anywhere}
.flow{border-left:3px solid #d4af76;padding:12px 18px;background:#201e1b;border-radius:0 10px 10px 0;color:#d6cec0}
.flow strong{display:block;color:#efce96;margin-bottom:4px}
.files{border:1px solid #50483d;border-radius:10px;padding:7px;background:#292623}
.file{display:flex;align-items:center;gap:8px;padding:8px;background:#1c1a18;border-radius:7px}
.file+.file{margin-top:6px}
.fname{flex:1;min-width:0;white-space:nowrap;text-overflow:ellipsis;overflow:hidden;font-size:.85rem}
.file small{color:#bdb6ac}
.ready{color:#76dfa2;font-weight:600;font-size:.79rem;white-space:nowrap}
</style>
""", unsafe_allow_html=True)

DOC, NEWS, FIN = "RAG based Document Assistant", "News Intelligence", "Financial Research"
stack = {
    DOC: ["Python · Streamlit","LangChain · Groq","Hugging Face Embeddings",
          "all-MiniLM-L6-v2 · FAISS","pypdf · docx2txt","RAG · Text splitting"],
    NEWS: ["Python · Streamlit","LangChain · LangGraph","Tavily · Wikipedia",
           "NewsAPI · Yahoo Finance","python-dotenv","ToolNode · Tool calling"],
    FIN: ["Python · Streamlit","LangChain · LangGraph","Groq · GPT-OSS 120B",
          "yfinance · Tavily","Orchestrator–worker workflow","Send API · Parallel workers"]
}
s = st.session_state
for key, default in dict(workspace=DOC, rag_messages=[], news_messages=[], sizes=[],
                         active_report=None, rag_backend=None, names=[], version=0).items():
    s.setdefault(key, default)

def process_uploaded_files(uploaded_files):
    with tempfile.TemporaryDirectory() as temp_dir:
        file_paths = []
        for i, uploaded_file in enumerate(uploaded_files):
            folder = Path(temp_dir) / str(i)
            folder.mkdir()
            file_path = folder / Path(uploaded_file.name).name
            file_path.write_bytes(uploaded_file.getvalue())
            file_paths.append(str(file_path))
        return initialize_rag(file_paths)


def section(title):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def new_session():
    if s.workspace == FIN:
        s.active_report = None

    elif s.workspace == DOC:
        s.rag_messages = []
    else:
        s.news_messages = []


def documents():
    section("DOCUMENTS")
    if s.names:
        rows = []
        for name, size in zip(s.names, s.sizes):
            title = escape(name)
            rows.append(f'<div class="file"><div class="fname" title="{title}">{title}<br>'
                        f'<small>{size/1024:.1f} KB</small></div><span class="ready">✓ Ready</span></div>')
        st.markdown('<div class="files">' + ''.join(rows) + '</div>', unsafe_allow_html=True)
        if st.button("Clear documents", use_container_width=True):
            s.sizes = []
            s.rag_backend, s.names, s.rag_messages = None, [], []
            s.version += 1
            st.rerun()
        if not st.toggle("Replace files", key=f"replace_{s.version}"):
            return
    files = st.file_uploader("Upload files",
                             type=["pdf","txt","docx"], accept_multiple_files=True,
                             key=f"files_{s.version}")
    if files and st.button("Process documents", use_container_width=True):
        try:
            with st.spinner("Indexing documents…"):
                backend = process_uploaded_files(files)
        except Exception:
            logging.exception("Document processing failed")
            st.error("Could not read this selection. Check that each file contains readable text.")
        else:
            s.rag_backend = backend
            s.sizes = [f.size for f in files]
            s.names = [Path(f.name).name for f in files]
            s.rag_messages = []
            s.version += 1
            st.rerun()
    if files and s.names:
        st.caption("Processing replaces the current documents and clears their chat.")


def message(role, body):
    if role == "user":
        st.markdown(f'<div class="ask">{escape(body)}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="byline"><span>✦</span>KnowledgeAI</div>', unsafe_allow_html=True)
        st.markdown(body)


def chat(history, answer, suggestion, placeholder):
    for role, body in history:
        message(role, body)
    typed = st.chat_input(placeholder, key="input_" + s.workspace)
    question = (typed or suggestion or "").strip()
    if question:
        message("user", question)
        try:
            with st.spinner("Looking for relevant information…"):
                body = answer(question)
                if not isinstance(body, str) or not body.strip():
                    raise ValueError("Expected a text response")
        except Exception:
            logging.exception("Question failed")
            st.error("No answer was returned. Please try again.")
            return
        history.extend([("user", question), ("assistant", body)])
        st.rerun()


def finance():
    st.markdown(
        '<div class="flow">'
        '<strong>LangGraph · Orchestrator–worker workflow</strong>'
        'The orchestrator plans the research, workers investigate in parallel, '
        'and the synthesizer combines their findings into one report.'
        '</div>',
        unsafe_allow_html=True
    )
    topic = st.chat_input(
        "Enter a company, reporting period and research question…",
        key="finance_input"
    )
    if topic and topic.strip():
        topic = topic.strip()
        message("user", topic)
        try:
            with st.spinner(
                "Planning research and combining worker findings…"
            ):
                result = get_financial_report(topic)
                if not result.get("final_report"):
                    raise ValueError("Empty report")
        except Exception:
            logging.exception("Research failed")
            st.error(
                "Research could not be completed. Please try again."
            )
            return
        s.active_report = (topic, result)
    elif s.active_report is not None:
        topic, result = s.active_report
        st.markdown(
            f'<div class="topic">{escape(topic)}</div>',
            unsafe_allow_html=True
        )
    else:
        return
    tasks = result.get("tasks", [])
    findings = result.get("completed_tasks", [])
    report, plan, workers = st.tabs([
        "Final Report",
        "Research Plan",
        "Worker Findings"
    ])
    with report:
        metrics = result.get("metrics")
        if isinstance(metrics, dict) and metrics:
            items = list(metrics.items())[:3]
        else:
            items = [
                ("Research tasks", len(tasks)),
                ("Worker findings", len(findings)),
                ("Report words", len(result["final_report"].split()))
            ]
        for column, (label, value) in zip(
            st.columns(len(items)), items
        ):
            column.metric(label, value)
        revenue = result.get("quarterly_revenue")
        if isinstance(revenue, dict) and len(revenue) > 1:
            st.subheader("Quarterly revenue")
            st.line_chart(
                {
                    "Quarter": list(revenue),
                    "Revenue": list(revenue.values())
                },
                x="Quarter",
                y="Revenue",
                color="#D4AF76",
                height=240
            )
        st.markdown(result["final_report"])
        st.caption(
            "Verify financial figures against the company's filings."
        )
    with plan:
        for i, task in enumerate(tasks, 1):
            with st.expander(f"{i} · {task.name}"):
                st.write(task.description)
    with workers:
        for i, finding in enumerate(findings, 1):
            with st.expander(f"Finding {i}"):
                st.markdown(finding)


page = s.workspace
suggestion = None
with st.sidebar:
    st.markdown('<div class="brand">✦ KnowledgeAI</div>', unsafe_allow_html=True)
    st.button("＋ New research" if page == FIN else "＋ New chat",
              on_click=new_session, use_container_width=True)
    section("WORKSPACE")
    for label, icon in zip(stack, ["description","newspaper","trending_up"]):
        st.button(label, icon=f":material/{icon}:", use_container_width=True,
                  type="primary" if label == page else "secondary",
                  on_click=setattr, args=(s, "workspace", label))
    if page == DOC:
        documents()
    elif page == NEWS:
        section("TOPICS")
        for subject in ["Markets", "Technology", "Business"]:
            if st.button(subject, use_container_width=True):
                suggestion = f"Summarize recent {subject.lower()} news with dates and source links."
    section("TECHNOLOGY")
    rows = "".join(f'<div class="stack"><b>{icon}</b>{label}</div>'
                   for icon, label in zip("◇⛓◎▤◈✧", stack[page]))
    st.markdown(rows, unsafe_allow_html=True)

heading_colors = {DOC: "#F5F1E8", NEWS: "#91C9E8", FIN: "#E8C47E"}
st.markdown(
    f'<h1 style="color:{heading_colors[page]}">{escape(page)}</h1>',
    unsafe_allow_html=True
)
if page == DOC:
    if s.rag_backend is None:
        st.subheader("Ask questions about your documents")
        st.write("Upload PDF, TXT or DOCX files in the sidebar, then select **Process documents**.")
        st.caption("Relevant excerpts are sent to Groq when you ask a question.")
    else:

        if not s.rag_messages:
            for col, text in zip(st.columns(2), ["What topics are covered?", "Which dates are mentioned?"]):
                if col.button(text, use_container_width=True):
                    suggestion = text
        chat(s.rag_messages, lambda q: get_answer(q, *s.rag_backend),
             suggestion, "Ask about your documents…")
elif page == NEWS:
    if not s.news_messages and not suggestion:
        st.subheader("What’s in the news?")
        st.write("Choose a topic in the sidebar or ask about a company, market or event.")
    chat(s.news_messages, get_news_answer, suggestion, "Ask about a company, market or event…")
else:
    finance()
