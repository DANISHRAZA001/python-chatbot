"""
App.py
------
Streamlit Chat UI — Python RAG Chatbot
Run with: streamlit run App.py

Requirements:
    pip install streamlit
"""

import streamlit as st
from Chatbot import ask

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Python Chatbot",
    page_icon  = "🐍",
    layout     = "centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
    <style>
        /* Main background */
        .stApp { background-color: #0e1117; }

        /* Title */
        .title {
            text-align: center;
            font-size: 2.2rem;
            font-weight: 700;
            color: #f9f9f9;
            margin-bottom: 0;
        }
        .subtitle {
            text-align: center;
            font-size: 1rem;
            color: #888;
            margin-bottom: 2rem;
        }

        /* Chat messages */
        .user-bubble {
            background-color: #1f6feb;
            color: white;
            padding: 12px 16px;
            border-radius: 18px 18px 4px 18px;
            margin: 8px 0;
            max-width: 80%;
            margin-left: auto;
            font-size: 0.95rem;
        }
        .bot-bubble {
            background-color: #1e2530;
            color: #e6edf3;
            padding: 12px 16px;
            border-radius: 18px 18px 18px 4px;
            margin: 8px 0;
            max-width: 85%;
            font-size: 0.95rem;
            border: 1px solid #30363d;
        }
        .avatar {
            font-size: 1.3rem;
            margin-bottom: 2px;
        }

        /* Input box */
        .stTextInput > div > div > input {
            background-color: #1e2530;
            color: #e6edf3;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 12px;
        }

        /* Send button */
        .stButton > button {
            background-color: #1f6feb;
            color: white;
            border: none;
            border-radius: 10px;
            padding: 10px 24px;
            font-weight: 600;
            width: 100%;
        }
        .stButton > button:hover {
            background-color: #388bfd;
        }

        /* Clear button */
        .clear-btn > button {
            background-color: #21262d !important;
            color: #e6edf3 !important;
            border: 1px solid #30363d !important;
        }

        /* Divider */
        hr { border-color: #30363d; }

        /* Code blocks */
        code {
            background-color: #161b22;
            color: #79c0ff;
            padding: 2px 6px;
            border-radius: 4px;
        }
        pre {
            background-color: #161b22 !important;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 12px;
        }
    </style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="title">🐍 Python Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Ask me anything about Python programming!</div>', unsafe_allow_html=True)
st.markdown("---")


# ── Session state — stores chat history ──────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Welcome message on first load
if len(st.session_state.messages) == 0:
    st.session_state.messages.append({
        "role":    "assistant",
        "content": "👋 Hello! I'm your Python tutor. Ask me anything about Python — variables, loops, functions, OOP, and more!"
    })


# ── Display chat history ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
            <div style="text-align:right">
                <div class="avatar">👤</div>
                <div class="user-bubble">{msg["content"]}</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div style="text-align:left">
                <div class="avatar">🐍</div>
                <div class="bot-bubble">{msg["content"]}</div>
            </div>
        """, unsafe_allow_html=True)


# ── Input area ────────────────────────────────────────────────────────────────
st.markdown("---")
col1, col2 = st.columns([5, 1])

with col1:
    user_input = st.text_input(
        label       = "message",
        placeholder = "e.g. What is a list in Python?",
        label_visibility = "collapsed",
        key         = "user_input",
    )

with col2:
    send = st.button("Send 🚀")


# ── Handle send ───────────────────────────────────────────────────────────────
if send and user_input.strip():

    # Add user message to history
    st.session_state.messages.append({
        "role":    "user",
        "content": user_input.strip(),
    })

    # Get answer from RAG pipeline
    with st.spinner("🤔 Thinking..."):
        try:
            answer = ask(user_input.strip())
        except Exception as e:
            answer = f"❌ Sorry, something went wrong: {str(e)}"

    # Add bot response to history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
    })

    # Rerun to update chat display
    st.rerun()


# ── Clear chat button ─────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
with st.container():
    st.markdown('<div class="clear-btn">', unsafe_allow_html=True)
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# ── Sidebar — tips ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 💡 Example Questions")
    st.markdown("""
- What is a list in Python?
- How do for loops work?
- What is a dictionary?
- Explain OOP in Python
- What are lambda functions?
- How does exception handling work?
- What is the difference between list and tuple?
- How do you read a file in Python?
- What is recursion?
- How do decorators work?
    """)
    st.markdown("---")
    st.markdown("### ⚡ Powered by")
    st.markdown("🔍 **Pinecone** — Vector Search")
    st.markdown("🧠 **Groq** — LLM (Llama 3.1)")
    st.markdown("🤖 **RAG** — Retrieval Augmented Generation")
