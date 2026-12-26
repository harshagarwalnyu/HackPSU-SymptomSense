"""
SymptomSense — ChatGPT-style Streamlit Frontend
Connects to the FastAPI backend at /api/process_input.
"""
import base64
import time
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
import os
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="SymptomSense AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# CUSTOM CSS — Dark theme inspired by ChatGPT
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global overrides */
    .stApp {
        background-color: #0d1117;
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit header/footer */
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #21262d;
    }

    /* Chat messages */
    .user-msg {
        background: linear-gradient(135deg, #238636 0%, #1a7f37 100%);
        color: #fff;
        padding: 14px 20px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 75%;
        margin-left: auto;
        font-size: 0.95rem;
        line-height: 1.5;
        box-shadow: 0 2px 8px rgba(35, 134, 54, 0.3);
    }

    .assistant-msg {
        background-color: #161b22;
        color: #e6edf3;
        padding: 14px 20px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
        font-size: 0.95rem;
        line-height: 1.6;
        border: 1px solid #21262d;
    }

    .assistant-msg h1, .assistant-msg h2, .assistant-msg h3 {
        color: #58a6ff;
        margin-top: 12px;
    }

    .assistant-msg code {
        background: #0d1117;
        padding: 2px 6px;
        border-radius: 4px;
        color: #79c0ff;
    }

    /* Citations */
    .citation-badge {
        display: inline-block;
        background: #21262d;
        color: #58a6ff;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.78rem;
        margin: 2px 4px;
        border: 1px solid #30363d;
    }

    /* Web Source Cards */
    .web-source {
        background: #0d1117;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 4px 0;
        font-size: 0.85rem;
    }
    .web-source a { color: #58a6ff; text-decoration: none; }
    .web-source a:hover { text-decoration: underline; }

    /* Confidence bar */
    .confidence-bar {
        height: 6px;
        border-radius: 3px;
        margin-top: 8px;
        background: #21262d;
        overflow: hidden;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 0.6s ease;
    }

    /* Follow-up chips */
    .followup-chip {
        display: inline-block;
        background: #21262d;
        color: #e6edf3;
        padding: 6px 14px;
        border-radius: 16px;
        margin: 3px 4px;
        font-size: 0.82rem;
        cursor: pointer;
        border: 1px solid #30363d;
        transition: all 0.2s;
    }
    .followup-chip:hover {
        background: #30363d;
        border-color: #58a6ff;
    }

    /* Input area */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background-color: #161b22 !important;
        color: #e6edf3 !important;
        border: 1px solid #30363d !important;
        border-radius: 12px !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #238636 0%, #2ea043 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 8px 24px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        box-shadow: 0 4px 12px rgba(46, 160, 67, 0.4);
        transform: translateY(-1px);
    }

    /* Spinner */
    .thinking-dot {
        display: inline-block;
        width: 8px; height: 8px;
        margin: 0 3px;
        background: #58a6ff;
        border-radius: 50%;
        animation: pulse 1.2s infinite ease-in-out;
    }
    .thinking-dot:nth-child(2) { animation-delay: 0.2s; }
    .thinking-dot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes pulse {
        0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }
        40% { opacity: 1; transform: scale(1.2); }
    }

    /* Warning banner */
    .warning-banner {
        background: rgba(210, 153, 34, 0.12);
        border-left: 3px solid #d29922;
        color: #e3b341;
        padding: 8px 14px;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processing" not in st.session_state:
    st.session_state.processing = False


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 SymptomSense AI")
    st.markdown("---")
    st.markdown(
        "Your **private**, AI-powered medical assistant.\n\n"
        "Ask about symptoms, upload medical images, "
        "and get well-sourced health insights."
    )
    st.markdown("---")

    # API URL override
    api_override = st.text_input(
        "API Endpoint",
        value=API_URL,
        help="Override the backend API URL if running remotely.",
    )
    if api_override:
        API_URL = api_override.rstrip("/")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("⚠️ For informational purposes only. Always consult a healthcare professional.")


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def call_api(text_query: str, image_b64: str | None = None) -> dict:
    """POST to /api/process_input and return the JSON response."""
    payload = {}
    if text_query:
        payload["text_query"] = text_query
    if image_b64:
        payload["image_base64"] = image_b64

    resp = requests.post(
        f"{API_URL}/api/process_input",
        json=payload,
        timeout=300,  # DeepSeek-R1 on CPU can be slow
    )
    resp.raise_for_status()
    return resp.json()


def esc(value) -> str:
    """Neutralise raw HTML from the model, web results or the user."""
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


def render_message(role: str, content: dict | str):
    """Render a chat message bubble."""
    if role == "user":
        if isinstance(content, dict):
            text = content.get("text", "")
            has_img = content.get("has_image", False)
            display = text or ""
            if has_img:
                display += " 📎 *[image attached]*"
        else:
            display = content
        st.markdown(f'<div class="user-msg">{esc(display)}</div>', unsafe_allow_html=True)
    else:
        # Assistant message
        if isinstance(content, str):
            st.markdown(f'<div class="assistant-msg">{esc(content)}</div>', unsafe_allow_html=True)
            return

        answer = content.get("answer", "")
        citations = content.get("citations", [])
        web_sources = content.get("web_sources", [])
        warnings = content.get("warnings", [])
        follow_ups = content.get("follow_up", [])
        confidence = content.get("confidence_profile", {})

        # Main answer
        st.markdown(f'<div class="assistant-msg">{esc(answer)}</div>', unsafe_allow_html=True)

        # Warnings
        for w in warnings:
            st.markdown(f'<div class="warning-banner">⚠️ {esc(w)}</div>', unsafe_allow_html=True)

        # Confidence
        if confidence:
            level = confidence.get("confidence_level", "medium")
            score = confidence.get("overall_confidence", 0)
            color_map = {"high": "#238636", "medium": "#d29922", "low": "#da3633"}
            color = color_map.get(level, "#d29922")
            st.markdown(
                f'<div class="confidence-bar">'
                f'<div class="confidence-fill" style="width:{score*100:.0f}%; background:{color};"></div>'
                f'</div>'
                f'<span style="color:#8b949e; font-size:0.78rem;">Confidence: {score*100:.0f}% ({level})</span>',
                unsafe_allow_html=True,
            )

        # Citations
        if citations:
            badges = "".join(
                f'<span class="citation-badge">📄 {esc(c.get("label", c) if isinstance(c, dict) else c)}</span>'
                for c in citations
            )
            st.markdown(f"<div style='margin:6px 0;'>{badges}</div>", unsafe_allow_html=True)

        # Web sources
        if web_sources:
            with st.expander("🌐 Web Sources", expanded=False):
                for ws in web_sources:
                    title = ws.get("title", "")
                    url = ws.get("url", "#")
                    if not url.startswith(("http://", "https://")):
                        url = "#"
                    snippet = ws.get("snippet", "")
                    st.markdown(
                        f'<div class="web-source">'
                        f'<a href="{esc(url)}" target="_blank">{esc(title)}</a><br/>'
                        f'<span style="color:#8b949e;">{esc(snippet)}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # Follow-ups
        if follow_ups:
            chips = "".join(f'<span class="followup-chip">{esc(f)}</span>' for f in follow_ups)
            st.markdown(f"<div style='margin:8px 0;'>{chips}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MAIN CHAT AREA
# ---------------------------------------------------------------------------
st.markdown(
    "<h1 style='text-align: center; color: #e6edf3; margin: 0.5em 0 0;'>"
    "🩺 SymptomSense</h1>"
    "<p style='text-align: center; color: #8b949e; margin-bottom: 1.5em;'>"
    "AI-Powered Medical Assistant</p>",
    unsafe_allow_html=True,
)

# Render chat history
for msg in st.session_state.messages:
    render_message(msg["role"], msg["content"])

# ---------------------------------------------------------------------------
# INPUT AREA
# ---------------------------------------------------------------------------
col_input, col_img, col_send = st.columns([6, 1, 1])

with col_input:
    user_text = st.text_input(
        "Ask a medical question…",
        key="user_input",
        label_visibility="collapsed",
        placeholder="Describe your symptoms or ask a medical question…",
    )

with col_img:
    uploaded_file = st.file_uploader(
        "📎",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
        key="img_upload",
    )

with col_send:
    send_clicked = st.button("Send ➤", use_container_width=True)


# ---------------------------------------------------------------------------
# PROCESS INPUT
# ---------------------------------------------------------------------------
if send_clicked and (user_text or uploaded_file):
    image_b64 = None
    has_image = False
    if uploaded_file:
        raw = uploaded_file.read()
        mime = uploaded_file.type or "image/png"
        image_b64 = f"data:{mime};base64,{base64.b64encode(raw).decode()}"
        has_image = True

    # Add user message
    user_display = {"text": user_text or "", "has_image": has_image}
    st.session_state.messages.append({"role": "user", "content": user_display})

    # Show thinking indicator
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown(
            '<div class="assistant-msg">'
            '<span class="thinking-dot"></span>'
            '<span class="thinking-dot"></span>'
            '<span class="thinking-dot"></span>'
            ' Analyzing…</div>',
            unsafe_allow_html=True,
        )

        try:
            t0 = time.time()
            result = call_api(user_text, image_b64)
            elapsed = time.time() - t0

            thinking.empty()
            st.session_state.messages.append({"role": "assistant", "content": result})
            st.rerun()
        except requests.exceptions.ConnectionError:
            thinking.empty()
            st.error("❌ Cannot connect to the backend API. Is the server running?")
        except requests.exceptions.Timeout:
            thinking.empty()
            st.error("⏳ Request timed out. The server may be under heavy load.")
        except Exception as e:
            thinking.empty()
            st.error(f"❌ Error: {str(e)}")

# Empty state
if not st.session_state.messages:
    st.markdown(
        "<div style='text-align:center; margin-top:2em;'>"
        "<p style='color:#8b949e; font-size:1.1rem;'>👋 Welcome to SymptomSense!</p>"
        "<p style='color:#6e7681; font-size:0.9rem;'>Try asking:</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    suggestions = [
        "What are the symptoms of the flu?",
        "My child has a fever and rash — what could it be?",
        "What's the difference between a cold and COVID-19?",
        "I've been having persistent headaches — should I be concerned?",
    ]
    cols = st.columns(2)
    for i, s in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(s, key=f"sug_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": {"text": s, "has_image": False}})
                with st.spinner("Thinking…"):
                    try:
                        result = call_api(s)
                        st.session_state.messages.append({"role": "assistant", "content": result})
                    except Exception as e:
                        st.session_state.messages.append({"role": "assistant", "content": f"Error: {e}"})
                st.rerun()
