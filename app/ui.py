import requests
import streamlit as st

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="UniBox • Somaiya Vidyavihar University AI Portal",
    page_icon="https://www.somaiya.edu.in/assets/default_asset/img/somiaya-vidyavihar-logo.svg",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom Styling mirroring Somaiya Vidyavihar & K.J. Somaiya Engineering aesthetic
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Marcellus&family=Fira+Sans:wght@300;400;500;600;700&display=swap');

:root {
    --somaiya-crimson: #b7202e;
    --somaiya-crimson-dark: #8c1420;
    --somaiya-bright-red: #ED1C24;
    --somaiya-navy: #002B49;
    --somaiya-gold: #c29953;
    --somaiya-light-bg: #fafbfc;
    --text-primary: #23282D;
    --text-muted: #5F6B7A;
    --border-light: #e2e8f0;
}

html, body, [class*="css"], .stApp {
    margin: 0;
    padding: 0;
    font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
    background-color: #fafbfc;
}

header[data-testid="stHeader"] {
    display: none !important;
}

/* FULL WIDTH & ELIMINATE UNWANTED PADDING */
.block-container {
    padding-top: 0rem !important;
    padding-bottom: 0rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
    width: 100% !important;
}

/* Remove default gap between Streamlit elements */
div[data-testid="stVerticalBlock"] > div {
    gap: 0.5rem !important;
}

/* Top utility bar matching Somaiya portal */
.top-utility-bar {
    background: #1e2229;
    color: #e2e8f0;
    padding: 6px 28px;
    font-size: 0.8rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid var(--somaiya-crimson);
    margin-left: -2rem;
    margin-right: -2rem;
    margin-bottom: 0.75rem;
}

.utility-links {
    display: flex;
    gap: 20px;
    align-items: center;
}

.utility-links a {
    color: #cbd5e1;
    text-decoration: none;
    font-weight: 500;
}
.utility-links a:hover {
    color: #ffffff;
}

.accreditation-pill {
    background: #002B49;
    color: #ffffff;
    padding: 2px 10px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 700;
    border-left: 3px solid var(--somaiya-crimson);
}

/* Somaiya Official Institution Branding Header */
.somaiya-main-header {
    background: #ffffff;
    border-radius: 10px;
    padding: 12px 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.04);
    border: 1px solid #edf2f7;
    margin-bottom: 0.5rem;
    width: 100%;
}

.header-brand-box {
    display: flex;
    align-items: center;
    gap: 20px;
}

.somaiya-crest-img {
    height: 50px;
    object-fit: contain;
}

.divider-line {
    width: 2px;
    height: 42px;
    background: #e2e8f0;
}

.brand-text-block {
    display: flex;
    flex-direction: column;
}

.brand-main-title {
    font-family: 'Marcellus', serif;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--somaiya-crimson);
    letter-spacing: 0.5px;
    line-height: 1.15;
}

.brand-sub-title {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #475569;
}

.ai-engine-badge {
    background: linear-gradient(135deg, #fdf2f4, #fff);
    border: 1px solid #fed7dc;
    color: var(--somaiya-crimson);
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 8px;
}
.ai-dot {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    box-shadow: 0 0 10px #10b981;
}

/* COMPACT CENTER STAGE HERO (No dead white space) */
.hero-stage {
    text-align: center;
    padding: 0.25rem 1rem 0.2rem 1rem;
    max-width: 1200px;
    margin: 0 auto;
}

.hero-supertitle {
    display: inline-block;
    color: var(--somaiya-crimson);
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    background: #fdf2f4;
    padding: 3px 14px;
    border-radius: 20px;
    margin-bottom: 0.35rem;
}

.hero-headline {
    font-family: 'Marcellus', Georgia, serif;
    font-size: 2.3rem;
    font-weight: 700;
    color: #1e293b;
    line-height: 1.15;
    margin-top: 0;
    margin-bottom: 0.35rem;
    white-space: nowrap;
}

.hero-headline span {
    color: var(--somaiya-crimson);
}

.hero-description {
    font-size: 1.05rem;
    color: #64748b;
    line-height: 1.4;
    margin-top: 0;
    margin-bottom: 0.75rem;
}

/* ========================================================
   TIGHT INTEGRATED GLOW SEARCH CONTAINER
   ======================================================== */
.search-glow-pod {
    background: transparent;
    padding: 0;
    margin: 0.25rem auto 0.75rem auto;
    max-width: 950px;
    width: 100%;
}

div[data-testid="stForm"] {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    width: 100% !important;
}

div[data-testid="stTextInput"] > div > div > input {
    font-size: 1.15rem !important;
    padding: 16px 26px !important;
    border-radius: 50px !important;
    border: 3px solid #b7202e !important;
    background: #ffffff !important;
    color: #1e293b !important;
    box-shadow: 0 0 25px rgba(237, 28, 36, 0.32), 0 6px 18px rgba(183, 32, 46, 0.12) !important;
    min-height: 84px !important;
    box-shadow: 0 4px 8px rgba(130, 16, 33, 0.2) !important;
    transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
}

div[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #ed1c24 !important;
    box-shadow: 0 0 40px rgba(237, 28, 36, 0.55), 0 8px 24px rgba(183, 32, 46, 0.2) !important;
}

/* GLOWING ACTION BUTTON */
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #ed1c24 0%, #b7202e 100%) !important;
    color: #ffffff !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    padding: 14px 30px !important;
    border-radius: 50px !important;
    border: none !important;
    box-shadow: 0 0 25px rgba(237, 28, 36, 0.5), 0 4px 15px rgba(183, 32, 46, 0.35) !important;
    letter-spacing: 0.5px !important;
    transition: all 0.25s ease !important;
}

div[data-testid="stButton"] > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 0 40px rgba(237, 28, 36, 0.75), 0 6px 20px rgba(183, 32, 46, 0.5) !important;
}

/* Secondary Button (Clear Chat) */
div[data-testid="stButton"] > button[kind="secondary"] {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: var(--somaiya-crimson) !important;
    color: var(--somaiya-crimson) !important;
    background: #fdf2f4 !important;
}

/* Message styling */
.user-query-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 6px solid #002B49;
    padding: 16px 22px;
    border-radius: 10px;
    margin-bottom: 0.8rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

.assistant-response-card {
    background: #ffffff;
    border: 1px solid #fee2e2;
    border-left: 6px solid var(--somaiya-crimson);
    padding: 22px 28px;
    border-radius: 12px;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 16px rgba(183, 32, 46, 0.05);
    line-height: 1.75;
}

.source-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    color: #334155;
    padding: 5px 12px;
    border-radius: 6px;
    font-size: 0.82rem;
    font-weight: 500;
    margin: 4px;
}

/* Somaiya Authentic Footer Section */
.somaiya-footer-wrapper {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
    margin-left: 0 !important;
    margin-right: 0 !important;
    background: #ffffff;
    border-top: 1px solid #eaeaea;
    width: 100% !important;
}
    margin-top: 3rem;
    margin-left: -2rem;
    margin-right: -2rem;
    background: #ffffff;
    border-top: 1px solid #eaeaea;
    width: calc(100% + 4rem);
}

.footer-top-links {
    display: flex;
    justify-content: center;
    gap: 28px;
    padding: 20px 16px 10px 16px;
    font-size: 0.9rem;
    color: #475569;
}
.footer-top-links a {
    color: #475569;
    text-decoration: none;
    font-weight: 500;
}
.footer-top-links a:hover {
    color: var(--somaiya-crimson);
}

.footer-social-icons {
    display: flex;
    justify-content: center;
    gap: 22px;
    padding: 8px 0 14px 0;
}
.footer-social-icons a {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    color: #333333;
    font-size: 1.15rem;
    text-decoration: none;
    transition: transform 0.2s, color 0.2s;
}
.footer-social-icons a:hover {
    color: var(--somaiya-crimson);
    transform: translateY(-2px);
}

.footer-disclaimers {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 24px;
    padding-bottom: 20px;
    font-size: 0.82rem;
    color: #64748b;
}
.footer-disclaimers a {
    color: #64748b;
    text-decoration: none;
}
.footer-disclaimers a:hover {
    color: var(--somaiya-crimson);
}

/* SIGNATURE DUAL-TONE SOMAIYA RED BOTTOM BAR */
.somaiya-red-footer-bar {
    width: 100%;
    height: 48px;
    display: flex;
    position: relative;
    overflow: hidden;
}

.red-bar-bright {
    width: 20%;
    background-color: #ED1C24;
    height: 100%;
}

.red-bar-dark {
    width: 80%;
    background-color: #B7202E;
    height: 100%;
    position: relative;
}

.red-bar-dark::after {
    content: '';
    position: absolute;
    right: 0;
    top: -24px;
    width: 80px;
    height: 24px;
    background-color: #B7202E;
}
</style>
""", unsafe_allow_html=True)

# Top Bar (somaiya.edu style)
st.markdown("""
<div class="top-utility-bar">
    <div class="utility-links">
        <span class="accreditation-pill">NAAC A+ ACCREDITED</span>
        <a href="https://www.somaiya.edu.in/en/" target="_blank">somaiya.edu</a>
        <a href="https://kjsce.somaiya.edu/en/" target="_blank">K.J. Somaiya Engineering</a>
        <a href="https://kjsce.somaiya.edu/en/students-council/" target="_blank">Student Council</a>
        <a href="https://kjsce.somaiya.edu/en/ranking/" target="_blank">Rankings</a>
    </div>
    <div style="font-weight: 600; color: #cbd5e1;">
        Somaiya Vidyavihar University Official Assistant
    </div>
</div>
""", unsafe_allow_html=True)

# Main Branding Header with Official Logos
st.markdown("""
<div class="somaiya-main-header">
    <div class="header-brand-box">
        <img src="https://www.somaiya.edu.in/assets/default_asset/img/somiaya-vidyavihar-logo.svg" alt="Somaiya Logo" class="somaiya-crest-img"/>
        <div class="divider-line"></div>
        <img src="https://kjsce.somaiya.edu/assets/kjsce/img/newlogo/kjsce-formerly.svg" alt="KJSCE Logo" class="somaiya-crest-img" style="height: 44px;"/>
        <div class="divider-line"></div>
        <div class="brand-text-block">
            <span class="brand-main-title">UniBox Intelligence</span>
            <span class="brand-sub-title">Somaiya Campus Knowledge Engine</span>
        </div>
    </div>
    <div class="ai-engine-badge">
        <div class="ai-dot"></div>
        <span>Gemini AI Active</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Session States
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# Center Stage Hero Section
st.markdown("""
<div class="hero-stage">
    <span class="hero-supertitle">AI-Powered Campus Assistant</span>
    <h1 class="hero-headline">What would you like to know about <span>Somaiya</span>?</h1>
    <p class="hero-description">
        Ask anything regarding admissions, departments, committee functions, fee guidelines, or grievance procedures.
    </p>
</div>
""", unsafe_allow_html=True)

# ========================================================
# PROMINENT CENTER GLOW SEARCH BAR (Tightened Layout)
# ========================================================
st.markdown('<div class="search-glow-pod">', unsafe_allow_html=True)
with st.form("search_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        search_query = st.text_input(
            label="Search Somaiya University",
            placeholder="🔍 Ask any question (e.g. 'Admission committee rules', 'How to raise grievance?')...",
            label_visibility="collapsed",
            key="center_search_input"
        )
    with col_btn:
        search_clicked = st.form_submit_button("Search AI ➔", use_container_width=True, type="primary")
st.markdown('</div>', unsafe_allow_html=True)

# Suggested Inquiries Quick Chips
st.markdown("<p style='text-align: center; font-size: 0.8rem; font-weight: 700; color: #64748b; margin-top: 4px; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 1px;'>Popular Inquiries</p>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    if st.button("📋 Admission Committee", use_container_width=True):
        st.session_state.pending_query = "What is the role and responsibilities of the Admission Committee?"
with c2:
    if st.button("💰 Finance Committee", use_container_width=True):
        st.session_state.pending_query = "What matters are handled by the Finance Committee?"
with c3:
    if st.button("⚖️ Student Grievance Filing", use_container_width=True):
        st.session_state.pending_query = "How can a student file a grievance under university guidelines?"
with c4:
    if st.button("🏆 KJSCE Campus & Rankings", use_container_width=True):
        st.session_state.pending_query = "Provide a summary of the Somaiya campus, engineering school, and accreditation."

st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)

# Conversation Display
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="user-query-card">
            <div style="font-size: 0.78rem; font-weight: 700; color: #002B49; text-transform: uppercase; margin-bottom: 4px; display: flex; align-items: center; gap: 6px;">
                <span>👤</span> You Asked
            </div>
            <div style="font-size: 1.12rem; font-weight: 500; color: #1e293b;">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="assistant-response-card">
            <div style="font-size: 0.78rem; font-weight: 700; color: #b7202e; text-transform: uppercase; margin-bottom: 8px; display: flex; align-items: center; gap: 6px;">
                <span>🏛️</span> Somaiya UniBox Intelligence
            </div>
            <div style="font-size: 1.05rem; color: #23282D; line-height: 1.8;">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)
        if msg.get("sources"):
            with st.expander("📌 Verified Document Sources"):
                for s in msg["sources"]:
                    st.markdown(f'<span class="source-badge">📄 {s.get("source", "PDF")} (Chunk #{s.get("chunk_index", 0)})</span>', unsafe_allow_html=True)

# Query Execution Logic
query_to_run = None
if st.session_state.pending_query:
    query_to_run = st.session_state.pending_query
    st.session_state.pending_query = None
elif search_clicked and search_query.strip():
    query_to_run = search_query.strip()

if query_to_run:
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": query_to_run})

    with st.spinner("🔍 Consulting Somaiya Knowledge Base & Documents..."):
        try:
            resp = requests.post(
                f"{API_BASE_URL}/chat",
                json={"question": query_to_run, "history": history_payload},
                timeout=120,
            )

            if resp.status_code == 200:
                result = resp.json()
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.get("answer", "No answer found."),
                    "sources": result.get("sources", []),
                })
            elif resp.status_code == 503:
                err_detail = resp.json().get("detail", "GEMINI_API_KEY required.")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ **AI Service Notice:** {err_detail}\n\nPlease check your `GEMINI_API_KEY` in the `.env` file.",
                    "sources": [],
                })
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ Request failed: {resp.text}",
                    "sources": [],
                })
        except requests.exceptions.ConnectionError:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "⚠️ Could not connect to the backend server at port 8000. Please ensure `uvicorn` is running.",
                "sources": [],
            })
        except Exception as ex:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"An error occurred: {ex}",
                "sources": [],
            })

    st.rerun()

# Controls bar
if len(st.session_state.messages) > 0:
    st.markdown("<br/>", unsafe_allow_html=True)
    c_btn, _ = st.columns([3, 7])
    with c_btn:
        if st.button("🔄 Clear & New Inquiry", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.rerun()

# ========================================================
# SOMAIYA OFFICIAL FOOTER & DUAL-TONE RED BOTTOM BAR
# ========================================================
st.markdown("""
<div class="somaiya-footer-wrapper">
    <div class="footer-top-links">
        <a href="https://somaiya.edu/en/about" target="_blank">Somaiya by the Numbers</a>
        <a href="https://somaiya.edu/en/history" target="_blank">History</a>
        <a href="https://kjsce.somaiya.edu/en/ranking/" target="_blank">Accreditations</a>
        <a href="https://somaiya.edu/en/awards" target="_blank">Awards</a>
        <a href="https://somaiya.edu/en/research" target="_blank">Research</a>
    </div>
    <div class="footer-social-icons">
        <a href="https://www.facebook.com/SomaiyaVidyavihar/" target="_blank" title="Facebook">📘</a>
        <a href="https://twitter.com/Somaiya_SVU/" target="_blank" title="X">𝕏</a>
        <a href="https://instagram.com/somaiyatrust/" target="_blank" title="Instagram">📷</a>
        <a href="https://www.youtube.com/c/SomaiyaVidyavihar-Mumbai" target="_blank" title="YouTube">▶️</a>
    </div>
    <div class="footer-disclaimers">
        <a href="https://somaiya.edu/en/terms-and-conditions/" target="_blank">Terms & Conditions</a>
        <a href="https://somaiya.edu/en/privacy-policy/" target="_blank">Privacy Policy</a>
        <a href="https://somaiya.edu/en/disclaimer/" target="_blank">Disclaimer</a>
        <span>&copy; 2026 Somaiya Vidyavihar</span>
    </div>
    <div class="somaiya-red-footer-bar">
        <div class="red-bar-bright"></div>
        <div class="red-bar-dark"></div>
    </div>
</div>
""", unsafe_allow_html=True)
