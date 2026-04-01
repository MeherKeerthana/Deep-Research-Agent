import streamlit as st
from research_graph import run_research
from pdf_generator import generate_pdf
from scorer import score_paper
from dotenv import load_dotenv
import os

load_dotenv()

# ── API key check ─────────────────────────────────────────────────────────────
if not os.getenv("TAVILY_API_KEY"):
    st.error(
        "⚠️ **TAVILY_API_KEY** not found in your `.env` file.  \n"
        "Get a free key at [app.tavily.com](https://app.tavily.com) and add:  \n"
        "`TAVILY_API_KEY=tvly-xxxxxxxxxxxx`"
    )
    st.stop()

st.set_page_config(page_title="Deep Research AI Agent", layout="wide")
st.title("📄 Deep Research AI Agent")

topic = st.text_input("Enter Research Topic")

if st.button("Generate Research Paper"):

    # ── Step 1: Run research pipeline ────────────────────────────────────────
    with st.spinner("🔍 Planning, researching & writing... (this may take a few minutes)"):
        result = run_research(topic)

    paper        = result["report"]
    final_report = result["final_report"]
    url_target   = result.get("url_target", "?")
    scraped_urls = result.get("scraped_urls", [])

    from scraper import PRIORITY_DOMAINS, _domain_priority
    priority_count = sum(1 for u in scraped_urls if _domain_priority(u) < len(PRIORITY_DOMAINS))
    general_count  = len(scraped_urls) - priority_count
    st.info(
        f"🌐 Scraped **{len(scraped_urls)} sources** (target: {url_target}) — "
        f"🎓 {priority_count} academic (arxiv, IEEE, PubMed…) + "
        f"🔍 {general_count} general web"
    )
    final_text  = paper + "\n\nReferences\n\n" + final_report

    # ── Step 2: Generate PDF ──────────────────────────────────────────────────
    with st.spinner("📝 Generating PDF..."):
        file = generate_pdf(topic, final_text)

    st.success("✅ Research Paper Generated!")

    st.download_button(
        label="⬇️ Download PDF",
        data=open(file, "rb"),
        file_name="research_paper.pdf",
        mime="application/pdf"
    )

    # ── Step 3: Score the paper ───────────────────────────────────────────────
    with st.spinner("🧮 Scoring the paper..."):
        scores = score_paper(topic, final_text)

    st.divider()
    st.subheader("📊 Paper Quality Score")

    overall = scores.get("overall", 0)

    # Colour the overall badge
    if overall >= 80:
        badge_color = "green"
    elif overall >= 60:
        badge_color = "orange"
    else:
        badge_color = "red"

    st.markdown(
        f"### Overall Score: "
        f"<span style='color:{badge_color}; font-size:2rem; font-weight:bold'>"
        f"{overall} / 100</span>",
        unsafe_allow_html=True
    )

    st.markdown(f"> {scores.get('summary', '')}")

    st.divider()

    # Four dimension cards
    dims = [
        ("📚 Content Quality",        "content_quality",  "Depth, accuracy & relevance"),
        ("🏗️ Structure & Formatting", "structure",        "Headings, flow & organisation"),
        ("✍️ Language & Grammar",     "language_grammar", "Clarity, tone & grammar"),
        ("✅ Completeness",            "completeness",     "Coverage of all key aspects"),
    ]

    col1, col2 = st.columns(2)
    cols = [col1, col2, col1, col2]

    for (label, key, subtitle), col in zip(dims, cols):
        dim = scores.get(key, {})
        dim_score   = dim.get("score", 0)
        dim_feedback = dim.get("feedback", "")

        with col:
            st.markdown(f"**{label}**  \n_{subtitle}_")
            st.progress(dim_score / 25)
            st.markdown(
                f"**{dim_score} / 25** — {dim_feedback}"
            )
            st.write("")

    # ── Preview ───────────────────────────────────────────────────────────────
    st.divider()
    with st.expander("📄 Paper Preview"):
        st.text_area("Full text", final_text, height=500, label_visibility="collapsed")

    with st.expander("📎 References"):
        st.write(final_report)
