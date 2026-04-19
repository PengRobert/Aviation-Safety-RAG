"""
app.py — Aviation Safety RAG + Narrative to Taxonomy
Usage: streamlit run app.py
"""

import os
import streamlit as st
from rag import build_rag_chain, ask, classify_narrative, get_classifier

st.set_page_config(
    page_title="Aviation Safety AI Assistant",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Aviation Safety AI Assistant")

tab1, tab2 = st.tabs(["💬 Knowledge Q&A", "🔍 Narrative → Taxonomy"])

@st.cache_resource
def load_chain():
    return build_rag_chain()

# Fix #4: Classifier loaded via @st.cache_resource, consistent with chain caching
@st.cache_resource
def load_classifier():
    return get_classifier()

# Auto-build vectorstore on first deploy (e.g. Streamlit Cloud)
if not os.path.exists("vectorstore"):
    with st.spinner("Building knowledge base — this takes ~2 min on first run..."):
        from ingest import ingest
        ingest()

try:
    chain_tuple = load_chain()
except Exception as e:
    st.error(f"**Failed to load knowledge base:** {e}")
    st.stop()

# Pre-warm the classifier (sets module-level global via get_classifier())
load_classifier()

# ══════════════════════════════════════════════════════════════
# TAB 1 — Knowledge Q&A
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown("Ask questions about aviation safety standards, SMS frameworks, and ICAO guidelines.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Fix #6: Replay sources from session state alongside message history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📄 Source documents"):
                    seen = set()
                    for src in msg["sources"]:
                        if src not in seen:
                            st.write(f"- `{src}`")
                            seen.add(src)

    if question := st.chat_input("Ask about aviation safety...", key="qa_input"):
        st.session_state.messages.append({"role": "user", "content": question, "sources": []})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            # Fix #5: Error handling around API call
            try:
                with st.spinner("Searching documents..."):
                    answer, sources = ask(chain_tuple, question)
                st.write(answer)
                source_paths = []
                if sources:
                    with st.expander("📄 Source documents"):
                        seen = set()
                        for doc in sources:
                            src = doc.metadata.get("source", "unknown")
                            if src not in seen:
                                st.write(f"- `{src}`")
                                seen.add(src)
                                source_paths.append(src)
            except Exception as e:
                answer = f"Error retrieving answer: {e}"
                source_paths = []
                st.error(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": source_paths,
        })

# ══════════════════════════════════════════════════════════════
# TAB 2 — Narrative to Taxonomy
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Incident Narrative → ICAO Taxonomy Classification")
    st.markdown(
        "Paste a free-text aviation incident narrative. "
        "The AI will classify it into the ICAO occurrence category "
        "and retrieve relevant SOPs."
    )

    with st.expander("💡 Example narratives to try"):
        st.markdown("""
- *"During final approach, the crew received a GPWS warning. The aircraft was descending rapidly toward terrain. The crew initiated a go-around immediately."*
- *"A flock of birds was ingested into the left engine during takeoff roll. The engine surged and the crew rejected the takeoff."*
- *"Passenger reported smoke smell from the overhead bin. Cabin crew found a smouldering laptop battery."*
- *"The aircraft experienced severe clear air turbulence at FL350. Three passengers were injured."*
- *"During landing rollout the aircraft veered off the runway due to a blown main gear tire."*
        """)

    narrative = st.text_area(
        "Paste incident narrative here:",
        height=150,
        placeholder="e.g. During approach the crew received terrain warnings and initiated a go-around..."
    )

    if st.button("🔍 Classify & Find Relevant SOPs", type="primary"):
        if not narrative.strip():
            st.warning("Please enter an incident narrative first.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🏷️ Classification Result")
                # Fix #5: Error handling around classifier call
                try:
                    with st.spinner("Classifying narrative..."):
                        classification = classify_narrative(narrative)

                    top = classification[0]
                    st.success(f"**Primary Category:** {top['label']}")
                    st.metric("Confidence", f"{top['score']:.1%}")

                    st.markdown("**All category scores:**")
                    for item in classification:
                        score = item['score']
                        bar_color = "🟢" if score > 0.3 else "🟡" if score > 0.1 else "🔴"
                        st.write(f"{bar_color} `{item['label']}` — {score:.1%}")
                except Exception as e:
                    st.error(f"Classification failed: {e}")
                    st.stop()

            with col2:
                st.markdown("#### 📋 Relevant SOPs & Procedures")
                # Fix #5: Error handling around RAG call
                # Fix #7: Use full narrative (no 200-char truncation)
                try:
                    with st.spinner("Searching knowledge base..."):
                        search_query = f"{top['label']} {narrative}"
                        answer, sources = ask(chain_tuple, f"What procedures apply to: {search_query}")
                    st.write(answer)
                    if sources:
                        with st.expander("📄 Source documents"):
                            seen = set()
                            for doc in sources:
                                src = doc.metadata.get("source", "unknown")
                                if src not in seen:
                                    st.write(f"- `{src}`")
                                    seen.add(src)
                except Exception as e:
                    st.error(f"SOP retrieval failed: {e}")
