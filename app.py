"""
app.py — Aviation Safety RAG + Narrative to Taxonomy
Usage: streamlit run app.py
"""

import streamlit as st
from rag import build_rag_chain, ask, classify_narrative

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

chain_tuple = load_chain()

# ══════════════════════════════════════════════════════════════
# TAB 1 — Knowledge Q&A
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown("Ask questions about aviation safety standards, SMS frameworks, and ICAO guidelines.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ask about aviation safety...", key="qa_input"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                answer, sources = ask(chain_tuple, question)
            st.write(answer)
            if sources:
                with st.expander("📄 Source documents"):
                    seen = set()
                    for doc in sources:
                        src = doc.metadata.get("source", "unknown")
                        if src not in seen:
                            st.write(f"- `{src}`")
                            seen.add(src)

        st.session_state.messages.append({"role": "assistant", "content": answer})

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

            with col2:
                st.markdown("#### 📋 Relevant SOPs & Procedures")
                with st.spinner("Searching knowledge base..."):
                    search_query = f"{top['label']} {narrative[:200]}"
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
