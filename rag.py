"""
rag.py — RAG engine + Narrative to Taxonomy classifier
"""

import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from transformers import pipeline

load_dotenv()

VECTOR_DIR  = "vectorstore"
EMBED_MODEL = "all-MiniLM-L6-v2"

# ICAO taxonomy categories from REF-TAX-005
ICAO_CATEGORIES = [
    "CAT-01: AIRPROX / NEAR COLLISION",
    "CAT-02: CONTROLLED FLIGHT INTO TERRAIN (CFIT)",
    "CAT-03: FIRE OR SMOKE",
    "CAT-04: LOSS OF CONTROL IN FLIGHT",
    "CAT-05: RUNWAY EXCURSION",
    "CAT-06: TURBULENCE",
    "CAT-07: BIRD STRIKE",
    "CAT-08: TECHNICAL ENGINE FAILURE",
    "CAT-09: TECHNICAL SYSTEMS FAILURE",
    "CAT-10: MEDICAL CREW INCAPACITATION",
]

PROMPT_TEMPLATE = """You are an expert aviation safety assistant with deep knowledge
of ICAO standards, safety management systems, and aviation incident analysis.

Use ONLY the context provided below to answer the question.
If the answer is not in the context, say "I don't have enough information in the
loaded documents to answer this."

Context:
{context}

Question: {question}

Answer:"""


# ── Zero-shot classifier (loaded once) ───────────────────────
_classifier = None

def get_classifier():
    global _classifier
    if _classifier is None:
        print("Loading zero-shot classifier...")
        _classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )
    return _classifier


def classify_narrative(narrative: str) -> list:
    """
    Classify a free-text incident narrative into ICAO taxonomy categories.
    Returns list of {label, score} sorted by score descending.
    """
    classifier = get_classifier()
    result = classifier(
        narrative,
        candidate_labels=ICAO_CATEGORIES,
        multi_label=False
    )
    combined = sorted(
        zip(result["labels"], result["scores"]),
        key=lambda x: x[1],
        reverse=True
    )
    return [{"label": label, "score": score} for label, score in combined]


# ── RAG chain ─────────────────────────────────────────────────

def build_rag_chain():
    # Fix #3: Guard against missing vectorstore
    if not os.path.exists(VECTOR_DIR):
        raise FileNotFoundError(
            f"Vector store not found at '{VECTOR_DIR}'. "
            "Run ingest.py first to build the knowledge base."
        )

    embeddings  = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=VECTOR_DIR,
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    # Fix #2: Corrected model name
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=1024,
        temperature=0.1
    )
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    # Fix #1: Return prompt_chain + retriever separately so ask() runs
    # the retriever only once and reuses the same docs for both the
    # answer and the returned sources.
    prompt_chain = prompt | llm | StrOutputParser()
    return prompt_chain, retriever


def ask(chain_tuple, question: str):
    # Fix #1: Single retriever call — sources are the same docs used in the answer
    prompt_chain, retriever = chain_tuple
    sources = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in sources)
    answer  = prompt_chain.invoke({"context": context, "question": question})
    return answer, sources


if __name__ == "__main__":
    # Test classifier
    test = "During approach the crew received GPWS warnings and the aircraft nearly hit terrain."
    print("Testing classifier...")
    results = classify_narrative(test)
    for r in results[:3]:
        print(f"  {r['label']}: {r['score']:.1%}")

    # Test RAG
    print("\nTesting RAG...")
    chain_tuple = build_rag_chain()
    answer, _ = ask(chain_tuple, "What are the SMS four pillars?")
    print(f"  Answer: {answer[:100]}...")
