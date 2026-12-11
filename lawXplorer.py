import os
import time
import xml.etree.ElementTree as ET
import requests
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel
from qdrant_retriever import LawXplorerQdrantStore
from rag_evaluator import evaluate_rag_response

# --- Configuration ---
_single_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", "")).strip()
_multi_keys = st.secrets.get("GEMINI_API_KEYS", [])
API_KEYS = [k.strip() for k in _multi_keys if k and k.strip()] or ([_single_key] if _single_key else [])

PRIMARY_MODEL = "gemini-3.8-flash"
LITE_MODEL = "gemini-3.5-flash-lite"
BASE_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def get_model_url(model_name: str) -> str:
    return f"{BASE_API_URL}/{model_name}:generateContent"


def get_active_key(attempt: int = 0) -> str:
    if not API_KEYS:
        return ""
    return API_KEYS[attempt % len(API_KEYS)]


# --- Resource Caching ---
@st.cache_resource(show_spinner="Initializing Qdrant Vector Store...")
def load_vector_db():
    return LawXplorerQdrantStore()


@st.cache_resource(show_spinner="Loading InLegalBERT tokenizer & weights...")
def load_bert():
    model_name = "law-ai/InLegalBERT"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


vector_db = load_vector_db()
tokenizer, bert_model = load_bert()


def extract_bert_features(snippet: str):
    """
    Extracts token representations and mean-pooled sentence embeddings
    using domain-adapted InLegalBERT.
    """
    if not tokenizer or not bert_model or not snippet.strip():
        return None
    inputs = tokenizer(snippet, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return {
        "embedding_dim": embeddings.shape[0],
        "sample_vector": [round(float(x), 4) for x in embeddings[:5]],
        "token_count": inputs["input_ids"].shape[1]
    }


# --- Backend Logic (Anti-Hallucination Grounded RAG) ---

def call_gemini_api(topic, article, query, language, retrieved_cases, use_web_grounding=False):
    """
    Calls the Gemini API with strict citation whitelisting, low temperature,
    multi-model fallback, and optional Google Search Grounding.
    """
    if not API_KEYS:
        st.error("Gemini API Key is missing. Set GEMINI_API_KEY in Streamlit Secrets or Environment Variables.")
        return None, []

    allowed_citations = [
        f"{c['metadata']['case_name']} ({c['metadata']['citation']})"
        for c in retrieved_cases
    ]
    overruled_cases = [
        c['metadata']['case_name']
        for c in retrieved_cases
        if "OVERRULED" in c['metadata']['citator_status'].upper()
    ]

    precedent_context = "\n".join([
        f"- Case: {c['metadata']['case_name']} ({c['metadata']['citation']})\n"
        f"  Holding: {c['text']}\n"
        f"  Citator Status: {c['metadata']['citator_status']}"
        for c in retrieved_cases
    ]) if retrieved_cases else "NO VERIFIED PRECEDENTS RETRIEVED ABOVE SIMILARITY THRESHOLD."

    system_prompt = (
        f"You are LawXplorer, a strict anti-hallucination AI assistant focused on Indian Constitutional Law and compliance. "
        f"MANDATORY REQUIREMENT: Generate your ENTIRE output strictly in {language}.\n"
        f"STRICT GROUNDING & ANTI-HALLUCINATION RULES:\n"
        f"1. ONLY cite judicial precedents from this exact retrieved whitelist: {allowed_citations if allowed_citations else 'NONE'}.\n"
        f"2. NEVER rely on OVERRULED cases ({overruled_cases}) as valid governing law; if present, explicitly warn the user that they are overruled.\n"
        f"3. If no precedents are retrieved or context is insufficient, state clearly in {language}: "
        f"'Insufficient verified precedent in the knowledge base to answer definitively.' Do NOT invent or guess case citations.\n"
        f"Format your response into EXACTLY two sections separated by the invariant raw delimiter '### ---DEFENSE_SPLIT---':\n"
        f"[Section 1]: Detailed legal analysis and statutory evaluation written in {language}.\n"
        f"### ---DEFENSE_SPLIT---\n"
        f"[Section 2]: Actionable bulleted legal arguments and verified case citations in {language}."
    )

    context = f"Topic: {topic}. Article/Section: {article if article else 'General Inquiry'}"
    user_payload = f"{context}\n\nRETRIEVED PRECEDENTS FROM VECTOR DB:\n{precedent_context}\n\nLEGAL QUERY: '{query}'"

    model_cascade = [PRIMARY_MODEL, LITE_MODEL, LITE_MODEL]

    for attempt, model_name in enumerate(model_cascade):
        active_key = get_active_key(attempt)
        payload = {
            "contents": [{"parts": [{"text": user_payload}]}],
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {
                "temperature": 0.1,
                "topP": 0.85
            }
        }
        if use_web_grounding and attempt == 0:
            payload["tools"] = [{"google_search": {}}]

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": active_key
        }

        try:
            response = requests.post(
                get_model_url(model_name),
                headers=headers,
                json=payload,
                timeout=60
            )
            if response.status_code == 429:
                time.sleep((2 ** attempt) + 1)
                continue
            response.raise_for_status()

            result = response.json()
            candidate = result.get("candidates", [{}])[0]
            generated_text = candidate.get("content", {}).get("parts", [{}])[0].get("text", "No response generated.")

            sources = []
            metadata = candidate.get("groundingMetadata", {})
            for chunk in metadata.get("groundingChunks", []):
                web = chunk.get("web")
                if web and web.get("uri"):
                    sources.append({"uri": web["uri"], "title": web.get("title", web["uri"])})

            if not sources:
                for attr in metadata.get("groundingAttributions", []):
                    web = attr.get("web")
                    if web and web.get("uri"):
                        sources.append({"uri": web["uri"], "title": web.get("title", web["uri"])})

            return generated_text, sources

        except Exception as e:
            if attempt == len(model_cascade) - 1:
                st.error(f"API Error: {e}")
                return None, []
            time.sleep(1)

    return None, []


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_amendments_cached(api_key_for_cache: str, language: str = "English"):
    amendment_query = (
        f"List the latest 5 significant amendments to the Indian Constitution (up to the 106th Amendment) in {language}. "
        f"For each, provide the amendment number, year, and a concise summary of its impact."
    )
    payload = {
        "contents": [{"parts": [{"text": amendment_query}]}],
        "system_instruction": {
            "parts": [{"text": f"You are a legal summarizer. Output the list of amendments directly using a numbered list in {language}. Do not add introductory conversational fluff."}]
        },
        "generationConfig": {"temperature": 0.1}
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key_for_cache
    }

    for attempt in range(2):
        response = requests.post(
            get_model_url(LITE_MODEL),
            headers=headers,
            json=payload,
            timeout=25
        )
        if response.status_code == 429:
            time.sleep(2)
            continue
        response.raise_for_status()
        result = response.json()
        return result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "Could not retrieve information.")

    raise RuntimeError("Rate limit exceeded (HTTP 429)")


def get_latest_amendments(language: str = "English"):
    active_key = get_active_key(0)
    if not active_key:
        return "Amendment info unavailable (API Key missing)."
    try:
        return _fetch_amendments_cached(active_key, language)
    except Exception as e:
        _fetch_amendments_cached.clear()
        return f"Could not load updates: {e}"


@st.cache_data(ttl=43200, show_spinner=False)
def _fetch_law_news_cached(api_key_for_cache: str, language: str = "English"):
    rss_url = "https://www.livelaw.in/rss/top-stories"
    headlines = []
    try:
        rss_resp = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        rss_resp.raise_for_status()
        root = ET.fromstring(rss_resp.content)
        for item in root.findall(".//item")[:5]:
            title = item.findtext("title", "").strip()
            if title:
                headlines.append(f"- {title}")
    except Exception:
        headlines = [
            "- Supreme Court constitutional bench deliberations on Article 21 personal liberty safeguards",
            "- High Court rulings on electronic evidence admissibility under Bharatiya Sakshya Adhiniyam",
            "- Judicial review of statutory tribunal independence and administrative fairness"
        ]

    news_prompt = (
        f"Translate and summarize these 3 Indian legal news headlines into {language} "
        f"as concise bullet points without conversational intro:\n" + "\n".join(headlines[:3])
    )
    payload = {
        "contents": [{"parts": [{"text": news_prompt}]}],
        "system_instruction": {
            "parts": [{"text": f"You are a legal news aggregator. Output 3 clean markdown bullet points in {language} only."}]
        },
        "generationConfig": {"temperature": 0.1}
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key_for_cache
    }

    for attempt in range(2):
        response = requests.post(
            get_model_url(LITE_MODEL),
            headers=headers,
            json=payload,
            timeout=25
        )
        if response.status_code == 429:
            time.sleep(2)
            continue
        response.raise_for_status()
        result = response.json()
        return result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "Could not retrieve top news.")

    raise RuntimeError("Rate limit exceeded (HTTP 429)")


def get_law_news(language: str = "English"):
    active_key = get_active_key(0)
    if not active_key:
        return "Top law news unavailable (API Key missing)."
    try:
        return _fetch_law_news_cached(active_key, language)
    except Exception as e:
        _fetch_law_news_cached.clear()
        return f"Could not load news: {e}"


# --- Frontend/UI Logic ---

def main():
    st.set_page_config(page_title="LawXplorer: Multilingual Legal Assistant", layout="wide")
    st.title("⚖️ LawXplorer: Multilingual Legal Intelligence")
    st.markdown("Qdrant Precedent Retrieval • InLegalBERT Feature Extraction • Anti-Hallucination Grounded RAG")
    st.markdown("---")

    ALL_LANGUAGES = sorted([
        "Assamese", "Bengali", "Bodo", "Dogri", "Gujarati", "Hindi",
        "Kannada", "Kashmiri", "Konkani", "Maithili", "Malayalam",
        "Manipuri", "Marathi", "Nepali", "Odia", "Punjabi",
        "Sanskrit", "Santali", "Sindhi", "Tamil", "Telugu", "Urdu",
        "Arabic", "English", "French", "German", "Italian",
        "Japanese", "Mandarin Chinese", "Portuguese", "Russian", "Spanish"
    ])

    with st.sidebar:
        st.header("⚙️ Configuration")

        selected_language = st.selectbox(
            "🌐 Select Output Language",
            ALL_LANGUAGES,
            index=ALL_LANGUAGES.index("English")
        )

        min_sim_threshold = st.slider(
            "🎯 Retrieval Similarity Threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
            help="Precedents below this cosine similarity score are filtered out to prevent irrelevant context hallucinations."
        )

        st.markdown("---")
        st.markdown("### 🗄️ Vector Store Status")
        st.success(f"{vector_db.storage_mode}\n\nIndexed Precedents: **{vector_db.count()}**")

        st.markdown("### 🧠 Legal-BERT Status")
        if bert_model is not None:
            st.success("`law-ai/InLegalBERT` active")
        else:
            st.info("InLegalBERT running in fallback mode")

        st.markdown("---")

        with st.expander("🏛️ Latest 5 Amendments", expanded=False):
            if API_KEYS:
                if st.button("Fetch Amendments", key="btn_amendments"):
                    with st.spinner("Fetching constitutional updates..."):
                        st.markdown(get_latest_amendments(language=selected_language))
            else:
                st.info("API Key missing.")

        with st.expander("📰 Top Legal News", expanded=False):
            if API_KEYS:
                if st.button("Fetch Latest News", key="btn_news"):
                    with st.spinner("Fetching legal headlines..."):
                        st.markdown(get_law_news(language=selected_language))
            else:
                st.info("API Key missing.")

        st.markdown("---")
        st.markdown(
            "**DISCLAIMER:** LawXplorer provides legally grounded analysis with live citations. "
            "It is for informational purposes only and is **not a substitute for professional legal counsel**."
        )

    # --- Qdrant Knowledge Base Manager (View, Add, Delete) ---
    with st.expander("🗂️ Manage Legal Precedents (Knowledge Base Manager)", expanded=False):
        tab_view, tab_add, tab_delete = st.tabs(["📋 View All Indexed Precedents", "➕ Add Precedent", "🗑️ Delete Precedent"])

        with tab_view:
            records_data = vector_db.get_all_records()
            if records_data:
                df_cases = pd.DataFrame(records_data)
                st.dataframe(df_cases, use_container_width=True)
                st.caption(f"Total Precedents in Vector DB: **{len(records_data)}**")
            else:
                st.info("No records currently indexed in Qdrant.")

        with tab_add:
            st.markdown("##### Insert New Landmark Case Precedent")
            with st.form("form_add_precedent"):
                new_id = st.text_input("Unique Case ID", placeholder="case_006")
                new_name = st.text_input("Case Name", placeholder="e.g., Minerva Mills Ltd. v. Union of India")
                new_citation = st.text_input("Citation", placeholder="e.g., (1980) 3 SCC 625")
                new_topic = st.selectbox(
                    "Area of Law / Topic",
                    ["Fundamental Rights", "Directive Principles", "Union & State Relations", "Constitutional Amendments", "Judiciary & Courts", "Contract & Commercial Law", "Other"]
                )
                new_status = st.selectbox("Citator Status", ["ACTIVE PRECEDENT", "OVERRULED", "DISTINGUISHED"])
                new_text = st.text_area("Holding / Legal Rule", placeholder="Enter operative judgment holding or constitutional principle...")

                submit_add = st.form_submit_button("Index into Vector DB")
                if submit_add:
                    if new_id and new_name and new_text:
                        new_entry = [{
                            "id": new_id.strip(),
                            "text": new_text.strip(),
                            "metadata": {
                                "case_name": new_name.strip(),
                                "citation": new_citation.strip(),
                                "topic": new_topic,
                                "citator_status": new_status
                            }
                        }]
                        synced = vector_db.add_precedents(new_entry)
                        if synced:
                            st.success(f"Indexed '{new_name}' into Qdrant and synced to GitHub!")
                        else:
                            st.success(f"Indexed '{new_name}' into Qdrant (set GITHUB_TOKEN in Secrets for permanent Git sync).")
                        st.rerun()
                    else:
                        st.warning("Please provide ID, Case Name, and Holding text.")

        with tab_delete:
            st.markdown("##### Remove Precedent by ID")
            existing_ids = [r["ID"] for r in vector_db.get_all_records()]

            if existing_ids:
                selected_del_id = st.selectbox("Select Case ID to remove", existing_ids)
                if st.button("Delete Case from Vector DB", type="secondary"):
                    vector_db.delete_precedent(selected_del_id)
                    st.warning(f"Deleted `{selected_del_id}` from Qdrant.")
                    st.rerun()
            else:
                st.info("No records available to delete.")

    st.markdown("---")

    # Main Query Workspace
    col1, col2 = st.columns([1, 1])
    with col1:
        topic = st.selectbox(
            "Area of Law / Topic",
            ["Fundamental Rights", "Directive Principles", "Union & State Relations", "Constitutional Amendments", "Judiciary & Courts", "Contract & Commercial Law", "Other"],
            help="Select the broad area of the inquiry."
        )
    with col2:
        article = st.text_input(
            "Relevant Article / Section (Optional)",
            placeholder="e.g., Article 21, Section 27 Indian Contract Act",
            help="Specify an article or statutory provision."
        )

    query = st.text_area(
        "Your Specific Legal Question or Compliance Scenario",
        height=130,
        placeholder="e.g., What are the constitutional protections against arbitrary state action under Article 21? Cite relevant landmark Supreme Court precedents."
    )

    use_web_grounding = st.checkbox(
        "🌐 Include Live Google Search Grounding (requires Tier 1+ billing; falls back to Qdrant if rate-limited)",
        value=False
    )

    if st.button("Analyze & Synthesize Guidance", type="primary"):
        if not query.strip():
            st.warning("Please enter your legal query before analyzing.")
            return

        col_left, col_right = st.columns([1, 1])

        # Step 1: Qdrant Retrieval & BERT Embeddings
        with st.spinner("Searching Qdrant and extracting InLegalBERT features..."):
            search_query = f"{article} {query}".strip() if article else query
            matched_cases = vector_db.query_precedents(
                search_query,
                n_results=3,
                topic_filter=topic,
                min_similarity=min_sim_threshold
            )
            bert_features = extract_bert_features(query)

        with col_left:
            st.subheader("📚 Qdrant Retrieved Precedents")
            if matched_cases:
                for case in matched_cases:
                    status = case["metadata"]["citator_status"]
                    badge = "red" if "OVERRULED" in status else "green"
                    st.markdown(f"**{case['metadata']['case_name']}** (`{case['metadata']['citation']}`)")
                    st.markdown(f"Similarity Score: `{case['similarity_score']}` | Citator Status: :{badge}[{status}]")
                    st.markdown(f"> {case['text']}")
                    st.markdown("---")
            else:
                st.warning(f"No precedents met the similarity threshold ({min_sim_threshold}) for topic '{topic}'. Abstention guardrail engaged.")

            if bert_features:
                with st.expander("🔬 InLegalBERT Tensor Representation"):
                    st.write(f"Sequence Length: `{bert_features['token_count']}` tokens")
                    st.write(f"Hidden Dimension: `{bert_features['embedding_dim']}`")
                    st.write("**Latent Representation Sample:**")
                    st.code(str(bert_features["sample_vector"]), language="python")

        # Step 2: Gemini Grounded Synthesis in Target Language
        with col_right:
            st.subheader(f"⚖️ Legal Analysis ({selected_language})")
            with st.spinner(f"Synthesizing grounded analysis in {selected_language}..."):
                response_text, sources = call_gemini_api(
                    topic, article, query, selected_language, matched_cases, use_web_grounding=use_web_grounding
                )

            if response_text:
                if "### ---DEFENSE_SPLIT---" in response_text:
                    analysis_part, defense_part = response_text.split("### ---DEFENSE_SPLIT---", 1)
                    st.markdown(analysis_part.strip())
                    st.markdown("---")
                    st.markdown(f"### 🛡️ Defense Points ({selected_language})")
                    st.markdown(defense_part.strip())
                else:
                    st.markdown(response_text)

                if sources:
                    st.markdown("---")
                    st.markdown("#### 🔗 Grounded Legal Citations")
                    seen_urls = set()
                    idx = 1
                    for s in sources:
                        if s["uri"] not in seen_urls:
                            st.markdown(f"{idx}. [{s['title']}]({s['uri']})")
                            seen_urls.add(s["uri"])
                            idx += 1

                # Step 3: Live RAG & Hallucination Analysis Telemetry (2x2 Grid)
                rag_metrics = evaluate_rag_response(query, matched_cases, response_text, tokenizer, bert_model)
                st.markdown("---")
                st.markdown("#### 📊 Live RAG & Anti-Hallucination Telemetry")

                row1_col1, row1_col2 = st.columns(2)
                row1_col1.metric("Retrieval Relevance", f"{rag_metrics['retrieval_relevance']}%")
                row1_col2.metric("Citator Safety", f"{rag_metrics['citator_safety']}%")

                row2_col1, row2_col2 = st.columns(2)
                row2_col1.metric("Citation Faithfulness", f"{rag_metrics['citation_faithfulness']}%")
                row2_col2.metric("InLegalBERT Groundedness", f"{rag_metrics['semantic_groundedness']}%")

                if rag_metrics["flagged_overruled"]:
                    st.warning(f"⚠️ Overruled Precedent Quarantined: {', '.join(rag_metrics['flagged_overruled'])}")
                st.caption(
                    f"Hallucination Risk Assessment: **{rag_metrics['hallucination_risk']}** | "
                    f"Verified Citations Used: {len(rag_metrics['verified_citations'])}"
                )

                st.balloons()


if __name__ == "__main__":
    main()
