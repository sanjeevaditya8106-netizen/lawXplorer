import numpy as np
import torch


def evaluate_rag_response(query: str, retrieved_cases: list, generated_text: str, tokenizer=None, bert_model=None) -> dict:
    """
    Computes live RAG quality and anti-hallucination telemetry for each query.
    """
    if not retrieved_cases:
        abstention_markers = ["insufficient", "not found", "no verified precedent", "cannot definitively"]
        abstained = any(marker in generated_text.lower() for marker in abstention_markers)
        return {
            "retrieval_relevance": 0.0,
            "citator_safety": 100.0,
            "citation_faithfulness": 100.0 if abstained else 0.0,
            "semantic_groundedness": 100.0 if abstained else 0.0,
            "hallucination_risk": "LOW (Safe Abstention)" if abstained else "HIGH (Unbacked Generation)",
            "verified_citations": [],
            "flagged_overruled": []
        }

    # 1. Retrieval Context Relevance (Mean Cosine Similarity)
    sim_scores = [c["similarity_score"] for c in retrieved_cases]
    avg_relevance = round(float(np.mean(sim_scores)) * 100, 1)

    # 2. Citator Safety Audit (Active vs. Overruled)
    active = [c["metadata"]["case_name"] for c in retrieved_cases if "OVERRULED" not in c["metadata"]["citator_status"].upper()]
    overruled = [c["metadata"]["case_name"] for c in retrieved_cases if "OVERRULED" in c["metadata"]["citator_status"].upper()]
    citator_safety = round((len(active) / len(retrieved_cases)) * 100, 1)

    # 3. Citation Faithfulness (Checks if retrieved case names appear in generated output)
    all_case_names = active + overruled
    mentioned = [name for name in all_case_names if name.split(" v.")[0].lower() in generated_text.lower()]
    faithfulness = round((len(mentioned) / len(all_case_names)) * 100, 1)

    # 4. Semantic Groundedness via InLegalBERT Cosine Similarity (Retrieved Context vs. Generated Output)
    combined_context = " ".join([c["text"] for c in retrieved_cases])
    if tokenizer and bert_model:
        with torch.no_grad():
            ctx_in = tokenizer(combined_context, return_tensors="pt", truncation=True, max_length=512)
            gen_in = tokenizer(generated_text, return_tensors="pt", truncation=True, max_length=512)
            ctx_vec = bert_model(**ctx_in).last_hidden_state.mean(dim=1).squeeze().numpy()
            gen_vec = bert_model(**gen_in).last_hidden_state.mean(dim=1).squeeze().numpy()
            cos_sim = np.dot(ctx_vec, gen_vec) / (np.linalg.norm(ctx_vec) * np.linalg.norm(gen_vec) + 1e-8)
            groundedness = round(float(np.clip(cos_sim, 0, 1)) * 100, 1)
    else:
        groundedness = avg_relevance

    if groundedness >= 75.0 and avg_relevance >= 40.0:
        risk_level = "LOW"
    elif groundedness >= 55.0:
        risk_level = "MODERATE"
    else:
        risk_level = "ELEVATED"

    return {
        "retrieval_relevance": avg_relevance,
        "citator_safety": citator_safety,
        "citation_faithfulness": faithfulness,
        "semantic_groundedness": groundedness,
        "hallucination_risk": risk_level,
        "verified_citations": mentioned,
        "flagged_overruled": overruled
    }
