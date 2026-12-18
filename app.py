import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer

st.set_page_config(page_title="XAI Text Sentiment Interface", layout="wide")

# -----------------------------
# Model setup
# -----------------------------
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        attn_implementation="eager",
        output_attentions=True
    )
    return tokenizer, model

tokenizer, model = load_model()

label_map = {
    0: "Negative",
    1: "Positive"
}

# -----------------------------
# Core functions
# -----------------------------
def predict_sentiment(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)[0]

    pred_id = torch.argmax(probs).item()
    confidence = probs[pred_id].item()

    return {
        "label": label_map[pred_id],
        "confidence": confidence,
        "probs": probs.tolist(),
        "inputs": inputs,
        "outputs": outputs
    }

def predict_proba_for_lime(texts):
    batches = []
    for start in range(0, len(texts), 8):
        inputs = tokenizer(list(texts[start:start + 8]), return_tensors="pt",
                           padding=True, truncation=True)
        with torch.no_grad():
            logits = model(**inputs, output_attentions=False).logits
            batches.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(batches)


def get_lime_explanation(text, num_features=5):
    if not text.strip():
        return []
    label = int(np.argmax(predict_sentiment(text)["probs"]))
    explainer = LimeTextExplainer(class_names=["Negative", "Positive"], random_state=42)
    exp = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba_for_lime,
        labels=(label,),
        num_samples=256,
        num_features=num_features
    )
    st.caption(f"LIME target: {label_map[label]} (+ supports, − opposes)")
    return exp.as_list(label=label)


def get_attention_scores(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)

    attentions = outputs.attentions
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    # 最後一層 attention
    last_layer = attentions[-1][0]          # [heads, seq_len, seq_len]
    cls_attention = last_layer[:, 0, :]     # CLS 對所有 token 的 attention
    mean_scores = cls_attention.mean(dim=0).cpu().numpy()

    token_scores = list(zip(tokens, mean_scores))
    token_scores = sorted(token_scores, key=lambda x: x[1], reverse=True)
    return token_scores[:10]

def compare_cases(cases):
    results = []
    for text in cases:
        r = predict_sentiment(text)
        results.append({
            "Text": text,
            "Prediction": r["label"],
            "Confidence": round(r["confidence"], 4)
        })
    return results

# -----------------------------
# UI
# -----------------------------
st.title("Explainable AI Interface for Text Sentiment")
st.write("輸入一句文字，系統會顯示情緒分類結果、LIME 解釋、Attention 關注詞，以及 counterfactual 測試。")

default_text = "This movie is very bad and boring"
text = st.text_area("請輸入一句文字", value=default_text, height=120)

col1, col2 = st.columns(2)

# -----------------------------
# Version A
# -----------------------------
with col1:
    st.subheader("Version A（無解釋）")
    if st.button("執行 Version A"):
        result = predict_sentiment(text)
        st.metric("Prediction", result["label"])
        st.metric("Confidence", f"{result['confidence']:.2f}")

# -----------------------------
# Version B
# -----------------------------
with col2:
    st.subheader("Version B（有解釋）")
    if st.button("執行 Version B"):
        result = predict_sentiment(text)
        top_factors = get_lime_explanation(text)

        st.metric("Prediction", result["label"])
        st.metric("Confidence", f"{result['confidence']:.2f}")

        st.markdown("**Top Factors（LIME）**")
        for word, weight in top_factors:
            st.write(f"- {word}: {weight:.3f}")

        st.markdown("**Why Not**")
        st.write("未判定為另一類，因為目前高權重詞語對此預測影響較大。")

        st.markdown("**Uncertainty**")
        st.write("此結果可能受語境、語序或單一關鍵詞影響，需人工判讀。")

st.divider()

# -----------------------------
# Explanation Method Comparison
# -----------------------------
st.subheader("Explanation 方法比較")

col3, col4 = st.columns(2)

with col3:
    if st.button("顯示 LIME 解釋"):
        lime_result = get_lime_explanation(text)
        st.markdown("**LIME：哪些詞影響結果**")
        for word, weight in lime_result:
            st.write(f"- {word}: {weight:.3f}")

with col4:
    if st.button("顯示 Attention 關注詞"):
        attention_result = get_attention_scores(text)
        st.markdown("**Attention：模型較關注哪些 token**")
        for token, score in attention_result:
            st.write(f"- {token}: {float(score):.4f}")

st.divider()

# -----------------------------
# Counterfactual test
# -----------------------------
st.subheader("危險 Explanation 驗證（Counterfactual Test）")

custom_case_1 = st.text_input("案例 1", "This movie is very bad and boring")
custom_case_2 = st.text_input("案例 2", "This movie is very bad")
custom_case_3 = st.text_input("案例 3", "This movie is boring but beautiful")
custom_case_4 = st.text_input("案例 4", "This movie is dull and boring")

if st.button("執行 Counterfactual Test"):
    cases = [custom_case_1, custom_case_2, custom_case_3, custom_case_4]
    results = compare_cases(cases)

    st.markdown("**比較結果**")
    for row in results:
        st.write(row)

    st.markdown("**分析提醒**")
    st.write(
        "如果刪掉關鍵詞、改變語序或替換同義詞後，Prediction 或 Confidence 明顯改變，"
        "代表模型可能過度依賴單一詞，而不是完整理解語意。"
    )
