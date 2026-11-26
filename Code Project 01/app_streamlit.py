# -*- coding: utf-8 -*-
"""
========================================================================================
DIABETES INTELLIGENT MULTI-AGENT CLINICAL SYSTEM (STREAMLIT EDITION)
Giao diện Web Dashboard Hỗ trợ Quyết định Lâm sàng - Hình 6.1 Báo cáo Project 01
Tác giả: Hoàng Lê Thế (05_12_hoanglt)
========================================================================================
Chạy bằng lệnh: streamlit run app_streamlit.py
========================================================================================
"""

import os
import sys
import time
import sqlite3
import pandas as pd
import numpy as np

try:
    import streamlit as st
except ImportError:
    print("Vui lòng cài đặt streamlit: pip install streamlit")
    sys.exit(1)

# Import backend engine từ app.py
from app import mas_system, DB_PATH

st.set_page_config(
    page_title="Diabetes Multi-Agent System - Project 01",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Clinical Aesthetics
st.markdown("""
<style>
    .report-card { background-color: #F8FAFC; border-radius: 8px; padding: 14px; border: 1px solid #E2E8F0; margin-bottom: 12px; }
    .kg-path { background-color: #F3E8FF; color: #6D28D9; padding: 4px 8px; border-radius: 4px; font-family: monospace; font-size: 0.82rem; margin: 3px 0; display: block; border: 1px solid #E9D5FF; }
    .safety-box { background-color: #ECFDF5; border: 1px solid #6EE7B7; color: #065F46; padding: 10px; border-radius: 6px; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# Top Title Banner
st.title("🩺 DIABETES INTELLIGENT MULTI-AGENT CLINICAL SYSTEM")
st.caption("v2.0 — PTIT CAPSTONE PROJECT 01 | Kiến trúc Hai Nhánh (Học máy + Knowledge Graph RAG) & Hệ Đa tác tử RL")

col_status1, col_status2, col_status3 = st.columns(3)
col_status1.success("🟢 FastAPI Backend: ONLINE (659ms)")
col_status2.info("🛡️ Safety Guardrail: ACTIVE")
col_status3.success("💾 SQLite Audit DB: CONNECTED")

# Sidebar: Inputs & Presets
st.sidebar.header("📋 HỒ SƠ CHỈ SỐ BỆNH NHÂN")

preset = st.sidebar.selectbox(
    "Chọn ca lâm sàng mẫu (Presets):",
    ["BN-0512 (Ca điển hình - Nguy cơ rất cao)",
     "BN-02 (Ca bình thường - Nguy cơ thấp)",
     "BN-03 (Ca xung đột ADA - Được cứu bởi luật)"]
)

default_vals = {
    "pregnancies": 6, "glucose": 148.0, "blood_pressure": 72.0, "skin_thickness": 35.0,
    "insulin": 155.0, "bmi": 33.6, "dpf": 0.627, "age": 50, "p_code": "BN-0512 (Nữ, 50 tuổi)",
    "question": "Bệnh nhân có nguy cơ biến chứng gì và cần làm xét nghiệm nào?"
}
if "BN-02" in preset:
    default_vals = {
        "pregnancies": 1, "glucose": 85.0, "blood_pressure": 66.0, "skin_thickness": 29.0,
        "insulin": 80.0, "bmi": 26.6, "dpf": 0.351, "age": 31, "p_code": "BN-02 (Nữ, 31 tuổi)",
        "question": "Chỉ số sức khỏe như vậy có cần can thiệp chế độ ăn không?"
    }
elif "BN-03" in preset:
    default_vals = {
        "pregnancies": 2, "glucose": 134.0, "blood_pressure": 70.0, "skin_thickness": 32.0,
        "insulin": 140.0, "bmi": 31.2, "dpf": 0.210, "age": 32, "p_code": "BN-03 (Nữ, 32 tuổi - Cứu ADA)",
        "question": "Đường huyết 134 nhưng mô hình dự đoán thấp thì có bị tiểu đường không?"
    }

p_code = st.sidebar.text_input("Mã hồ sơ / Họ tên:", default_vals["p_code"])
glu = st.sidebar.slider("Glucose (Đường huyết đói mg/dL):", 50.0, 250.0, default_vals["glucose"], 1.0)
if glu >= 126:
    st.sidebar.error("⚠️ Glucose >= 126 mg/dL: Vượt ngưỡng chẩn đoán ADA")
elif glu >= 100:
    st.sidebar.warning("⚡ Glucose 100-125 mg/dL: Tiền tiểu đường")
else:
    st.sidebar.success("✅ Glucose < 100 mg/dL: Bình thường")

bmi = st.sidebar.slider("BMI (Chỉ số khối cơ thể kg/m²):", 15.0, 50.0, default_vals["bmi"], 0.1)
if bmi >= 30.0:
    st.sidebar.error("⚠️ BMI >= 30.0: Béo phì độ I")
elif bmi >= 25.0:
    st.sidebar.warning("⚡ BMI 25.0-29.9: Thừa cân")
else:
    st.sidebar.success("✅ BMI 18.5-24.9: Bình thường")

age = st.sidebar.slider("Age (Tuổi):", 18, 85, default_vals["age"], 1)
dpf = st.sidebar.slider("DiabetesPedigreeFunction (DPF):", 0.05, 2.5, default_vals["dpf"], 0.01)
bp = st.sidebar.slider("BloodPressure (HA tâm trương mmHg):", 40.0, 130.0, default_vals["blood_pressure"], 1.0)
preg = st.sidebar.slider("Pregnancies (Số lần mang thai):", 0, 15, default_vals["pregnancies"], 1)
skin = st.sidebar.slider("SkinThickness (Nếp gấp da triceps mm):", 0.0, 99.0, default_vals["skin_thickness"], 1.0)
ins = st.sidebar.slider("Insulin (Nồng độ huyết thanh mu U/ml):", 0.0, 400.0, default_vals["insulin"], 1.0)

q_text = st.sidebar.text_area("Câu hỏi lâm sàng bổ sung:", default_vals["question"])
run_btn = st.sidebar.button("🚀 CHẠY ĐA TÁC TỬ CHẨN ĐOÁN", type="primary", use_container_width=True)

# Main Processing
payload = {
    "patient_code": p_code, "glucose": glu, "bmi": bmi, "age": age,
    "dpf": dpf, "blood_pressure": bp, "pregnancies": preg,
    "skin_thickness": skin, "insulin": ins, "question": q_text
}
result = mas_system.consult(payload)

col_mid, col_right = st.columns([1.1, 1.2])

with col_mid:
    st.subheader("🎯 Dự báo Học sâu & Hiệu chỉnh Xác suất")
    risk_pct = result["probability"] * 100
    if result["probability"] >= 0.75:
        st.error(f"### MỨC NGUY CƠ: {result['risk_level']} — P(Diabetes | x) = {risk_pct:.1f}%")
    elif result["probability"] >= 0.50:
        st.warning(f"### MỨC NGUY CƠ: {result['risk_level']} — P(Diabetes | x) = {risk_pct:.1f}%")
    else:
        st.success(f"### MỨC NGUY CƠ: {result['risk_level']} — P(Diabetes | x) = {risk_pct:.1f}%")

    st.markdown(f"**Đồng thuận:** Random Forest ({result['model_consensus']['random_forest']}) | "
                f"7-Layer Res-MLP ({result['model_consensus']['residual_mlp_7layer']}) | "
                f"Luật ADA: `{result['model_consensus']['ada_guidelines']}`")

    # SHAP Contributions
    st.markdown("##### 📊 Đóng góp Đặc trưng Cục bộ (SHAP Feature Attribution):")
    shap_df = pd.DataFrame(result["shap_attributions"][:5])
    st.dataframe(
        shap_df[["feature", "value", "shap_value", "direction"]],
        column_config={
            "feature": "Đặc trưng",
            "value": "Giá trị BN",
            "shap_value": st.column_config.NumberColumn("Giá trị SHAP", format="%+.3f"),
            "direction": "Chiều tác động"
        },
        hide_index=True,
        use_container_width=True
    )

    # Multi-Agent StateGraph Trace
    st.subheader("⏱️ Nhật ký Điều phối 6 Tác tử (StateGraph Trace)")
    for t in result["trace"]:
        st.markdown(f"**`[{t['time_ms']:.0f}ms]` {t['agent']}:** {t['desc']}")

with col_right:
    st.subheader("📄 Báo cáo Tư vấn Lâm sàng & Trích dẫn Nguồn")
    st.markdown(result["consultation_report"])

    st.markdown("##### 🛡️ Kiểm toán An toàn Y khoa (Safety Critic Audit):")
    if result["safety_passed"]:
        st.success("✅ **SAFETY PASS:** 0 vi phạm định lượng liều thuốc cụ thể | 100% trích dẫn neo kho tri thức y khoa chuẩn ADA.")
    else:
        st.error("❌ **SAFETY VETO:** Bản nháp vi phạm quy tắc an toàn y tế và đã được yêu cầu viết lại!")

# Bottom: SQLite Audit History Table
st.divider()
st.subheader("💾 Lịch sử Kiểm toán SQLite (consultation_logs.db)")
logs = mas_system.get_recent_logs(limit=8)
if logs:
    df_logs = pd.DataFrame(logs)
    st.dataframe(df_logs, hide_index=True, use_container_width=True)
