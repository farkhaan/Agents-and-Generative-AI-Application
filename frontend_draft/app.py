import streamlit as st
import requests
import pandas as pd
import os
from anthropic import Anthropic

#Configuration & State ─
st.set_page_config(page_title="MOF DataLab — Scientist AI", page_icon="⬡", layout="wide")

if "base_url" not in st.session_state:
    st.session_state.base_url = "http://localhost:8000"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_prediction_req" not in st.session_state:
    st.session_state.last_prediction_req = None

SYSTEM_PROMPT = """ Scientist AI assistant for MOF DataLab, a research platform for Metal-Organic Framework (MOF) synthesis.

## Backend API
- POST /predict/forward
- GET /experiments/
- GET /analytics/summary
- GET /analytics/correlations

"""

#API Wrappers 
def api_get(endpoint, params=None):
    try:
        res = requests.get(f"{st.session_state.base_url}{endpoint}", params=params, timeout=10)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        return {"error": str(e)}

def api_post(endpoint, data=None, files=None):
    try:
        if files:
            res = requests.post(f"{st.session_state.base_url}{endpoint}", files=files, timeout=15)
        else:
            res = requests.post(f"{st.session_state.base_url}{endpoint}", json=data, timeout=15)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        return {"error": str(e)}

def api_delete(endpoint):
    try:
        res = requests.delete(f"{st.session_state.base_url}{endpoint}", timeout=5)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        return {"error": str(e)}






#Sidebar Navigation 
with st.sidebar:
    st.title("⬡ MOF DataLab")
    st.caption("Scientist AI · DRAFT Frontend")
    
    page = st.radio("Navigation", ["Chat", "Predict", "Experiments", "Analytics"])
    
    st.divider()
    st.session_state.base_url = st.text_input("Backend URL", value=st.session_state.base_url)
    
    health = api_get("/health")
    if "error" not in health:
        st.success("Backend Online")
    else:
        st.error("Backend Offline")






#Chat Panel 
if page == "Chat":
    st.header("◎ Scientist AI")
    st.caption("Ask anything about MOF synthesis, predictions, or your experiment data.")
    
    uploaded_file = st.file_uploader("Upload CSV for context/import", type=["csv"])
    file_context = ""
    if uploaded_file:
        mof_type = st.radio("Import as which MOF type?", ["BA", "BPh"])
        if st.button("Import to Database"):
            res = api_post(f"/experiments/import-csv?mof_type={mof_type}", files={"file": uploaded_file.getvalue()})
            if "error" not in res:
                st.success(f"Imported {res.get('inserted', 0)} experiments.")
                file_context = f"\n\n[CSV Import result: {res.get('inserted')} experiments inserted for {mof_type}]"
            else:
                st.error(res["error"])

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about synthesis conditions..."):
        full_prompt = prompt + file_context
        st.session_state.messages.append({"role": "user", "content": full_prompt})
        with st.chat_message("user"):
            st.markdown(full_prompt)

        live_context = f"\nBackend status: {api_get('/health')}"
        if any(kw in prompt.lower() for kw in ["experiment", "summary", "how many"]):
            live_context += f"\nLive analytics summary: {api_get('/analytics/summary')}"
        if "correlat" in prompt.lower():
            live_context += f"\nLive correlations BA: {api_get('/analytics/correlations?mof_type=BA')}"

        contextualized_prompt = f"{full_prompt}\n\n---\nLive backend context:{live_context}"
        
        with st.chat_message("assistant"):
            try:
                client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
                api_messages = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                api_messages.append({"role": "user", "content": contextualized_prompt})
                
                response = client.messages.create(
                    model="claude-3-5-sonnet-20240620",
                    max_tokens=1000,
                    system=SYSTEM_PROMPT,
                    messages=api_messages
                )
                
                reply = response.content[0].text
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.error(f"Error communicating with Anthropic API: {e}")







#Predict Panel 
elif page == "Predict":
    st.header("◈ Forward Prediction")
    st.caption("Predict particle size (nm) and PXRD ratio from synthesis parameters.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        with st.form("predict_form"):
            mof_type = st.radio("MOF Type", ["BA", "BPh"], horizontal=True)
            mass_linker = st.number_input("Mass Linker (mg)", value=10.0, step=0.1)
            
            if mof_type == "BA":
                mass_ba = st.number_input("Mass BA (g)", value=0.5, step=0.01)
                mass_bph = None
            else:
                mass_bph = st.number_input("Mass BPh (g)", value=0.5, step=0.01)
                mass_ba = None
                
            vol_co_mod = st.number_input("Volume Co-Modulator (µL)", value=50, step=1)
            vol_linker = st.number_input("Volume Linker Solution (mL)", value=2.0, step=0.1)
            vol_zr6 = st.number_input("Volume Zr6 Solution (mL)", value=1.0, step=0.1)
            temp = st.number_input("Temperature (°C)", min_value=60, max_value=150, value=120)
            t_add = st.number_input("T Addition (°C)", value=120, step=1)
            
            submitted = st.form_submit_button("Run Prediction →", type="primary")

            if submitted:
                payload = {
                    "mof_type": mof_type,
                    "mass_linker": mass_linker,
                    "volume_co_modulator": vol_co_mod,
                    "volume_linker_solution": vol_linker,
                    "volume_zr6_solution": vol_zr6,
                    "temperature": temp,
                    "t_addition": t_add
                }
                if mass_ba is not None: payload["mass_ba"] = mass_ba
                if mass_bph is not None: payload["mass_bph"] = mass_bph
                
                st.session_state.last_prediction_req = payload

    with col2:
        if st.session_state.last_prediction_req:
            with st.spinner("Running prediction..."):
                res = api_post("/predict/forward", data=st.session_state.last_prediction_req)
                
            if "error" in res:
                st.error(res["error"])
            else:
                st.subheader("Predicted Outcomes")
                if "particle_size_nm" in res and res["particle_size_nm"]:
                    ps = res["particle_size_nm"]
                    st.metric("Particle Size (nm)", f"{ps['prediction']:.1f}")
                    st.caption(f"Model: {ps['model']} | R²: {ps['r2_original']:.3f}")
                
                if "pxrd_ratio" in res and res["pxrd_ratio"]:
                    px = res["pxrd_ratio"]
                    st.metric("PXRD Ratio (2.6 : 5.2)", f"{px['prediction']:.3f}")
                    st.caption(f"Model: {px['model']} | R²: {px['r2_original']:.3f}")
                
                # FEATURE 1: Expose Derived Features
                with st.expander("View Computed Chemistry Features (Explainability)"):
                    if "features" in res:
                        df_feats = pd.DataFrame([res["features"]]).T
                        df_feats.columns = ["Value"]
                        st.dataframe(df_feats)
                
                # FEATURE 2: Save Prediction to Database
                st.divider()
                st.write("**Save as Planned Experiment**")
                notes = st.text_input("Add any notes (optional):", key="plan_notes")
                if st.button("Log to Database"):
                    log_payload = st.session_state.last_prediction_req.copy()
                    log_payload["notes"] = f"[PLANNED from Predictor] {notes}"
                    save_res = api_post("/experiments/", data=log_payload)
                    if "error" not in save_res:
                        st.success(f"Logged successfully with ID: {save_res.get('_id')}")
                    else:
                        st.error(save_res["error"])
        else:
            st.info("Fill in parameters and click Run Prediction to see results.")








#Experiments Panel 
elif page == "Experiments":
    st.header("◫ Experiments")
    
    tab_view, tab_manual = st.tabs(["Browse Database", "Manual Data Entry"])
    
    with tab_view:
        # FEATURE 3: Advanced Filtering
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            filt_mof = st.selectbox("Filter MOF Type", ["All", "BA", "BPh"])
        with col2:
            filt_succ = st.selectbox("Filter Outcome", ["All Outcomes", "Success Only", "Failure Only"])
        with col3:
            st.write("") # Spacer
            if st.button("Refresh Data", use_container_width=True):
                st.rerun()

        params = {"limit": 200}
        if filt_mof != "All": params["mof_type"] = filt_mof
        if filt_succ == "Success Only": params["success"] = True
        elif filt_succ == "Failure Only": params["success"] = False
            
        records = api_get("/experiments/", params=params)
        
        if "error" in records:
            st.error(records["error"])
        elif not records:
            st.info("No experiments found matching filters.")
        else:
            df = pd.DataFrame(records)
            if "_id" in df.columns:
                df["_id"] = df["_id"].astype(str).str[-8:]
            
            display_cols = [c for c in ["_id", "mof_type", "batch_id", "operator", "temperature", "particle_size_nm", "pxrd_ratio", "success", "notes"] if c in df.columns]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)
            
            del_id = st.text_input("Enter short ID to delete:")
            if st.button("Delete Experiment"):
                res = api_delete(f"/experiments/{del_id}")
                if "error" in res: st.error(res["error"])
                else:
                    st.success("Deleted successfully.")
                    st.rerun()

    with tab_manual:
        # FEATURE 4: Manual Experiment Logging & Metadata
        st.subheader("Log Lab Results")
        with st.form("manual_entry_form"):
            colA, colB = st.columns(2)
            with colA:
                mof_type_man = st.selectbox("MOF Type", ["BA", "BPh"])
                operator = st.text_input("Operator Name")
                batch_id = st.text_input("Batch ID")
                mass_linker = st.number_input("Mass Linker (mg)", value=0.0)
                mass_mod = st.number_input("Mass Modulator (g)", value=0.0)
            with colB:
                success = st.selectbox("Outcome", [None, True, False], format_func=lambda x: "Pending" if x is None else ("Success" if x else "Failure"))
                ps_nm = st.number_input("Measured Particle Size (nm)", value=0.0)
                pxrd = st.number_input("Measured PXRD Ratio", value=0.0)
                fail_reason = st.text_input("Failure Reason (if any)")
                exp_notes = st.text_area("Notes")
            
            submitted_man = st.form_submit_button("Save to Database", type="primary")
            if submitted_man:
                payload = {
                    "mof_type": mof_type_man,
                    "operator": operator if operator else None,
                    "batch_id": batch_id if batch_id else None,
                    "mass_linker": mass_linker if mass_linker > 0 else None,
                    "success": success,
                    "particle_size_nm": ps_nm if ps_nm > 0 else None,
                    "pxrd_ratio": pxrd if pxrd > 0 else None,
                    "failure_reason": fail_reason if fail_reason else None,
                    "notes": exp_notes if exp_notes else None
                }
                if mof_type_man == "BA": payload["mass_ba"] = mass_mod if mass_mod > 0 else None
                else: payload["mass_bph"] = mass_mod if mass_mod > 0 else None
                
                # Clear Nones
                payload = {k: v for k, v in payload.items() if v is not None}
                
                res = api_post("/experiments/", data=payload)
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.success("Experiment logged successfully!")









#Analytics Panel 
elif page == "Analytics":
    st.header("◳ Analytics")
    
    mof_filter = st.selectbox("Analyze MOF Type", ["All", "BA", "BPh"])
    params = {} if mof_filter == "All" else {"mof_type": mof_filter}
    
    tab_sum, tab_corr = st.tabs(["Summary Statistics", "Correlations Dashboard"])
    
    with tab_sum:
        summary = api_get("/analytics/summary", params=params)
        if "error" in summary:
            st.error(summary["error"])
        elif "message" in summary:
            st.info(summary["message"])
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Experiments", summary.get("total", "—"))
            col2.metric("With Targets", summary.get("total_with_targets", "—"))
            sr = summary.get("success_rate")
            col3.metric("Success Rate", f"{sr*100:.1f}%" if sr is not None else "—")
            
            targets = summary.get("targets", {})
            if targets:
                st.divider()
                st.subheader("Target Distribution")
                cols = st.columns(len(targets))
                for i, (key, stats) in enumerate(targets.items()):
                    with cols[i]:
                        st.markdown(f"**{key}**")
                        st.write(f"Mean: {stats.get('mean', 0):.2f}")
                        st.write(f"Std: {stats.get('std', 0):.2f}")
    
    with tab_corr:
        # FEATURE 5: The Missing Correlation Dashboard
        st.subheader("Feature Correlations")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            target_var = st.selectbox("Target Variable", ["log10_particle_size", "particle_size_nm", "pxrd_ratio"])
        with col_c2:
            corr_method = st.selectbox("Method", ["spearman", "pearson"])
            
        corr_params = {"target": target_var, "method": corr_method}
        if mof_filter != "All": corr_params["mof_type"] = mof_filter
        
        corr_data = api_get("/analytics/correlations", params=corr_params)
        
        if "error" in corr_data:
            st.error(corr_data["error"])
        elif "message" in corr_data:
            st.info(corr_data["message"])
        else:
            # Render the correlations dictionary as a sorted bar chart
            df_corr = pd.Series(corr_data).reset_index()
            df_corr.columns = ["Feature", "Correlation"]
            df_corr = df_corr.sort_values(by="Correlation", key=abs, ascending=True) # Sort by absolute magnitude
            
            st.bar_chart(df_corr.set_index("Feature"), horizontal=True)