"""DataLens AI — Streamlit Community Cloud edition."""
from pathlib import Path

import pandas as pd
import streamlit as st

import analytics as a

ROOT = Path(__file__).resolve().parent
DEMOS = {
    "Quick demo · 725 rows": "sample_sales.csv",
    "Large e-commerce · 12,200 rows": "DataLens_Ecommerce_12200.csv",
}
PAGES = ["Overview", "Data quality", "Explore data", "SQL workspace", "Data assistant", "Machine learning"]

st.set_page_config(page_title="DataLens AI | Insight Studio", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1450px; padding-top: 2.4rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(118,155,137,.3);}
.dl-logo {display:flex; gap:12px; align-items:center; margin:4px 0 18px;}
.dl-mark {background:#b6e5b6; color:#173b30; border-radius:12px; font-weight:800;
 font-size:24px; padding:9px 13px; line-height:1.2;}
.dl-logo b {font-size:21px; letter-spacing:-.5px;}
.dl-logo small {display:block; font-size:10px; letter-spacing:2px; opacity:.7;}
.dl-hero {position:relative; overflow:hidden; background:#173b30; border-radius:17px;
 color:#f5f8eb; padding:30px 32px; margin:10px 0 22px; min-height:180px;}
.dl-hero::after {content:""; position:absolute; right:-32px; top:-90px; width:340px;height:340px;
 border:1px solid #8adfbc44; border-radius:50%; box-shadow:0 0 0 35px #8adfbc13,0 0 0 70px #8adfbc0e,0 0 0 105px #8adfbc09; pointer-events:none;}
.dl-hero h1 {color:#f5f8eb; font-size:clamp(28px,4vw,43px); line-height:1.1; letter-spacing:-1.3px;
 margin:12px 0 10px; position:relative; z-index:1;}
.dl-hero p {color:#c3dbca; max-width:550px; margin:0; position:relative;z-index:1;}
.dl-kicker {color:#b6e5b6; font-size:11px; letter-spacing:1.7px; font-weight:700;}
[data-testid="stMetric"] {border:1px solid rgba(118,155,137,.32); border-radius:12px; padding:15px;}
[data-testid="stMetricValue"] {font-weight:730; letter-spacing:-.7px;}
.dl-eyebrow {font-size:11px; font-weight:750; letter-spacing:1.4px; opacity:.72; margin-bottom:7px;}
</style>
""", unsafe_allow_html=True)


def reset_data(filename, raw):
    """New dataset, new session-specific derived results."""
    frame = a.ingest(raw, filename)
    st.session_state.df = frame
    st.session_state.filename = filename
    st.session_state.revision = int(st.session_state.get("revision", 0)) + 1
    st.session_state.messages = []
    st.session_state.ml_result = None
    st.session_state.sql_result = None


def load_demo(filename):
    path = ROOT / "data" / filename
    if not path.is_file():
        path = ROOT / filename
    reset_data(filename, path.read_bytes())


def default_features(df, target):
    # Avoid identifiers, dates, high-cardinality strings and outcome leakage.
    excluded = {"order_id", "date", "revenue", "delivery_days", "delivery_status"}
    numeric = set(df.select_dtypes(include="number").columns)
    return [c for c in df.columns if c != target and c.lower() not in excluded
            and not c.lower().endswith("_id") and (c in numeric or df[c].nunique() <= 100)]


def show_chart(rows):
    if rows:
        chart = pd.DataFrame(rows).set_index("label")["value"]
        st.bar_chart(chart, color="#277e60")
        st.dataframe(pd.DataFrame(rows).rename(columns={"label": "Group", "value": "Value"}),
                     hide_index=True, use_container_width=True)
    else:
        st.info("No results to display.")


def render_metrics(p):
    metrics = [("Total records", p["rows"]), ("Variables", p["columns"]),
               ("Missing cells", p["missing"]), ("Duplicate records", p["duplicates"])]
    for col, (label, v) in zip(st.columns(4), metrics):
        col.metric(label, f"{v:,}")


if "df" not in st.session_state:
    load_demo("sample_sales.csv")

with st.sidebar:
    st.markdown('<div class="dl-logo"><div class="dl-mark">DL</div><div><b>DataLens AI</b><small>INSIGHT STUDIO</small></div></div>', unsafe_allow_html=True)
    st.caption("ANALYTICS WORKSPACE")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("ACTIVE DATASET")
    demo = st.selectbox("Choose a sample", list(DEMOS))
    if st.button("Load demo", use_container_width=True):
        try:
            load_demo(DEMOS[demo])
            st.success("Demo loaded.")
        except Exception as exc:
            st.error(str(exc))
    upload = st.file_uploader("Upload CSV / Excel (max 10 MB)", type=["csv", "xlsx"])
    if st.button("Use uploaded dataset", use_container_width=True, disabled=upload is None):
        try:
            reset_data(upload.name, upload.getvalue())
            st.success("Dataset loaded.")
        except Exception as exc:
            st.error(str(exc))
    st.caption("Each visitor gets a separate temporary dataset. Use non-sensitive or synthetic data only.")
    st.caption("Light / dark theme: Streamlit menu ⋮ → Settings → Theme.")

df = st.session_state.df
rev = st.session_state.revision
p = a.profile(df)
num = p["numeric"]
cols = list(df.columns)
groups = [c for c in cols if c not in num]
st.markdown('<div class="dl-eyebrow">DATA INTELLIGENCE / STUDIO</div>', unsafe_allow_html=True)
header, export = st.columns([4, 1])
with header:
    st.title("Business overview" if page == "Overview" else page)
    st.caption("Active dataset: " + st.session_state.filename + " · Session workspace")
with export:
    st.download_button("Export CSV ↓", df.to_csv(index=False).encode("utf-8"),
                       file_name="datalens_export.csv", mime="text/csv", use_container_width=True)

if page == "Overview":
    st.markdown('<div class="dl-hero"><div class="dl-kicker">FROM DATA TO DECISIONS</div><h1>Make every data point count.</h1><p>Understand your dataset. Find the patterns that matter. Build smarter models — all in one workspace.</p></div>', unsafe_allow_html=True)
    render_metrics(p)
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            group = "Region" if "Region" in cols else next((c for c in groups if df[c].nunique() <= 50), cols[0])
            metric = "Revenue" if "Revenue" in num else (num[0] if num else None)
            st.subheader((metric.replace("_", " ") if metric else "Records") + " by " + group.replace("_", " "))
            st.caption("Top groups · calculated from the active dataset")
            try:
                show_chart(a.aggregate(df, group, metric, "sum" if metric else "count"))
            except Exception as exc:
                st.error(str(exc))
    with right:
        with st.container(border=True):
            st.subheader("Data health")
            completeness = 1 - p["missing"] / max(1, p["rows"] * p["columns"])
            st.metric("Complete cells", f"{completeness:.2%}")
            st.progress(float(completeness))
            st.metric("Missing values", p["missing"])
            st.metric("Numeric columns", len(num))
            st.caption("Missing values remain visible until model preprocessing.")
    st.subheader("Dataset preview")
    st.dataframe(df.head(15), hide_index=True, use_container_width=True)

elif page == "Data quality":
    render_metrics(p)
    st.info("Cleaning trims text and removes exact duplicate rows. Missing values remain visible; the ML pipeline fits imputers on training data.")
    if st.button("Clean data", type="primary"):
        cleaned = a.clean(df)
        st.session_state.df = cleaned
        st.session_state.revision += 1
        st.session_state.messages = []
        st.session_state.ml_result = None
        st.session_state.sql_result = None
        st.rerun()
    st.subheader("Column profile")
    fields = pd.DataFrame(p["fields"]).rename(columns={"name":"Column", "type":"Type","missing":"Missing","unique":"Unique","mean":"Mean"})
    st.dataframe(fields, hide_index=True, use_container_width=True)
    missing = fields[fields["Missing"] > 0]
    if not missing.empty:
        st.subheader("Missing values by column")
        show_chart([{"label": row["Column"], "value": row["Missing"]} for _, row in missing.iterrows()])

elif page == "Explore data":
    st.subheader("Interactive business analysis")
    c1,c2,c3 = st.columns(3)
    group = c1.selectbox("Group by", cols, index=cols.index("Region") if "Region" in cols else 0, key=f"group_{rev}")
    methods = ["Sum", "Average", "Count"] if num else ["Count"]
    method = c3.selectbox("Aggregation", methods, key=f"method_{rev}")
    metric = c2.selectbox("Metric", num or ["No numeric columns"], index=num.index("Revenue") if "Revenue" in num else 0, disabled=method=="Count", key=f"metric_{rev}")
    try:
        show_chart(a.aggregate(df, group, metric, {"Sum":"sum","Average":"mean","Count":"count"}[method]))
    except Exception as exc:
        st.error(str(exc))
    if num:
        st.subheader("Numerical summary")
        st.dataframe(df[num].describe().T, use_container_width=True)

elif page == "SQL workspace":
    st.subheader("Query editor")
    st.caption("SQLite · read-only · table name: data · maximum 200 returned records")
    st.code(", ".join(cols), language=None)
    default = ("SELECT Region, ROUND(SUM(Revenue), 2) AS Total_Revenue\nFROM data\nGROUP BY Region\nORDER BY Total_Revenue DESC;"
               if "Region" in cols and "Revenue" in num else "SELECT * FROM data LIMIT 10;")
    query = st.text_area("SQL query", value=default, height=150, key=f"sql_text_{rev}")
    if st.button("Run query", type="primary"):
        try:
            st.session_state.sql_result = a.sql_query(df, query)
        except Exception as exc:
            st.session_state.sql_result = None
            st.error(str(exc))
    r = st.session_state.sql_result
    if r is not None:
        st.success(f"{len(r['rows'])} rows returned" + (" (limited to 200)" if r["truncated"] else ""))
        st.dataframe(pd.DataFrame(r["rows"], columns=r["columns"]), hide_index=True, use_container_width=True)

elif page == "Data assistant":
    st.subheader("Ask your data")
    st.info("Grounded natural-language analytics using rules and exact dataset column names. No LLM or API key.")
    prompts = ["Dataset summary", "Missing values", "Duplicate rows"]
    if num:
        metric = "Revenue" if "Revenue" in num else num[0]
        prompts += [f"Total {metric}"]
        if groups:
            prompts += [f"Total {metric} by " + ("Region" if "Region" in groups else groups[0])]
    suggested = st.selectbox("Try an example", prompts)
    prompt = st.chat_input("Ask a question about your dataset")
    if st.button("Ask example"):
        prompt = suggested
    if prompt:
        try:
            answer = a.ask(df, prompt)
            st.session_state.messages = (st.session_state.messages + [(prompt,answer)])[-15:]
        except Exception as exc:
            st.error(str(exc))
    for q,r in st.session_state.messages:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(r["answer"])
            if r["chart"]:
                show_chart(r["chart"])

elif page == "Machine learning":
    st.subheader("Model lab")
    st.caption("Compare two real scikit-learn models with train-only preprocessing and held-out evaluation.")
    task = st.radio("Prediction task", ["Regression", "Classification"], horizontal=True)
    targets = num if task=="Regression" else [c for c in cols if 2 <= df[c].nunique() <= 15]
    if not targets:
        st.warning("This dataset has no suitable target for the selected task.")
    else:
        preferred = "Delivery_Days" if task=="Regression" else "Delivery_Status"
        target = st.selectbox("Target column", targets, index=targets.index(preferred) if preferred in targets else 0, key=f"target_{rev}_{task}")
        features = st.multiselect("Input features", [c for c in cols if c != target],
                                  default=default_features(df,target), key=f"features_{rev}_{task}_{target}")
        st.caption("Avoid identifiers and columns that reveal the outcome. The cloud model lab trains on at most 12,000 rows for memory control.")
        signature = (rev, task, target, tuple(features))
        if st.button("Train & compare models", type="primary", disabled=not features):
            try:
                with st.spinner("Training two models…"):
                    training = df.sample(n=12000, random_state=42) if len(df)>12000 else df
                    result = a.train(training, target, features, task.lower())
                st.session_state.ml_result = (signature,result)
            except Exception as exc:
                st.session_state.ml_result = None
                st.error(str(exc))
        saved = st.session_state.ml_result
        if saved is not None and saved[0]==signature:
            r=saved[1]
            st.success(f"Training records: {r['train_rows']:,} · Held-out records: {r['test_rows']:,}")
            for box,m in zip(st.columns(2),r["results"]):
                with box:
                    with st.container(border=True):
                        st.subheader(m["model"])
                        for k,v in m["metrics"].items():
                            st.metric(k,f"{v:.3f}")
                        st.dataframe(pd.DataFrame(m["examples"]),hide_index=True,use_container_width=True)
            st.info(r["note"])
    st.caption("The built-in sample datasets are synthetic; their scores are not real-world business performance.")

st.divider()
st.caption("DataLens AI · Insight Studio · Python / pandas / SQLite / scikit-learn · Portfolio demo")
