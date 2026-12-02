from __future__ import annotations

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="ScentLab | Perfume Intelligence", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

# ---------- Visual system ----------
GOLD = "#D7B56D"
BG = "#0B0D10"
PANEL = "#14181E"
MUTED = "#9AA3AE"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root {{ color-scheme: dark; }}
.stApp {{ background: radial-gradient(ellipse at 80% 0%, #252018 0%, {BG} 42%); color:#F4F0E8; font-family:'DM Sans',sans-serif; }}
[data-testid="stSidebar"] {{ background:#101318; border-right:1px solid #29251D; }}
.block-container {{ padding-top:2.2rem; padding-bottom:3rem; max-width:1450px; }}
h1,h2,h3 {{ font-family:'Playfair Display',serif !important; letter-spacing:.2px; }}
.hero {{ padding:2rem 2.2rem; border:1px solid #3B3325; border-radius:22px; background:linear-gradient(115deg,rgba(215,181,109,.13),rgba(20,24,30,.94) 48%,rgba(20,24,30,.7)); margin-bottom:1.5rem; }}
.eyebrow {{ color:{GOLD}; text-transform:uppercase; letter-spacing:3px; font-size:.72rem; font-weight:700; }}
.hero-title {{ font-family:'Playfair Display',serif; font-size:clamp(2.3rem,5vw,4.2rem); line-height:1.05; margin:.45rem 0 .7rem; color:#F7F0E2; }}
.hero-copy {{ color:#B9B5AC; max-width:760px; font-size:1rem; line-height:1.65; }}
.metric {{ background:linear-gradient(145deg,#191E25,#11151A); border:1px solid #30343A; border-radius:16px; padding:1.05rem 1.15rem; min-height:112px; }}
.metric-label {{ color:#9AA3AE; font-size:.76rem; text-transform:uppercase; letter-spacing:1.3px; }}
.metric-value {{ color:#F4E9D2; font-size:1.85rem; font-weight:700; margin-top:.35rem; }}
.metric-note {{ color:#9AA3AE; font-size:.75rem; margin-top:.15rem; }}
.section-kicker {{ color:{GOLD}; text-transform:uppercase; letter-spacing:2px; font-size:.7rem; font-weight:700; margin-bottom:.25rem; }}
.panel {{ background:{PANEL}; border:1px solid #2B3037; border-radius:16px; padding:1.1rem 1.2rem; }}
div[data-testid="stTabs"] button {{ color:#B9B5AC; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color:{GOLD}; border-bottom-color:{GOLD}; }}
.stButton>button {{ border:1px solid #B99552; background:linear-gradient(100deg,#D7B56D,#B78B45); color:#111; border-radius:10px; font-weight:700; }}
.stDownloadButton>button {{ border:1px solid #8F754A; color:#EAD8B2; background:#1B1B19; border-radius:10px; }}
[data-testid="stFileUploader"] {{ background:#171B21; border:1px dashed #665638; border-radius:14px; padding:.6rem; }}
small, .muted {{ color:{MUTED}; }}
footer {{ visibility:hidden; }}
</style>
""", unsafe_allow_html=True)

# ---------- Data loading ----------

def read_upload(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        raw = pd.read_csv(uploaded_file)
    else:
        raw = pd.read_excel(uploaded_file, header=0)

    if raw.empty or raw.shape[1] < 2:
        raise ValueError(
            "The uploaded file must contain at least two columns."
        )

    # Detect notebook format:
    # Rows = fragrance feature IDs
    # Columns = perfumes

    first_numeric = pd.to_numeric(
        raw.iloc[:, 0], errors="coerce"
    ).notna().mean()

    other_numeric = raw.iloc[:, 1:].apply(
        pd.to_numeric, errors="coerce"
    ).notna().mean().mean()

    if first_numeric >= 0.75 and other_numeric >= 0.75:

        feature_col = raw.columns[0]
        perfume_cols = list(raw.columns[1:])

        # Convert fragrance IDs and perfume values to numeric
        raw[feature_col] = pd.to_numeric(
            raw[feature_col], errors="coerce"
        )

        raw[perfume_cols] = raw[perfume_cols].apply(
            pd.to_numeric, errors="coerce"
        )

        raw = raw.dropna(subset=[feature_col])

        # Combine repeated fragrance IDs using their mean
        grouped = raw.groupby(feature_col)[perfume_cols].mean()

        # Convert into perfume-wise dataset
        tidy = grouped.T

        tidy.index.name = "Perfume"
        tidy = tidy.reset_index()

    else:
        tidy = raw.copy()
        tidy = tidy.rename(
            columns={tidy.columns[0]: "Perfume"}
        )

    tidy["Perfume"] = tidy["Perfume"].astype(str)

    tidy = tidy.loc[
        tidy["Perfume"].str.strip().ne("")
    ]

    return tidy



def prepare_features(data: pd.DataFrame, missing_strategy: str):
    if "Perfume" not in data.columns:
        data = data.rename(columns={data.columns[0]: "Perfume"})
    names = data["Perfume"].astype(str).reset_index(drop=True)
    numeric = data.drop(columns=["Perfume"]).apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, numeric.notna().any()]
    if numeric.shape[1] < 2:
        raise ValueError("At least two numeric fragrance features are required.")
    if missing_strategy == "Drop incomplete rows":
        keep = numeric.notna().all(axis=1)
        numeric, names = numeric.loc[keep].reset_index(drop=True), names.loc[keep].reset_index(drop=True)
    else:
        numeric = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(numeric), columns=numeric.columns)
    if len(numeric) < 3:
        raise ValueError("At least three perfumes with valid numeric data are required for clustering.")
    if numeric.nunique(dropna=False).max() <= 1 and numeric.shape[1] < 2:
        raise ValueError("The selected data does not contain enough variation.")
    # Remove constant columns, which do not help distance-based clustering.
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.shape[1] < 2:
        raise ValueError("At least two non-constant numeric features are required.")
    return names, numeric


def fit_models(X_scaled: np.ndarray, k: int, seed: int):
    n = len(X_scaled)
    k = min(max(2, k), n - 1)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels_km = km.fit_predict(X_scaled)
    agg = AgglomerativeClustering(n_clusters=k)
    labels_agg = agg.fit_predict(X_scaled)
    gmm = GaussianMixture(n_components=k, random_state=seed, reg_covar=0.0001)
    labels_gmm = gmm.fit_predict(X_scaled)
    labels = {"K-Means": labels_km, "Agglomerative": labels_agg, "GMM": labels_gmm}
    scores = {}
    for name, lab in labels.items():
        scores[name] = float(silhouette_score(X_scaled, lab)) if len(np.unique(lab)) > 1 else float("nan")
    return labels, scores, km


def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

# ---------- Sidebar ----------
st.sidebar.markdown('<div class="eyebrow">SCENTLAB / CONTROL ROOM</div>', unsafe_allow_html=True)
st.sidebar.title("Analysis settings")
st.sidebar.caption("Upload your fragrance matrix and explore the clustering models from the research notebook.")
upload = st.sidebar.file_uploader("Upload perfume dataset", type=["xlsx", "xls", "csv"], help="Supports the notebook layout (fragrance-note rows, perfume columns) and tidy layout (one perfume per row).")
missing_strategy = st.sidebar.selectbox("Missing-value handling", ["Median imputation", "Drop incomplete rows"])
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
st.sidebar.markdown("---")
st.sidebar.markdown("**Notebook methodology**")
st.sidebar.markdown("1. Convert perfume data to a numeric feature matrix\n2. Standardize using StandardScaler\n3. Evaluate K with the elbow curve\n4. Compare K-Means, Agglomerative & GMM\n5. Select the highest silhouette score")
st.sidebar.caption("The original notebook selected K = 3. This app recalculates scores from the uploaded data.")

# ---------- Header ----------
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">FRAGRANCE DATA • UNSUPERVISED LEARNING</div>
  <div class="hero-title">ScentLab <span style="color:{GOLD}">Intelligence</span></div>
  <div class="hero-copy">Discover hidden similarities across perfumes. Explore fragrance profiles, compare clustering algorithms, and reveal data-driven scent families through an elegant analytical workspace.</div>
</div>
""", unsafe_allow_html=True)

if upload is None:
    st.info("Upload your **Perfume_Fragrance_Updated.xlsx** workbook in the sidebar to run the analysis. The app is ready for the same feature-row / perfume-column layout used in your notebook.")
    a,b,c = st.columns(3)
    with a: metric_card("Algorithms", "03", "K-Means · Agglomerative · GMM")
    with b: metric_card("Scaling", "Z-score", "StandardScaler")
    with c: metric_card("Evaluation", "Silhouette", "Higher score indicates better-separated clusters")
    st.markdown("### Dataset format")
    st.markdown("Your original workbook format is supported automatically: first column = fragrance-note feature identifiers; each remaining column = a perfume. A tidy CSV/XLSX with one perfume per row is also supported.")
    st.code("Perfume,Feature_A,Feature_B,Feature_C\nPerfume Alpha,12.4,8.1,5.7\nPerfume Beta,10.2,7.9,6.3\nPerfume Gamma,4.1,12.2,9.8", language="csv")
    st.stop()

try:
    tidy = read_upload(upload)
    names, features = prepare_features(tidy, missing_strategy)
except Exception as exc:
    st.error(f"Could not prepare this dataset: {exc}")
    st.stop()

n_samples, n_features = features.shape
if n_samples < 4:
    st.error("At least four valid perfumes are recommended so the app can compare clusters reliably.")
    st.stop()

max_k = min(8, n_samples - 1)
selected_k = st.sidebar.slider("Number of clusters (K)", min_value=2, max_value=max_k, value=min(3, max_k))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
labels_by_model, scores, kmeans_model = fit_models(X_scaled, selected_k, int(seed))
best_model = max(scores, key=lambda key: scores[key] if np.isfinite(scores[key]) else -np.inf)
best_score = scores[best_model]
final_labels = labels_by_model[best_model]

# Elbow values mirror the notebook's K range, constrained by sample count.
elbow_ks = list(range(1, min(8, n_samples - 1) + 1))
wcss = []
for k in elbow_ks:
    model = KMeans(n_clusters=k, random_state=int(seed), n_init=10)
    model.fit(X_scaled)
    wcss.append(float(model.inertia_))

result = pd.DataFrame({"Perfume": names, "Cluster": final_labels + 1})
for model_name, model_labels in labels_by_model.items():
    result[f"{model_name} Cluster"] = model_labels + 1
result["Cluster"] = result["Cluster"].astype(int)

# ---------- Overview ----------
st.markdown('<div class="section-kicker">01 / ANALYSIS OVERVIEW</div>', unsafe_allow_html=True)
st.header("Your fragrance landscape")
c1,c2,c3,c4 = st.columns(4)
with c1: metric_card("Perfumes analysed", f"{n_samples:,}", "Rows in the prepared feature matrix")
with c2: metric_card("Fragrance features", f"{n_features:,}", "Numeric variables used for clustering")
with c3: metric_card("Selected clusters", str(selected_k), "Current K setting")
with c4: metric_card("Best silhouette", f"{best_score:.3f}", best_model)

st.markdown("### Algorithm performance")
score_df = pd.DataFrame({"Algorithm": list(scores.keys()), "Silhouette Score": list(scores.values())}).sort_values("Silhouette Score", ascending=False)
left,right = st.columns([1.25,1])
with left:
    fig = px.bar(score_df, x="Algorithm", y="Silhouette Score", color="Algorithm", text_auto=".3f", template="plotly_dark", color_discrete_sequence=["#D7B56D","#9D8B6A","#78939A"])
    fig.update_layout(height=340, showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=20,b=10), yaxis_title="Silhouette score")
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("**How to read the score**")
    st.write("Silhouette score measures how well each perfume fits its assigned cluster compared with neighbouring clusters. Values closer to +1 generally indicate better-separated groups.")
    st.markdown(f"**Current leader:** {best_model}  ")
    st.markdown(f"**Score:** {best_score:.4f}  ")
    st.caption("The winning model is selected from the current uploaded dataset and settings—not hard-coded notebook results.")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------- Tabs ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Cluster map", "Model comparison", "Explore perfumes", "Feature insights", "Export results"])
with tab1:
    st.markdown("### Perfume similarity map")
    st.caption("PCA projects the standardized feature space into two dimensions for visualization. Cluster assignments are computed in the full feature space.")
    pca = PCA(n_components=2, random_state=int(seed))
    coords = pca.fit_transform(X_scaled)
    plot_df = pd.DataFrame({"Perfume": names, "PC 1": coords[:,0], "PC 2": coords[:,1], "Cluster": [f"Cluster {x}" for x in final_labels + 1]})
    fig = px.scatter(plot_df, x="PC 1", y="PC 2", color="Cluster", hover_name="Perfume", template="plotly_dark", color_discrete_sequence=["#D7B56D","#8CA4A0","#B68A78","#A99BC4","#8BA7C7"], height=550)
    fig.update_traces(marker=dict(size=13, line=dict(width=1,color="#F2E7D0")))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="Scent family", margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"The first two principal components explain {pca.explained_variance_ratio_.sum()*100:.1f}% of the standardized variance.")
    counts = result.groupby("Cluster").size().reset_index(name="Perfume count")
    st.markdown("#### Cluster distribution")
    dist = px.pie(counts, names=counts["Cluster"].map(lambda x:f"Cluster {x}"), values="Perfume count", hole=.65, template="plotly_dark", color_discrete_sequence=["#D7B56D","#8CA4A0","#B68A78","#A99BC4"])
    dist.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(dist, use_container_width=True)

with tab2:
    st.markdown("### Model evaluation")
    st.dataframe(score_df.style.format({"Silhouette Score":"{:.4f}"}).highlight_max(subset=["Silhouette Score"], color="#4C452F"), use_container_width=True, hide_index=True)
    st.markdown("### K-Means elbow analysis")
    elbow_df = pd.DataFrame({"K": elbow_ks, "WCSS": wcss})
    fig = px.line(elbow_df, x="K", y="WCSS", markers=True, template="plotly_dark")
    fig.update_traces(line_color=GOLD, marker=dict(size=9))
    fig.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Agreement between algorithms")
    chosen = st.selectbox("Compare cluster assignments", ["K-Means vs Agglomerative", "K-Means vs GMM", "Agglomerative vs GMM"])
    m1,m2 = chosen.split(" vs ")
    cross = pd.crosstab(pd.Series(labels_by_model[m1]+1,name=m1), pd.Series(labels_by_model[m2]+1,name=m2))
    st.dataframe(cross, use_container_width=True)

with tab3:
    st.markdown("### Find a perfume")
    search = st.text_input("Search perfume name", placeholder="Type a perfume name...")
    selected_cluster = st.selectbox("Filter by cluster", ["All clusters"] + [f"Cluster {x}" for x in sorted(result.Cluster.unique())])
    view = result.copy()
    if search:
        view = view[view["Perfume"].str.contains(search, case=False, na=False)]
    if selected_cluster != "All clusters":
        view = view[view["Cluster"] == int(selected_cluster.split()[-1])]
    st.caption(f"Showing {len(view)} of {len(result)} perfumes")
    st.dataframe(view, use_container_width=True, hide_index=True)
    if not view.empty:
        chosen_perfume = st.selectbox("Inspect feature profile", view["Perfume"].tolist())
        row_idx = names[names == chosen_perfume].index[0]
        profile = features.iloc[row_idx].sort_values(ascending=False).head(12).sort_values()
        pf = px.bar(x=profile.values, y=profile.index, orientation="h", template="plotly_dark", labels={"x":"Feature value","y":"Fragrance feature"})
        pf.update_traces(marker_color=GOLD)
        pf.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(pf, use_container_width=True)

with tab4:
    st.markdown("### Feature-level exploration")
    f1,f2 = st.columns(2)
    with f1:
        feature = st.selectbox("Choose a feature", features.columns.tolist())
        hist = px.histogram(features, x=feature, nbins=20, template="plotly_dark", title=f"Distribution · {feature}")
        hist.update_traces(marker_color=GOLD)
        hist.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(hist, use_container_width=True)
    with f2:
        corr = features.corr(numeric_only=True)
        heat = px.imshow(corr, color_continuous_scale="Brwnyl", aspect="auto", title="Feature correlation")
        heat.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=40,b=10))
        st.plotly_chart(heat, use_container_width=True)
    st.markdown("### Descriptive statistics")
    st.dataframe(features.describe().T, use_container_width=True)

with tab5:
    st.markdown("### Export your analysis")
    st.write("Download the selected model's cluster assignments or the full comparison of all three algorithms.")
    one, two = st.columns(2)
    with one:
        st.markdown("**Final clustering result**")
        st.dataframe(result[["Perfume","Cluster"]], use_container_width=True, hide_index=True)
        st.download_button("Download final clusters · CSV", result[["Perfume","Cluster"]].to_csv(index=False).encode("utf-8"), file_name="perfume_cluster_assignments.csv", mime="text/csv", use_container_width=True)
    with two:
        st.markdown("**Full model comparison**")
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.download_button("Download all model labels · CSV", result.to_csv(index=False).encode("utf-8"), file_name="perfume_all_model_comparison.csv", mime="text/csv", use_container_width=True)
    st.download_button("Download silhouette scores · CSV", score_df.to_csv(index=False).encode("utf-8"), file_name="perfume_model_scores.csv", mime="text/csv")

st.markdown("---")
st.markdown(f'<div style="text-align:center;color:#777F89;font-size:.78rem;letter-spacing:1px">SCENTLAB INTELLIGENCE · BUILT WITH STREAMLIT · UNSUPERVISED MACHINE LEARNING</div>', unsafe_allow_html=True)
