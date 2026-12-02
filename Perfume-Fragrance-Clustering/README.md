# Perfume Fragrance Clustering | Unsupervised Machine Learning

An end-to-end unsupervised machine-learning project that explores similarities between perfume/fragrance profiles and groups perfumes into data-driven clusters. The repository contains the original Jupyter notebook, an interactive Streamlit dashboard, a sample input template, model-comparison outputs documented from the notebook, and instructions to reproduce the analysis.

> **Project scope:** This is an unsupervised-learning project. There is no labelled target column and no supervised prediction task. The algorithms discover groups from numerical fragrance features.

## Contents

- [Project objectives](#project-objectives)
- [Dataset and input formats](#dataset-and-input-formats)
- [Project workflow](#project-workflow)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Preprocessing](#preprocessing)
- [Clustering algorithms](#clustering-algorithms)
- [Choosing the number of clusters](#choosing-the-number-of-clusters)
- [Evaluation and notebook findings](#evaluation-and-notebook-findings)
- [Streamlit dashboard](#streamlit-dashboard)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Run the notebook](#run-the-notebook)
- [Run the dashboard](#run-the-dashboard)
- [Input data guidance](#input-data-guidance)
- [Limitations and future improvements](#limitations-and-future-improvements)

## Project objectives

1. Explore numerical fragrance measurements and their distributions.
2. Prepare a perfume-wise feature matrix suitable for distance- and probability-based clustering.
3. Standardize numerical features so variables on larger scales do not dominate distance calculations.
4. Use the K-Means elbow method and silhouette analysis to investigate a suitable cluster count.
5. Compare K-Means, Agglomerative Clustering, and Gaussian Mixture Model (GMM).
6. Visualize cluster assignments and inspect which perfumes belong to each group.
7. Provide an interactive dashboard to upload a dataset, rerun clustering, compare models, and export assignments.

## Dataset and input formats

The original notebook was developed around a workbook named `Perfume_Fragrance_Updated.xlsx`. That original workbook was **not included in the files supplied for this repository build**. The repository therefore includes `data/perfume_dataset_template.csv` as a small example of the tidy input format; it is not the original research dataset and its rows must not be treated as the notebook's experimental results.

The notebook's source workbook has the following reported structure:

- 28 rows and 20 columns in the original feature-row / perfume-column matrix.
- First column: `Fragrance Note` identifiers.
- Remaining 19 columns: perfume names.
- No missing cells and no exact duplicate rows in the inspected source workbook.
- Four fragrance-note identifiers occur more than once: `63529`, `64528`, `64526`, and `63514`.

The original notebook transposes the source matrix into a perfume-wise matrix (19 perfumes × 28 source rows). The Streamlit dashboard additionally supports consolidating repeated fragrance-note identifiers by taking the mean for each repeated identifier. This produces one column per unique feature ID (four unique IDs in the inspected workbook). These are two different feature-construction choices; consequently, the dashboard's scores can differ from the notebook's recorded scores.

### Supported dashboard formats

**Format A — original matrix layout**

- First column contains numeric fragrance-note / feature identifiers.
- Every remaining column represents a perfume.
- The dashboard detects this layout, groups repeated feature IDs by mean, and transposes it to one row per perfume.

**Format B — tidy perfume-wise layout**

- First column is the perfume name (or is renamed to `Perfume`).
- Remaining columns are numeric fragrance features.
- Each row represents one perfume.

A small example is provided in `data/perfume_dataset_template.csv`.

## Project workflow

```text
Raw fragrance data
       |
       v
Inspect shape, types, missing values and duplicates
       |
       v
Convert to one row per perfume
       |
       v
Handle missing values and remove constant features
       |
       v
StandardScaler
       |
       +-------------------+
       |                   |
       v                   v
K-Means elbow         Silhouette analysis
       |                   |
       +---------+---------+
                 |
                 v
       Fit clustering algorithms
       K-Means / Agglomerative / GMM
                 |
                 v
       Compare silhouette scores
                 |
                 v
       Visualize, inspect and export clusters
```

## Exploratory data analysis

The original notebook includes:

- Dataset preview and shape inspection.
- Data-type inspection.
- Total missing-value count.
- Duplicate-row count.
- Mean, median, standard deviation, minimum and maximum.
- Histograms of numerical fragrance variables.
- Boxplots to inspect spread and potential outliers.
- Correlation heatmap.
- IQR-based outlier counts.
- Before/after standardization inspection.

The original workbook inspection reported 28 × 20 dimensions, zero missing values, and zero duplicate rows. The notebook's IQR check reported potential outlier observations in several columns. Outlier flags were inspected, not automatically deleted.

## Preprocessing

The notebook and dashboard use the following core steps:

1. **Orientation:** convert the feature-row / perfume-column source layout to a perfume-wise matrix.
2. **Numeric conversion:** convert fragrance measurements to numeric values.
3. **Repeated feature IDs:** the dashboard groups duplicate feature IDs and averages their values before transposing.
4. **Missing values:** the dashboard allows median imputation or dropping incomplete perfume rows.
5. **Constant features:** remove columns with no variation because they cannot help distinguish clusters.
6. **Scaling:** apply `StandardScaler` (z-score standardization) before clustering.

Standardization is important because clustering algorithms based on distances can be dominated by variables with larger numerical ranges.

## Clustering algorithms

### 1. K-Means

K-Means partitions observations into `K` clusters by assigning each perfume to its nearest centroid and iteratively updating centroids.

- Notebook configuration: `n_clusters=3`, `random_state=42`, `n_init=10`.
- Uses WCSS/inertia for the elbow curve.
- Produces hard cluster assignments.

### 2. Agglomerative Clustering

Agglomerative clustering is a hierarchical, bottom-up method. It begins with individual observations and repeatedly merges clusters until the requested number of clusters remains.

- Notebook configuration: `n_clusters=3`.
- Produces hard cluster assignments.
- In the notebook, its silhouette score matched K-Means for the chosen configuration.

### 3. Gaussian Mixture Model (GMM)

GMM models the data as a mixture of Gaussian distributions and estimates the probability that each observation belongs to each component.

- Notebook configuration: `n_components=3`, `random_state=42`, `reg_covar=0.0001`.
- `fit_predict` assigns each perfume to its most likely component.
- Can represent clusters with different shapes and covariance structures.

## Choosing the number of clusters

The notebook evaluated K-Means for K values from 1 to 8 using within-cluster sum of squares (WCSS/inertia), and calculated silhouette scores for K values from 2 to 8.

Recorded K-Means silhouette scores:

| K | Silhouette score |
|---:|---:|
| 2 | 0.510 |
| 3 | **0.603** |
| 4 | 0.599 |
| 5 | 0.530 |
| 6 | 0.530 |
| 7 | 0.456 |
| 8 | 0.436 |

The notebook selected **K = 3**. K=3 had the highest recorded silhouette score in this tested range, although K=4 was close.

## Evaluation and notebook findings

Silhouette score measures how similar an observation is to its own cluster compared with other clusters. Its range is approximately -1 to +1; higher values generally indicate better-separated and more cohesive clusters. It is an internal clustering metric, not a prediction accuracy score.

Recorded results from the original notebook:

| Algorithm | Silhouette score |
|---|---:|
| K-Means | **0.603110** |
| Agglomerative Clustering | **0.603110** |
| Gaussian Mixture Model (GMM) | **0.392758** |

**Notebook conclusion:** K-Means and Agglomerative Clustering tied for the highest silhouette score at K=3. GMM produced a lower silhouette score on this experiment. Based on this metric and this dataset preparation, K-Means was selected as the best algorithm in the notebook.

### Notebook cluster membership

The original notebook's final selected model was K-Means. Its displayed groups were:

**Group 1**
- aday jmal
- amreaj
- rose
- solidmusk
- carolina_herrera

**Group 2**
- aood
- asgar_ali
- bukhoor
- bukhoor.1
- dehenalaod
- junaid
- kausar
- strawberry
- constrected2
- oudh_ma'alattar
- constrected

**Group 3**
- TeaTreeOil
- raspberry
- RoseMusk

The notebook also displayed a crosstab showing identical K-Means and Agglomerative assignments for the selected K=3 run. Cluster numeric IDs are arbitrary labels; cluster 0 is not inherently better or worse than cluster 1.

> **Reproducibility note:** These values and memberships are transcribed from the outputs saved in the supplied original notebook. They refer to the notebook's 19 × 28 transposed matrix. The dashboard consolidates repeated feature IDs and recomputes its scores from the uploaded file and current settings. Do not expect the dashboard to reproduce the exact notebook scores unless the data orientation, duplicate-feature handling, preprocessing, and model settings are identical.

## Streamlit dashboard

The Streamlit application is an interactive analysis interface for the unsupervised workflow. It does not contain a bundled copy of the original workbook; upload your source workbook or a tidy CSV/XLSX file through the sidebar.

### Dashboard capabilities

- Upload CSV, XLSX, or XLS files.
- Detect original feature-row / perfume-column format or tidy perfume-row format.
- Consolidate repeated feature identifiers by mean for the original matrix format.
- Choose median imputation or drop incomplete rows.
- Set the random seed and number of clusters.
- Standardize numeric features.
- Fit K-Means, Agglomerative Clustering, and GMM.
- Compare silhouette scores.
- View a PCA two-dimensional cluster map.
- View cluster-size distribution.
- Inspect K-Means elbow / WCSS analysis.
- Compare assignments between algorithms with a crosstab.
- Search perfumes and filter by cluster.
- Inspect individual perfume feature profiles.
- Explore feature distributions, correlations, and descriptive statistics.
- Download final cluster assignments, all algorithm labels, and silhouette-score comparison as CSV files.

PCA is used only to create a two-dimensional visualization. Clustering and silhouette scores are calculated in the full standardized feature space.

## Repository structure

```text
Perfume-Fragrance-Clustering/
│
├── app/
│   └── app.py
│
├── data/
│   └── perfume_dataset_template.csv
│
├── notebooks/
│   ├── perfume_unsupervised_original.ipynb
│   └── perfume_clustering_analysis.ipynb
│
├── reports/
│   └── README.md
│
├── .gitignore
├── README.md
└── requirements.txt
```

The supplied notebook is preserved unchanged as `perfume_unsupervised_original.ipynb`. A second working copy, `perfume_clustering_analysis.ipynb`, adds the missing Seaborn import, uses a local relative data path, and clears old cell outputs so you can rerun it cleanly. The `reports/` folder is reserved for exported figures, experiment notes, and future result files.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Perfume-Fragrance-Clustering
```

Replace the placeholder with the URL of your GitHub repository.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python directly or use the appropriate activation policy for your machine.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Open the corrected working copy:

`notebooks/perfume_clustering_analysis.ipynb`

Place your original workbook at `data/Perfume_Fragrance_Updated.xlsx` before running the notebook. The original workbook was not among the uploaded files, so it is not included in this repository package. The corrected working copy already uses the relative path `../data/Perfume_Fragrance_Updated.xlsx`. The untouched source notebook is also included for reference.

## Run the Streamlit dashboard

From the repository root:

```bash
python -m streamlit run app/app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`) and upload your fragrance dataset.

## Input data guidance

- Keep perfume names in a dedicated first column for tidy input.
- Keep fragrance measurements numeric.
- Do not include a target/label column; clustering is unsupervised.
- Avoid including IDs as numeric measurements in tidy format.
- For the original matrix format, the first column should contain numeric feature identifiers and remaining columns should be perfume measurements.
- Keep a backup of the raw source workbook before cleaning or aggregation.
- The supplied template is a format example only.

## Limitations and future improvements

- The original notebook contains only 19 perfume observations after transposition. Small datasets can make clustering scores unstable and sensitive to individual observations.
- The source contains repeated feature identifiers. The notebook and dashboard use different handling for these repeated IDs, so their results are not directly interchangeable.
- A high silhouette score does not prove that clusters correspond to real-world fragrance families or consumer preferences. Domain validation is required.
- GMM's probabilistic assignments could be explored further using membership probabilities.
- Cluster labels are arbitrary and may be permuted between algorithms or runs.
- PCA plots compress high-dimensional data into two dimensions and may hide some structure.
- Future work: compare additional linkage methods, inspect dendrograms, tune covariance settings for GMM, test alternative distance metrics, use stability analysis, and validate groups with fragrance-domain expertise.

## Author

**Atharva Bagul**

GitHub: [atharva7219](https://github.com/atharva7219)

---

If you use this project, please cite the original dataset source according to the source workbook's licensing and attribution requirements.
