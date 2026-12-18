
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Page configuration
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

# Title
st.title("🛍️ Mall Customer Segmentation")
st.write("Analyze customer behavior using Machine Learning and K-Means Clustering.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.info("Make sure Mall_Customers.csv is in the same folder as app.py.")
    st.stop()

# Clean column names
df.columns = df.columns.str.strip()

# Check required columns
required_columns = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

if not all(col in df.columns for col in required_columns):
    st.error("Required columns are missing from your dataset.")
    st.write("Available columns:", list(df.columns))
    st.stop()

# Convert selected columns to numeric
for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required_columns)

if len(df) < 3:
    st.error("The dataset needs at least 3 valid customer records.")
    st.stop()

# Sidebar
st.sidebar.title("Dashboard Settings")

st.sidebar.subheader("Choose Clusters")

k = st.sidebar.slider(
    "Number of clusters",
    min_value=2,
    max_value=min(10, len(df) - 1),
    value=5
)

# Select features
st.sidebar.subheader("Select Features")

features = st.sidebar.multiselect(
    "Choose customer features",
    required_columns,
    default=required_columns
)

if len(features) < 2:
    st.warning("Please select at least two features.")
    st.stop()

# Machine Learning
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(X_scaled)

# Silhouette Score
score = silhouette_score(X_scaled, df["Cluster"])

# Dashboard metrics
st.subheader("Customer Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    st.metric("Number of Clusters", k)

with col3:
    st.metric(
        "Average Age",
        f"{df['Age'].mean():.1f}"
    )

with col4:
    st.metric(
        "Silhouette Score",
        f"{score:.3f}"
    )

st.divider()

# Dataset section
st.subheader("📋 Customer Dataset")

st.dataframe(df, use_container_width=True)

# Cluster distribution
st.subheader("📊 Customer Cluster Distribution")

cluster_counts = df["Cluster"].value_counts().sort_index()

fig1, ax1 = plt.subplots(figsize=(9, 4))

ax1.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

ax1.set_xlabel("Cluster")
ax1.set_ylabel("Number of Customers")
ax1.set_title("Customers in Each Cluster")

st.pyplot(fig1)
plt.close(fig1)

# Cluster visualization
st.subheader("📈 Customer Segmentation Visualization")

x_feature = st.selectbox(
    "Select X-axis feature",
    features,
    index=0
)

y_feature = st.selectbox(
    "Select Y-axis feature",
    features,
    index=1
)

fig2, ax2 = plt.subplots(figsize=(10, 5))

scatter = ax2.scatter(
    df[x_feature],
    df[y_feature],
    c=df["Cluster"],
    cmap="viridis",
    s=70,
    alpha=0.8
)

ax2.set_xlabel(x_feature)
ax2.set_ylabel(y_feature)
ax2.set_title("K-Means Customer Segmentation")

fig2.colorbar(scatter, ax=ax2, label="Cluster")

st.pyplot(fig2)
plt.close(fig2)

# Cluster analysis
st.subheader("🔍 Cluster Analysis")

cluster_summary = df.groupby("Cluster")[required_columns].mean().round(2)

st.dataframe(cluster_summary, use_container_width=True)

# Cluster explanation
st.subheader("💡 Customer Group Insights")

for cluster in sorted(df["Cluster"].unique()):

    cluster_data = df[df["Cluster"] == cluster]

    avg_income = cluster_data["Annual Income (k$)"].mean()
    avg_spending = cluster_data["Spending Score (1-100)"].mean()

    st.write(f"**Cluster {cluster}**")
    st.write(f"- Number of customers: {len(cluster_data)}")
    st.write(f"- Average annual income: ${avg_income:.2f}k")
    st.write(f"- Average spending score: {avg_spending:.2f}")

    if avg_income >= 60 and avg_spending >= 60:
        st.write("Insight: High-income, high-spending customers.")

    elif avg_income >= 60 and avg_spending < 40:
        st.write("Insight: High-income, low-spending customers.")

    elif avg_income < 40 and avg_spending >= 60:
        st.write("Insight: Low-income, high-spending customers.")

    elif avg_income < 40 and avg_spending < 40:
        st.write("Insight: Low-income, low-spending customers.")

    else:
        st.write("Insight: Customers with moderate income or spending.")

    st.divider()

# Download results
st.subheader("⬇️ Download Segmentation Results")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Segmentation CSV",
    data=csv,
    file_name="customer_segmentation_results.csv",
    mime="text/csv"
)

# Footer
st.caption("Mall Customer Segmentation | Machine Learning | K-Means Clustering")
