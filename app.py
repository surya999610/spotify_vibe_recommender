import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
from sklearn.metrics.pairwise import euclidean_distances

st.set_page_config(page_title="Spotify Song Vibe Recommender", page_icon="🎧", layout="wide")
st.title("🎧 Spotify Song Vibe Recommender (K-Means + Euclidean Similarity)")

CLUSTER_LABELS = {
    0: "Cluster 0 — Upbeat Dance & Feel-Good Pop",
    1: "Cluster 1 — Soft Acoustic & Ambient",
    2: "Cluster 2 — High-Energy & Fast Tempo",
    3: "Cluster 3 — Rap, Hip-Hop & Spoken Word"
}

RADAR_FEATURES = [
    "danceability", "energy", "valence",
    "acousticness", "instrumentalness", "speechiness"
]

@st.cache_resource
def load_data():
    data = joblib.load("spotify_vibe_artifacts.pkl")
    tracks = data["tracks"].copy()
    tracks["display_label"] = (
        tracks["track_name"] + " — " + tracks["artists"] + " (" + tracks["track_genre"] + ")"
    )
    return tracks, data["X_scaled"], data["cluster_cols"], data["scaler"], data["kmeans"]

tracks, X_scaled, cluster_cols, scaler, kmeans = load_data()

# Highlighted Required Audio Features Guide at the top of the app
with st.expander("📋 Required Audio Features & Valid Ranges (Read Before Predicting Custom Songs)", expanded=True):
    st.markdown(
        f"To predict a song's **Vibe Cluster** and find matching tracks, your song must provide these **{len(cluster_cols)} numerical Spotify audio features** "
        "(exact column names required when uploading a CSV):"
    )
    all_schemas = [
        {"Column Name": "danceability", "Valid Range": "0.0 to 1.0", "Description": "How suitable a track is for dancing (0.0 = least, 1.0 = most)"},
        {"Column Name": "energy", "Valid Range": "0.0 to 1.0", "Description": "Perceptual intensity and activity (0.0 = calm, 1.0 = fast/loud)"},
        {"Column Name": "loudness", "Valid Range": "-60.0 to 0.0 dB", "Description": "Overall track loudness in decibels (typically -15 dB to -4 dB)"},
        {"Column Name": "speechiness", "Valid Range": "0.0 to 1.0", "Description": "Presence of spoken words (> 0.33 indicates rap/spoken word)"},
        {"Column Name": "acousticness", "Valid Range": "0.0 to 1.0", "Description": "Confidence that the track is acoustic (1.0 = purely acoustic)"},
        {"Column Name": "instrumentalness", "Valid Range": "0.0 to 1.0", "Description": "Predicts whether a track has no vocals (> 0.5 = instrumental)"},
        {"Column Name": "liveness", "Valid Range": "0.0 to 1.0", "Description": "Detects presence of an audience in the recording (> 0.8 = live track)"},
        {"Column Name": "valence", "Valid Range": "0.0 to 1.0", "Description": "Musical positiveness/happiness (0.0 = sad/dark, 1.0 = cheerful)"},
        {"Column Name": "tempo", "Valid Range": "40 to 220 BPM", "Description": "Estimated beats per minute (BPM)"}
    ]
    schema_df = pd.DataFrame([s for s in all_schemas if s["Column Name"] in cluster_cols])
    st.dataframe(schema_df, use_container_width=True, hide_index=True)

    # Provide a ready-to-download 3-row sample CSV template matching exact cluster_cols
    raw_samples = [
        {"track_name": "Sample Pop Track", "danceability": 0.74, "energy": 0.78, "loudness": -5.8, "speechiness": 0.06, "acousticness": 0.12, "instrumentalness": 0.00, "liveness": 0.14, "valence": 0.71, "tempo": 120.0},
        {"track_name": "Sample Chill Acoustic", "danceability": 0.45, "energy": 0.25, "loudness": -14.5, "speechiness": 0.04, "acousticness": 0.85, "instrumentalness": 0.10, "liveness": 0.11, "valence": 0.30, "tempo": 95.0},
        {"track_name": "Sample Rap Track", "danceability": 0.78, "energy": 0.65, "loudness": -7.2, "speechiness": 0.42, "acousticness": 0.18, "instrumentalness": 0.00, "liveness": 0.18, "valence": 0.55, "tempo": 105.0},
    ]
    template_cols = ["track_name"] + list(cluster_cols)
    sample_template = pd.DataFrame(raw_samples)[template_cols]
    st.download_button(
        label="⬇️ Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="spotify_sample_input_template.csv",
        mime="text/csv"
    )

st.sidebar.header("1. Choose Input Mode")
mode = st.sidebar.radio(
    "How would you like to predict?",
    ["Pick Existing Spotify Song", "Custom Audio Sliders (New Song)", "Upload New CSV"]
)

# MODE 1: Existing Song
if mode == "Pick Existing Spotify Song":
    genres = ["All Genres"] + sorted(tracks["track_genre"].unique().tolist())
    selected_genre = st.sidebar.selectbox("Filter by Genre", genres)
    filtered_idx = (
        tracks.index[tracks["track_genre"] == selected_genre].tolist()
        if selected_genre != "All Genres" else tracks.index.tolist()
    )
    selected_idx = st.sidebar.selectbox(
        "Choose a Track", options=filtered_idx,
        format_func=lambda i: tracks.at[i, "display_label"]
    )
    song_row = tracks.loc[selected_idx]
    query_vec = X_scaled[selected_idx].reshape(1, -1)
    song_cluster = int(song_row["cluster"])
    query_title = song_row["track_name"]
    exclude_idx = selected_idx

# MODE 2: Outside User Adjusts Audio Sliders
elif mode == "Custom Audio Sliders (New Song)":
    st.sidebar.subheader(f"Set Required {len(cluster_cols)} Audio Features")
    slider_configs = {
        "danceability": ("Danceability (0–1)", 0.0, 1.0, 0.72),
        "energy": ("Energy (0–1)", 0.0, 1.0, 0.75),
        "loudness": ("Loudness (-60 to 0 dB)", -60.0, 0.0, -6.5),
        "speechiness": ("Speechiness (0–1)", 0.0, 1.0, 0.07),
        "acousticness": ("Acousticness (0–1)", 0.0, 1.0, 0.15),
        "instrumentalness": ("Instrumentalness (0–1)", 0.0, 1.0, 0.01),
        "liveness": ("Liveness (0–1)", 0.0, 1.0, 0.15),
        "valence": ("Valence / Positivity (0–1)", 0.0, 1.0, 0.68),
        "tempo": ("Tempo (40–220 BPM)", 40.0, 220.0, 122.0),
    }

    slider_values = {}
    for col in cluster_cols:
        label, min_val, max_val, default_val = slider_configs[col]
        slider_values[col] = st.sidebar.slider(label, min_val, max_val, default_val)

    raw_input = pd.DataFrame([[slider_values[col] for col in cluster_cols]], columns=cluster_cols)

    query_vec = scaler.transform(raw_input)
    song_cluster = int(kmeans.predict(query_vec)[0])
    song_row = raw_input.iloc[0]
    query_title = "Custom Track"
    exclude_idx = None

# MODE 3: Outside User Uploads a New CSV
else:
    req_cols_formatted = ", ".join(f"`{c}`" for c in cluster_cols)
    st.sidebar.info(
        f"**Required CSV Columns ({len(cluster_cols)}):**\n"
        f"{req_cols_formatted}\n\n"
        "*(Optional: `track_name`, `artists`)*"
    )
    uploaded_file = st.sidebar.file_uploader(
        f"Upload CSV with {len(cluster_cols)} required audio columns", type=["csv"]
    )
    if uploaded_file is None:
        st.info("Upload your CSV in the sidebar (or download the sample template above to test).")
        st.stop()

    try:
        user_df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        st.error("🚨 The uploaded CSV file is completely empty. Please upload a valid CSV with headers and data.")
        st.stop()

    missing = [c for c in cluster_cols if c not in user_df.columns]
    if missing:
        st.error(f"🚨 Missing required columns: `{', '.join(missing)}`. Please include all {len(cluster_cols)} audio features.")
        st.stop()

    # Coerce non-numeric strings to NaN and drop incomplete rows safely
    for col in cluster_cols:
        user_df[col] = pd.to_numeric(user_df[col], errors="coerce")

    if user_df[cluster_cols].isnull().any().any():
        st.warning("Rows with missing or non-numeric audio feature values were automatically dropped before prediction.")
        user_df = user_df.dropna(subset=cluster_cols).reset_index(drop=True)

    # Guard against empty DataFrames (either headers-only or all rows dropped due to NaNs)
    if user_df.empty:
        st.error("🚨 No valid rows left to predict. Please ensure your CSV has complete numerical audio features.")
        st.stop()

    scaled_upload = scaler.transform(user_df[cluster_cols])
    pred_clusters = kmeans.predict(scaled_upload)
    user_df["Predicted Cluster"] = pred_clusters
    user_df["Predicted Vibe"] = user_df["Predicted Cluster"].map(CLUSTER_LABELS)

    st.subheader(f"Batch Vibe Predictions ({len(user_df)} Songs)")
    st.dataframe(user_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Predictions CSV",
        user_df.to_csv(index=False).encode("utf-8"),
        file_name="predicted_song_vibes.csv",
        mime="text/csv"
    )
    st.stop()

# Shared Display for Mode 1 & Mode 2
cluster_name = CLUSTER_LABELS.get(song_cluster, f"Cluster {song_cluster}")
cluster_indices = np.where((tracks["cluster"] == song_cluster).to_numpy())[0]
distances = euclidean_distances(query_vec, X_scaled[cluster_indices]).flatten()

sorted_order = np.argsort(distances)
rec_local = [i for i in sorted_order if cluster_indices[i] != exclude_idx][:10]
rec_global = cluster_indices[rec_local]
rec_dist = distances[rec_local]

recs_df = tracks.loc[rec_global, [
    "track_name", "artists", "track_genre", "popularity",
    "danceability", "energy", "valence", "tempo"
]].copy()
recs_df.insert(0, "Rank", range(1, 11))
recs_df["Similarity %"] = np.round(1 / (1 + rec_dist) * 100, 1)

st.success(f"**Predicted Vibe:** {cluster_name}")

left_col, right_col = st.columns([1, 1.4])
with left_col:
    st.subheader("Audio Fingerprint")
    sel_vals = [song_row[f] for f in RADAR_FEATURES]
    top_row = tracks.loc[rec_global[0]]
    top_vals = [top_row[f] for f in RADAR_FEATURES]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=sel_vals + [sel_vals[0]], theta=RADAR_FEATURES + [RADAR_FEATURES[0]],
        fill="toself", name=query_title[:25]
    ))
    fig.add_trace(go.Scatterpolar(
        r=top_vals + [top_vals[0]], theta=RADAR_FEATURES + [RADAR_FEATURES[0]],
        fill="toself", opacity=0.55, name=f"#1 Match: {top_row['track_name'][:25]}"
    ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), height=420)
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("Top 10 Matching Songs")
    st.dataframe(recs_df, use_container_width=True, hide_index=True)