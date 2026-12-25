import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from PIL import Image

# =========================================================
# KONFIGURASI
# =========================================================
RANDOM_STATE = 42
TEST_SIZE = 0.20
ALPHA = 0.5
ORB_FEATURES = 500
LOWE_RATIO = 0.75
TOP_K_VALUES = (5, 10)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DATASET_DIR = Path(__file__).parent / "Cultural_Dataset"

CATEGORY_MAP = {
    "batik": "Batik",
    "rumah_adat": "Rumah Adat",
    "rumah adat": "Rumah Adat",
    "alat_musik": "Alat Musik Tradisional",
    "alat musik": "Alat Musik Tradisional",
    "alat_musik_tradisional": "Alat Musik Tradisional",
    "pakaian_tradisional": "Pakaian Tradisional",
    "pakaian tradisional": "Pakaian Tradisional",
}

st.set_page_config(
    page_title="Image Retrieval Budaya Indonesia",
    page_icon="🧵",
    layout="wide",
)

st.title("🇮🇩 Image Retrieval Budaya Indonesia")
st.write(
    "Sistem pencarian gambar budaya Indonesia menggunakan "
    "Histogram HSV, ORB, dan kombinasi Histogram + ORB."
)


def normalize_category(folder_name):
    key = folder_name.strip().lower().replace("-", "_")
    return CATEGORY_MAP.get(
        key,
        folder_name.strip().replace("_", " ").title()
    )


def read_image(path):
    image = cv2.imread(str(path))
    return image


def extract_histogram_from_image(image):
    if image is None:
        return None
    image = cv2.resize(image, (256, 256))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )
    return cv2.normalize(hist, hist).flatten()


def extract_orb_from_image(image, orb):
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, descriptors = orb.detectAndCompute(gray, None)
    return descriptors


@st.cache_resource(show_spinner="Membaca dataset dan menyiapkan fitur gambar...")
def load_database(dataset_dir_string):
    dataset_path = Path(dataset_dir_string)
    rows = []

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {dataset_path}"
        )

    for root, _, filenames in os.walk(dataset_path):
        for filename in filenames:
            if filename.lower().endswith(IMAGE_EXTENSIONS):
                path = Path(root) / filename
                image = read_image(path)
                if image is not None:
                    category = normalize_category(Path(root).name)
                    rows.append({
                        "path": str(path),
                        "category": category,
                        "filename": filename,
                    })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            "Tidak ada gambar yang terbaca. Periksa isi folder Cultural_Dataset."
        )

    counts = df["category"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(
            "Setiap kategori harus memiliki minimal 2 gambar."
        )

    reference_df, query_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["category"],
    )
    reference_df = reference_df.reset_index(drop=True)
    query_df = query_df.reset_index(drop=True)

    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    hist_features = []
    orb_features = []

    for path in reference_df["path"]:
        image = read_image(path)
        hist_features.append(extract_histogram_from_image(image))
        orb_features.append(extract_orb_from_image(image, orb))

    reference_df["histogram"] = hist_features
    reference_df["orb"] = orb_features

    return df, reference_df, query_df, orb


def histogram_similarity(query_hist, ref_hist):
    if query_hist is None or ref_hist is None:
        return 0.0
    distance = cv2.compareHist(
        query_hist.astype(np.float32),
        ref_hist.astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA,
    )
    return float(np.clip(1.0 - distance, 0.0, 1.0))


def orb_similarity(query_desc, ref_desc, matcher):
    if query_desc is None or ref_desc is None:
        return 0.0
    if len(query_desc) == 0 or len(ref_desc) == 0:
        return 0.0

    pairs = matcher.knnMatch(query_desc, ref_desc, k=2)
    good_matches = []
    for pair in pairs:
        if len(pair) == 2:
            m, n = pair
            if m.distance < LOWE_RATIO * n.distance:
                good_matches.append(m)

    denominator = min(len(query_desc), len(ref_desc))
    if denominator == 0:
        return 0.0
    return len(good_matches) / denominator


def minmax_normalize(values):
    values = np.asarray(values, dtype=float)
    vmin = np.min(values)
    vmax = np.max(values)
    if np.isclose(vmax, vmin):
        return np.full(values.shape, 0.5)
    return (values - vmin) / (vmax - vmin)


def retrieve(query_image, method, reference_df, orb):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    query_hist = extract_histogram_from_image(query_image)
    query_desc = extract_orb_from_image(query_image, orb)

    hist_scores = []
    orb_scores = []

    for _, row in reference_df.iterrows():
        hist_scores.append(
            histogram_similarity(query_hist, row["histogram"])
        )
        orb_scores.append(
            orb_similarity(query_desc, row["orb"], matcher)
        )

    if method == "Histogram HSV":
        scores = np.asarray(hist_scores, dtype=float)
    elif method == "ORB":
        scores = np.asarray(orb_scores, dtype=float)
    else:
        hist_norm = minmax_normalize(hist_scores)
        orb_norm = minmax_normalize(orb_scores)
        scores = ALPHA * hist_norm + (1 - ALPHA) * orb_norm

    order = np.argsort(scores)[::-1]
    return order, scores[order]


def calculate_metrics(ranked_indices, query_category, reference_df):
    ranked_categories = reference_df.iloc[ranked_indices]["category"].tolist()
    relevant_total = int((reference_df["category"] == query_category).sum())
    relevance = np.array(
        [category == query_category for category in ranked_categories],
        dtype=int,
    )

    result = {}
    for k in TOP_K_VALUES:
        relevant_at_k = int(relevance[:k].sum())
        result[f"Precision@{k}"] = relevant_at_k / k
        result[f"Recall@{k}"] = (
            relevant_at_k / relevant_total if relevant_total > 0 else 0.0
        )

    cumulative_relevant = np.cumsum(relevance)
    precisions = [
        cumulative_relevant[i] / (i + 1)
        for i, is_relevant in enumerate(relevance)
        if is_relevant
    ]
    result["AP"] = (
        sum(precisions) / relevant_total if relevant_total > 0 else 0.0
    )
    return result


def run_evaluation(query_df, reference_df, orb):
    methods = ["Histogram HSV", "ORB", "Histogram + ORB"]
    rows = []
    progress = st.progress(0, text="Menghitung evaluasi semua query...")
    total_steps = max(1, len(methods) * len(query_df))
    step = 0

    for method in methods:
        method_metrics = []
        method_times = []

        for _, qrow in query_df.iterrows():
            query_image = read_image(qrow["path"])
            start = time.perf_counter()
            ranked_indices, _ = retrieve(
                query_image, method, reference_df, orb
            )
            elapsed = time.perf_counter() - start
            method_times.append(elapsed)

            metrics = calculate_metrics(
                ranked_indices, qrow["category"], reference_df
            )
            method_metrics.append(metrics)

            step += 1
            progress.progress(
                min(step / total_steps, 1.0),
                text=f"Mengevaluasi {method}..."
            )

        rows.append({
            "Metode": method,
            "Precision@5": np.mean([m["Precision@5"] for m in method_metrics]),
            "Precision@10": np.mean([m["Precision@10"] for m in method_metrics]),
            "Recall@5": np.mean([m["Recall@5"] for m in method_metrics]),
            "Recall@10": np.mean([m["Recall@10"] for m in method_metrics]),
            "mAP": np.mean([m["AP"] for m in method_metrics]),
            "Rata-rata Waktu (detik)": np.mean(method_times),
        })

    progress.empty()
    return pd.DataFrame(rows)


# =========================================================
# MEMUAT DATASET
# =========================================================
try:
    df, reference_df, query_df, orb = load_database(str(DATASET_DIR))
except Exception as error:
    st.error(f"Gagal memuat dataset: {error}")
    st.info(
        "Pastikan folder Cultural_Dataset berada satu tingkat dengan app.py "
        "dan berisi subfolder kategori gambar."
    )
    st.stop()

with st.sidebar:
    st.header("Informasi Dataset")
    st.metric("Total gambar", len(df))
    st.metric("Gambar referensi", len(reference_df))
    st.metric("Gambar query evaluasi", len(query_df))
    st.write("**Jumlah gambar per kategori**")
    st.dataframe(
        df["category"].value_counts().rename("Jumlah").to_frame(),
        use_container_width=True,
    )
    st.divider()
    st.caption("Pembagian dataset: 80% referensi dan 20% query.")
    st.caption("Random state: 42 | ORB features: 500 | Alpha: 0.5")

tab_search, tab_evaluation, tab_about = st.tabs(
    ["🔎 Image Retrieval", "📊 Evaluasi Metode", "ℹ️ Tentang Project"]
)

with tab_search:
    st.subheader("Cari gambar budaya yang mirip")
    left, right = st.columns([1, 1])

    with left:
        uploaded_file = st.file_uploader(
            "Upload gambar query",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Pilih gambar budaya Indonesia yang ingin dicari kemiripannya.",
        )
        method = st.selectbox(
            "Pilih metode retrieval",
            ["Histogram HSV", "ORB", "Histogram + ORB"],
        )
        top_k = st.selectbox("Jumlah hasil", [5, 10], index=0)

    if uploaded_file is not None:
        file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
        query_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if query_image is None:
            st.error("Gambar tidak dapat dibaca. Coba file gambar lain.")
        else:
            with right:
                st.write("**Gambar query**")
                st.image(
                    cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB),
                    caption=uploaded_file.name,
                    use_container_width=True,
                )

            if st.button("🔍 Cari Gambar", type="primary", use_container_width=True):
                with st.spinner("Sedang mencari gambar yang paling mirip..."):
                    start = time.perf_counter()
                    order, scores = retrieve(
                        query_image, method, reference_df, orb
                    )
                    elapsed = time.perf_counter() - start

                st.success(
                    f"Pencarian selesai menggunakan {method} "
                    f"dalam {elapsed:.4f} detik."
                )
                st.subheader(f"Top-{top_k} Hasil Retrieval")

                result_rows = []
                display_count = min(top_k, len(order))
                columns = st.columns(min(5, display_count))

                for rank in range(display_count):
                    ref_row = reference_df.iloc[int(order[rank])]
                    image = read_image(ref_row["path"])
                    with columns[rank % len(columns)]:
                        st.image(
                            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                            use_container_width=True,
                        )
                        st.markdown(f"**Rank {rank + 1}**")
                        st.caption(ref_row["category"])
                        st.caption(f"Similarity: {scores[rank]:.4f}")

                    result_rows.append({
                        "Rank": rank + 1,
                        "Nama File": ref_row["filename"],
                        "Kategori": ref_row["category"],
                        "Similarity Score": round(float(scores[rank]), 4),
                    })

                st.dataframe(
                    pd.DataFrame(result_rows),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.info("Upload gambar terlebih dahulu untuk memulai pencarian.")

with tab_evaluation:
    st.subheader("Evaluasi kinerja tiga metode")
    st.write(
        "Evaluasi menggunakan gambar query dari pembagian dataset 20%. "
        "Relevansi ditentukan berdasarkan kesamaan kategori gambar."
    )
    if st.button("▶ Jalankan Evaluasi", type="primary"):
        evaluation_df = run_evaluation(query_df, reference_df, orb)
        st.session_state["evaluation_df"] = evaluation_df

    if "evaluation_df" in st.session_state:
        evaluation_df = st.session_state["evaluation_df"]
        st.dataframe(
            evaluation_df.round(4),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Perbandingan mAP**")
        st.bar_chart(evaluation_df.set_index("Metode")[["mAP"]])

        st.markdown("**Rata-rata waktu pencarian**")
        st.bar_chart(
            evaluation_df.set_index("Metode")[["Rata-rata Waktu (detik)"]]
        )

        csv = evaluation_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download hasil evaluasi CSV",
            data=csv,
            file_name="hasil_evaluasi_image_retrieval.csv",
            mime="text/csv",
        )
    else:
        st.info("Klik tombol Jalankan Evaluasi untuk menghitung metrik.")

with tab_about:
    st.subheader("Tentang Image Retrieval Budaya Indonesia")
    st.write(
        "Project ini mengimplementasikan sistem pencarian gambar berdasarkan "
        "kemiripan visual pada dataset budaya Indonesia."
    )
    st.markdown(
        """
        **Kategori dataset**
        - Alat Musik Tradisional
        - Batik
        - Pakaian Tradisional
        - Rumah Adat

        **Metode yang dibandingkan**
        1. Histogram HSV — membandingkan distribusi warna menggunakan jarak Bhattacharyya.
        2. ORB — menggunakan fitur lokal dan pencocokan descriptor dengan rasio Lowe.
        3. Histogram + ORB — menggabungkan skor fitur warna dan fitur lokal dengan bobot alpha 0,5.

        **Metrik evaluasi**
        - Precision@5 dan Precision@10
        - Recall@5 dan Recall@10
        - Mean Average Precision (mAP)
        - Rata-rata waktu pencarian
        """
    )

st.divider()
st.caption(
    "Image Retrieval Budaya Indonesia | Implementasi berbasis OpenCV, "
    "NumPy, Pandas, scikit-learn, dan Streamlit."
)
