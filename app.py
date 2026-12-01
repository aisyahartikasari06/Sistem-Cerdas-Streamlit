"""Australia Climate Intelligence System.

Dashboard analisis suhu maksimum rata-rata tahunan di Australia.
Model machine learning tunggal: Random Forest Regressor.

Menjalankan aplikasi (dari folder yang berisi app.py dan CSV):
    python -m streamlit run app.py

Setiap BAGIAN dijelaskan dalam PANDUAN_KODE_DAN_PRESENTASI.md.
Tidak ada emoji dalam kode ataupun teks antarmuka aplikasi.
"""

# =====================================================================
# BAGIAN 1 - IMPORT LIBRARY DAN KONFIGURASI APLIKASI
# Tujuan: Menyiapkan library untuk pengolahan data, visualisasi,
#         pembuatan model Random Forest, dan antarmuka Streamlit.
# Output: Aplikasi siap membuat halaman dashboard.
# =====================================================================
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Australia Climate Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2.8rem;}
    [data-testid="stMetric"] {
        background: rgba(70, 130, 180, 0.07);
        border: 1px solid rgba(100, 116, 139, 0.15);
        padding: 15px;
        border-radius: 12px;
    }
    h1 {letter-spacing: -0.025em;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = Path(__file__).resolve().parent / "AustralianAverageMaxTemp.csv"
REQUIRED_COLUMNS = ["lat", "long", "elev", "name", "Year", "Temp"]
FEATURE_COLUMNS = ["lat", "long", "elev", "Year"]
TEST_START_YEAR = 2015


# =====================================================================
# BAGIAN 2 - MEMBACA DAN MENYIAPKAN DATA (PREPROCESSING)
# Tujuan: Memastikan data memiliki kolom dan nilai yang dapat digunakan.
# Cara: Baca CSV, rapikan nama lokasi, periksa nilai kosong, tipe data,
#       duplikat, dan kombinasi lokasi-tahun yang tidak tercatat.
# Output: DataFrame bersih, ringkasan pemeriksaan, dan periode hilang.
# Interpretasi: Hanya data valid yang digunakan untuk EDA dan model.
# Catatan: Data suhu ekstrem tidak otomatis dihapus.
# =====================================================================
@st.cache_data(show_spinner=False)
def load_and_prepare_data(csv_path: str):
    raw = pd.read_csv(csv_path)
    absent_columns = [col for col in REQUIRED_COLUMNS if col not in raw.columns]
    if absent_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {absent_columns}")

    original_count = len(raw)
    original_missing = int(raw[REQUIRED_COLUMNS].isna().sum().sum())
    original_duplicates = int(raw.duplicated().sum())

    data = raw[REQUIRED_COLUMNS].copy()
    data["name"] = data["name"].astype("string").str.strip().str.upper()
    data["name"] = data["name"].replace("", pd.NA)

    for col in ["lat", "long", "elev", "Year", "Temp"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=REQUIRED_COLUMNS)
    data = data[
        data["lat"].between(-90, 90)
        & data["long"].between(-180, 180)
        & (data["Year"] % 1 == 0)
    ].copy()
    data["Year"] = data["Year"].astype(int)
    data = data.drop_duplicates(subset=["name", "Year"], keep="first")
    data = data.sort_values(["name", "Year"]).reset_index(drop=True)

    if data.empty:
        raise ValueError("Dataset tidak mempunyai baris valid setelah preprocessing.")

    all_combinations = pd.MultiIndex.from_product(
        [sorted(data["name"].unique()), range(data["Year"].min(), data["Year"].max() + 1)],
        names=["name", "Year"],
    )
    available_combinations = pd.MultiIndex.from_frame(data[["name", "Year"]])
    missing_combinations = all_combinations.difference(available_combinations).to_frame(index=False)

    quality_report = {
        "original_rows": original_count,
        "clean_rows": len(data),
        "missing_cells_before": original_missing,
        "duplicate_rows_before": original_duplicates,
        "removed_rows": original_count - len(data),
        "missing_location_years": len(missing_combinations),
    }
    return data, quality_report, missing_combinations


# =====================================================================
# BAGIAN 3 - PEMODELAN RANDOM FOREST REGRESSION
# Tujuan: Memperkirakan Temp (target Y) dari lat, long, elev, Year (X).
# Cara: Melatih model pada tahun 1975-2014 dan menguji pada 2015-2019.
# Output: Model terlatih, tabel prediksi pada data uji, serta metrik.
# Interpretasi: MAE/RMSE yang lebih kecil berarti error uji lebih kecil;
#              R2 lebih besar berarti performa lebih baik pada uji ini.
# Catatan: Random Forest tidak andal untuk ekstrapolasi jauh ke masa depan.
# =====================================================================
@st.cache_resource(show_spinner="Melatih model Random Forest...")
def train_random_forest(data: pd.DataFrame):
    training_data = data[data["Year"] < TEST_START_YEAR].copy()
    testing_data = data[data["Year"] >= TEST_START_YEAR].copy()

    if training_data.empty or testing_data.empty:
        raise ValueError("Data pelatihan/pengujian kosong. Periksa rentang tahun CSV.")

    X_train = training_data[FEATURE_COLUMNS]
    y_train = training_data["Temp"]
    X_test = testing_data[FEATURE_COLUMNS]
    y_test = testing_data["Temp"]

    model = RandomForestRegressor(
        n_estimators=180,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predicted))),
        "R2": float(r2_score(y_test, predicted)),
        "train_rows": len(training_data),
        "test_rows": len(testing_data),
    }

    test_results = testing_data[["name", "Year", "Temp"]].copy()
    test_results["Prediksi"] = predicted
    test_results["Kesalahan"] = test_results["Prediksi"] - test_results["Temp"]
    test_results["Kesalahan Absolut"] = test_results["Kesalahan"].abs()
    return model, test_results, metrics


# =====================================================================
# BAGIAN 4 - FUNGSI VISUALISASI YANG DIPAKAI BERULANG
# Tujuan: Menjaga kode menu tetap rapi dan tampilan konsisten.
# Output: Peta interaktif dan grafik yang menggunakan data asli.
# =====================================================================
def temperature_map(data: pd.DataFrame, focus_location=None):
    if focus_location is not None:
        sample = data[data["name"] == focus_location].head(1).copy()
        if sample.empty:
            return go.Figure()
        fig = px.scatter_map(
            sample,
            lat="lat",
            lon="long",
            hover_name="name",
            hover_data={"lat": ":.2f", "long": ":.2f", "elev": ":.0f"},
            center={"lat": float(sample.iloc[0]["lat"]), "lon": float(sample.iloc[0]["long"])},
            zoom=5.7,
            map_style="carto-positron",
        )
        fig.update_traces(marker={"size": 20, "color": "#E67E36", "opacity": 0.95})
    else:
        fig = px.scatter_map(
            data,
            lat="lat",
            lon="long",
            color="Temp",
            hover_name="name",
            hover_data={"Temp": ":.2f", "Year": True, "elev": ":.0f"},
            color_continuous_scale="Turbo",
            map_style="carto-positron",
            center={"lat": -25.3, "lon": 133.8},
            zoom=3.1,
            labels={"Temp": "Suhu (°C)"},
        )
        fig.update_traces(marker={"size": 12, "opacity": 0.92})
    fig.update_layout(height=465, margin=dict(l=0, r=0, t=0, b=0))
    return fig


def label_year_phase(year: int) -> str:
    """Menjelaskan apakah tahun pilihan termasuk periode latihan atau uji."""
    if year < TEST_START_YEAR:
        return (
            "Data pelatihan (1975-2014): tahun ini dipakai untuk melatih model. "
            "Kedekatan prediksi dengan data asli belum membuktikan kinerja pada data baru."
        )
    return (
        "Data pengujian (2015-2019): tahun ini tidak dipakai untuk melatih model. "
        "Hasilnya dapat digunakan untuk menilai kemampuan prediksi pada periode uji."
    )


def prediction_interpretation(prediction: float, actual: float | None) -> str:
    """Membuat kalimat yang mudah dibaca dari satu hasil prediksi."""
    if actual is None:
        return (
            f"Random Forest memperkirakan suhu maksimum rata-rata tahunan sebesar "
            f"{prediction:.2f} °C. Data suhu tercatat untuk lokasi dan tahun ini "
            "tidak tersedia, sehingga selisih prediksi tidak dapat dihitung."
        )

    difference = prediction - actual
    if abs(difference) < 0.005:
        comparison = "hampir sama dengan"
    elif difference < 0:
        comparison = "lebih rendah daripada"
    else:
        comparison = "lebih tinggi daripada"

    return (
        f"Model memperkirakan suhu sebesar {prediction:.2f} °C, sedangkan "
        f"suhu tercatat adalah {actual:.2f} °C. "
        f"Prediksi {comparison} data aktual, dengan selisih absolut "
        f"{abs(difference):.2f} °C."
    )


# =====================================================================
# BAGIAN 5 - MEMUAT DATA DAN MEMBUAT NAVIGASI STREAMLIT
# Tujuan: Menampilkan menu yang bisa diakses melalui sidebar.
# Menu: Overview, Location Explorer, Historical Trends, Prediksi, Evaluasi.
# Preprocessing tetap dijalankan, tetapi bukan menu utama.
# =====================================================================
if not DATA_PATH.exists():
    st.error(
        "File AustralianAverageMaxTemp.csv tidak ditemukan. "
        "Simpan CSV di folder yang sama dengan app.py."
    )
    st.stop()

try:
    df, report, missing_periods = load_and_prepare_data(str(DATA_PATH))
except Exception as error:
    st.error(f"Gagal membaca dataset: {error}")
    st.stop()

station_names = sorted(df["name"].unique().tolist())
min_year, max_year = int(df["Year"].min()), int(df["Year"].max())

st.sidebar.title("Australia Climate Intelligence")
st.sidebar.caption("Dashboard analisis suhu dan prediksi Random Forest")
menu = st.sidebar.radio(
    "Pilih halaman",
    [
        "Climate Overview",
        "Location Explorer",
        "Historical Trends",
        "AI Temperature Prediction",
        "Model Evaluation",
    ],
)
st.sidebar.divider()
st.sidebar.caption(f"Dataset: {len(df):,} baris | {len(station_names)} lokasi")
st.sidebar.caption("Suhu maksimum rata-rata tahunan; bukan cuaca real-time.")

st.title("Australia Climate Intelligence System")
st.caption("Analisis suhu maksimum rata-rata tahunan Australia berbasis Random Forest Regression")


# =====================================================================
# BAGIAN 6 - CLIMATE OVERVIEW
# Tujuan: Memberikan gambaran persebaran suhu pada tahun pilihan.
# Output: Ringkasan statistik, peta suhu, histogram, dan lokasi terpanas.
# =====================================================================
if menu == "Climate Overview":
    st.header("Climate Overview")
    st.write("Eksplorasi persebaran suhu maksimum rata-rata tahunan di seluruh lokasi pengamatan.")

    selected_year = st.select_slider("Pilih tahun pengamatan", options=list(range(min_year, max_year + 1)), value=max_year)
    year_data = df[df["Year"] == selected_year].copy()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Lokasi tersedia", f"{year_data['name'].nunique()}")
    col2.metric("Rata-rata lokasi", f"{year_data['Temp'].mean():.2f} °C")
    col3.metric("Suhu terendah", f"{year_data['Temp'].min():.2f} °C")
    col4.metric("Suhu tertinggi", f"{year_data['Temp'].max():.2f} °C")

    st.subheader("Peta persebaran suhu")
    st.plotly_chart(temperature_map(year_data), use_container_width=True)
    st.caption("Tiap titik mewakili satu lokasi pengamatan. Warna menunjukkan suhu maksimum rata-rata tahunan pada tahun terpilih.")

    left, right = st.columns(2)
    with left:
        st.subheader("Distribusi suhu")
        histogram = px.histogram(
            year_data, x="Temp", nbins=18,
            labels={"Temp": "Suhu maksimum rata-rata (°C)", "count": "Jumlah lokasi"},
            color_discrete_sequence=["#3178B8"],
        )
        histogram.update_layout(yaxis_title="Jumlah lokasi", margin=dict(t=12, b=20))
        st.plotly_chart(histogram, use_container_width=True)
    with right:
        st.subheader("10 lokasi dengan suhu tertinggi")
        top_stations = year_data.nlargest(10, "Temp").sort_values("Temp")
        rank_chart = px.bar(
            top_stations, x="Temp", y="name", orientation="h",
            labels={"Temp": "Suhu (°C)", "name": "Lokasi"},
            color="Temp", color_continuous_scale="YlOrRd",
        )
        rank_chart.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(t=12, b=20))
        st.plotly_chart(rank_chart, use_container_width=True)


# =====================================================================
# BAGIAN 7 - LOCATION EXPLORER
# Tujuan: Memudahkan pengguna mencari lokasi dengan dropdown searchable.
# Output: Peta lokasi, koordinat, ketinggian, dan suhu historis.
# Catatan: Searchable selectbox bisa diklik dan diketik (Streamlit).
# =====================================================================
elif menu == "Location Explorer":
    st.header("Location Explorer")
    st.write("Klik pilihan lokasi atau ketik namanya untuk mencari dari daftar 112 lokasi.")

    station = st.selectbox("Pilih atau ketik nama lokasi", station_names)
    station_data = df[df["name"] == station].sort_values("Year")
    first = station_data.iloc[0]
    valid_station_years = sorted(station_data["Year"].unique().tolist())
    selected_year = st.selectbox("Pilih tahun yang memiliki catatan", valid_station_years, index=len(valid_station_years)-1)
    actual = float(station_data.loc[station_data["Year"] == selected_year, "Temp"].iloc[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Suhu tahun terpilih", f"{actual:.2f} °C")
    c2.metric("Rata-rata historis", f"{station_data['Temp'].mean():.2f} °C")
    c3.metric("Ketinggian", f"{float(first['elev']):.0f} m")
    c4.metric("Jumlah tahun tercatat", f"{station_data['Year'].nunique()}")

    st.caption(f"Lokasi: {station} | Latitude: {first['lat']:.2f} | Longitude: {first['long']:.2f}")
    left, right = st.columns([1, 1.15])
    with left:
        st.subheader("Posisi lokasi")
        st.plotly_chart(temperature_map(station_data, focus_location=station), use_container_width=True)
    with right:
        st.subheader("Riwayat suhu lokasi")
        trend_chart = px.line(
            station_data, x="Year", y="Temp", markers=True,
            labels={"Year": "Tahun", "Temp": "Suhu maksimum rata-rata (°C)"},
        )
        trend_chart.update_traces(line_color="#3178B8")
        trend_chart.update_layout(height=465, margin=dict(t=12, b=20))
        st.plotly_chart(trend_chart, use_container_width=True)
    with st.expander("Lihat data suhu historis lokasi ini"):
        st.dataframe(station_data[["Year", "Temp"]].rename(columns={"Temp": "Suhu (°C)"}), hide_index=True, use_container_width=True)


# =====================================================================
# BAGIAN 8 - HISTORICAL TRENDS
# Tujuan: Mengamati perubahan suhu dan membandingkan dua lokasi.
# Output: Grafik suhu dari tahun ke tahun serta ringkasan perubahan.
# Catatan: Visualisasi tren bukan prediksi cuaca atau bukti sebab akibat.
# =====================================================================
elif menu == "Historical Trends":
    st.header("Historical Trends")
    st.write("Amati riwayat suhu dan bandingkan lokasi selama rentang tahun yang dipilih.")

    c1, c2 = st.columns(2)
    with c1:
        station_one = st.selectbox("Lokasi pertama", station_names)
    with c2:
        other_choices = ["Tidak dibandingkan"] + [name for name in station_names if name != station_one]
        station_two = st.selectbox("Bandingkan dengan lokasi lain (opsional)", other_choices)

    period = st.slider("Rentang tahun", min_value=min_year, max_value=max_year, value=(min_year, max_year))
    chosen_stations = [station_one] if station_two == "Tidak dibandingkan" else [station_one, station_two]
    trend_data = df[
        df["name"].isin(chosen_stations) & df["Year"].between(period[0], period[1])
    ].copy()

    fig = px.line(
        trend_data, x="Year", y="Temp", color="name", markers=True,
        labels={"Year": "Tahun", "Temp": "Suhu maksimum rata-rata (°C)", "name": "Lokasi"},
        color_discrete_sequence=["#3178B8", "#D97731"],
    )
    fig.update_layout(height=465, margin=dict(t=15, b=20), legend_title_text="Lokasi")
    st.plotly_chart(fig, use_container_width=True)

    summary = (
        trend_data.groupby("name", as_index=False)
        .agg(
            Tahun_Tercatat=("Year", "count"),
            Suhu_Rata_rata=("Temp", "mean"),
            Suhu_Minimum=("Temp", "min"),
            Suhu_Maksimum=("Temp", "max"),
        )
        .rename(columns={
            "name": "Lokasi", "Tahun_Tercatat": "Jumlah pengamatan",
            "Suhu_Rata_rata": "Rata-rata (°C)",
            "Suhu_Minimum": "Minimum (°C)",
            "Suhu_Maksimum": "Maksimum (°C)",
        })
    )
    st.subheader("Ringkasan periode")
    st.dataframe(summary.round(2), hide_index=True, use_container_width=True)
    st.caption("Grafik menggunakan suhu maksimum rata-rata tahunan yang tercatat, bukan suhu harian.")


# =====================================================================
# BAGIAN 9 - AI TEMPERATURE PREDICTION
# Tujuan: Memperkirakan suhu di lokasi dan tahun pilihan dari model RF.
# Output: Prediksi dan perbandingan dengan suhu tercatat jika tersedia.
# Interpretasi: Data uji 2015-2019 lebih sesuai untuk menilai model;
#              hasil 1975-2014 termasuk periode yang dipakai melatih.
# =====================================================================
elif menu == "AI Temperature Prediction":
    st.header("AI Temperature Prediction")
    st.write("Pilih lokasi dan tahun untuk mendapatkan estimasi suhu maksimum rata-rata tahunan menggunakan Random Forest.")

    model, results, metrics = train_random_forest(df)
    left, right = st.columns(2)
    with left:
        selected_location = st.selectbox("Pilih atau ketik nama lokasi", station_names)
    with right:
        selected_year = st.selectbox("Pilih tahun", list(range(min_year, max_year + 1)), index=max_year-min_year)

    site = df[df["name"] == selected_location].iloc[0]
    user_input = pd.DataFrame([{
        "lat": float(site["lat"]),
        "long": float(site["long"]),
        "elev": float(site["elev"]),
        "Year": int(selected_year),
    }], columns=FEATURE_COLUMNS)
    prediction = float(model.predict(user_input)[0])

    measured = df[(df["name"] == selected_location) & (df["Year"] == selected_year)]
    actual = float(measured.iloc[0]["Temp"]) if not measured.empty else None

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediksi Random Forest", f"{prediction:.2f} °C")
    col2.metric("Suhu tercatat", f"{actual:.2f} °C" if actual is not None else "Tidak tersedia")
    col3.metric("Selisih absolut", f"{abs(prediction - actual):.2f} °C" if actual is not None else "Tidak tersedia")

    st.subheader("Interpretasi hasil prediksi")
    st.write(prediction_interpretation(prediction, actual))

    st.info(label_year_phase(int(selected_year)))
    st.caption(
        "Model dilatih dengan data 1975-2014 dan diuji pada 2015-2019. "
        "Prediksi ini adalah suhu maksimum rata-rata tahunan, bukan suhu hari ini."
    )

    st.subheader("Lokasi yang dipilih")
    st.plotly_chart(temperature_map(df[df["name"] == selected_location], focus_location=selected_location), use_container_width=True)
    st.caption(
        f"Latitude: {float(site['lat']):.2f} | Longitude: {float(site['long']):.2f} | "
        f"Ketinggian: {float(site['elev']):.0f} m. "
        "Perkiraan ini bukan prakiraan cuaca saat ini dan bukan prediksi cuaca harian."
    )


# =====================================================================
# BAGIAN 10 - MODEL EVALUATION
# Tujuan: Mengukur kualitas prediksi Random Forest pada tahun 2015-2019.
# Output: MAE, RMSE, R2, scatter aktual vs prediksi, error, feature importance.
# Interpretasi: Kesalahan adalah pada suhu maksimum rata-rata tahunan.
# =====================================================================
elif menu == "Model Evaluation":
    st.header("Model Evaluation")
    st.write("Evaluasi Random Forest pada data pengujian tahun 2015-2019, yang tidak digunakan saat pelatihan.")

    model, results, metrics = train_random_forest(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['MAE']:.3f} °C")
    c2.metric("RMSE", f"{metrics['RMSE']:.3f} °C")
    c3.metric("R²", f"{metrics['R2']:.3f}")
    st.caption(
        f"Data pelatihan (1975-2014): {metrics['train_rows']:,} baris | "
        f"Data pengujian (2015-2019): {metrics['test_rows']:,} baris"
    )
    st.write(
        f"**Interpretasi evaluasi:** MAE {metrics['MAE']:.2f} °C berarti pada seluruh "
        "pengamatan data uji, besar kesalahan prediksi rata-rata sekitar "
        f"{metrics['MAE']:.2f} °C. RMSE {metrics['RMSE']:.2f} °C lebih "
        "menekankan kesalahan besar. "
        f"R² {metrics['R2']:.3f} menunjukkan seberapa baik model menjelaskan "
        "variasi suhu pada data uji."
    )
    st.caption(
        "Ketiga metrik dihitung dari seluruh data uji, bukan hanya dari lokasi "
        "dengan kesalahan terbesar."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Aktual vs prediksi")
        comparison = px.scatter(
            results, x="Temp", y="Prediksi", color="Kesalahan Absolut",
            hover_name="name", hover_data={"Year": True, "Kesalahan Absolut": ":.2f"},
            labels={"Temp": "Suhu aktual (°C)", "Prediksi": "Prediksi (°C)", "Kesalahan Absolut": "Error absolut"},
            color_continuous_scale="Blues",
            opacity=0.65,
        )
        low = min(float(results["Temp"].min()), float(results["Prediksi"].min()))
        high = max(float(results["Temp"].max()), float(results["Prediksi"].max()))
        comparison.add_trace(go.Scatter(
            x=[low, high], y=[low, high], mode="lines", name="Prediksi sempurna",
            line={"color": "#C94E40", "dash": "dash"},
        ))
        comparison.update_layout(height=440, margin=dict(t=12, b=20))
        st.plotly_chart(comparison, use_container_width=True)
    with right:
        st.subheader("Distribusi kesalahan")
        errors = px.histogram(
            results, x="Kesalahan", nbins=28,
            labels={"Kesalahan": "Prediksi - aktual (°C)"},
            color_discrete_sequence=["#D97731"],
        )
        errors.update_layout(height=440, yaxis_title="Jumlah pengamatan", margin=dict(t=12, b=20))
        st.plotly_chart(errors, use_container_width=True)

    st.subheader("Feature Importance Random Forest")
    feature_scores = pd.DataFrame({
        "Fitur": FEATURE_COLUMNS,
        "Importance": model.feature_importances_,
    }).sort_values("Importance")
    importance_chart = px.bar(
        feature_scores, x="Importance", y="Fitur", orientation="h",
        color_discrete_sequence=["#3178B8"],
    )
    importance_chart.update_layout(height=285, margin=dict(t=15, b=15))
    st.plotly_chart(importance_chart, use_container_width=True)
    st.caption("Feature importance menunjukkan kontribusi relatif fitur dalam model, bukan hubungan sebab-akibat.")

    with st.expander("Catatan preprocessing dan kualitas data"):
        st.write("Preprocessing dilakukan sebelum model dilatih dan bukan menu terpisah pada dashboard.")
        a, b, c = st.columns(3)
        a.metric("Nilai kosong awal", report["missing_cells_before"])
        b.metric("Baris duplikat awal", report["duplicate_rows_before"])
        c.metric("Kombinasi lokasi-tahun tidak tercatat", report["missing_location_years"])
        st.write(f"Baris awal: {report['original_rows']:,}; baris setelah penyiapan: {report['clean_rows']:,}.")
        st.caption("Nilai suhu yang tampak ekstrem tidak dibuang otomatis karena perlu verifikasi sumber data.")
        if not missing_periods.empty:
            st.dataframe(missing_periods, hide_index=True, use_container_width=True)

    with st.expander("Lihat 10 pengamatan dengan kesalahan prediksi terbesar"):
        st.write(
            "Tabel ini diurutkan dari selisih prediksi terbesar ke terkecil "
            "pada data **pengujian 2015-2019**. Ini bukan daftar 10 lokasi "
            "terpanas dan bukan gambaran rata-rata kesalahan seluruh model."
        )
        largest_errors = (
            results.nlargest(10, "Kesalahan Absolut")
            [["name", "Year", "Temp", "Prediksi", "Kesalahan Absolut"]]
            .rename(columns={
                "name": "Lokasi",
                "Year": "Tahun",
                "Temp": "Suhu Aktual (°C)",
                "Prediksi": "Prediksi RF (°C)",
                "Kesalahan Absolut": "Selisih Absolut (°C)",
            })
            .reset_index(drop=True)
        )
        st.dataframe(largest_errors.round(2), hide_index=True, use_container_width=True)
        st.caption(
            "Selisih absolut = |prediksi - suhu aktual|. "
            "Nilai besar berarti prediksi lebih jauh dari suhu tercatat."
        )

    with st.expander("Lihat seluruh hasil pengujian"):
        full_results = results[["name", "Year", "Temp", "Prediksi", "Kesalahan Absolut"]].rename(
            columns={
                "name": "Lokasi", "Year": "Tahun",
                "Temp": "Suhu Aktual (°C)",
                "Prediksi": "Prediksi RF (°C)",
                "Kesalahan Absolut": "Selisih Absolut (°C)",
            }
        )
        st.dataframe(full_results.round(2), hide_index=True, use_container_width=True)

st.divider()
st.caption("Sumber data: AustralianAverageMaxTemp.csv | Pengamatan historis 1975-2019. Aplikasi ini tidak menyediakan suhu real-time.")
