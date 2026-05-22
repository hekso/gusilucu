import pickle
from pathlib import Path

import Orange
import pandas as pd
import streamlit as st

DATA_PATH = Path("data/02_realisasi_anggaran_klasifikasi.csv")
MODEL_PATH = Path("model/Best_model.pkcls")


def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def predict_realisasi(model, jumlah_spm, revisi_dipa, deviasi_rpd_persen, skor_ikpa, tipe_satker):
    tipe_options = [
        "Dekonsentrasi",
        "Kantor Daerah",
        "Kantor Pusat",
        "Tugas Pembantuan",
    ]
    values = [
        float(jumlah_spm),
        float(revisi_dipa),
        float(deviasi_rpd_persen),
        float(skor_ikpa),
    ]
    values.extend([1.0 if tipe_satker == t else 0.0 for t in tipe_options])

    table = Orange.data.Table.from_list(model.domain, [values])
    raw_pred = model(table)
    proba = model.predict_proba(table)[0]
    labels = list(model.domain.class_var.values)
    predicted_index = int(raw_pred[0])
    predicted_label = labels[predicted_index]
    probabilities = {label: float(prob) for label, prob in zip(labels, proba)}

    return predicted_label, probabilities


def render_dashboard(df):
    st.header("📊 Dashboard Realisasi Anggaran")
    st.markdown(
        "Dashboard ini menampilkan ringkasan realisasi anggaran, distribusi capaian, dan filter interaktif. "
        "Pilih tab `Prediksi` untuk menggunakan model yang tersedia."
    )

    total = len(df)
    achieved_yes = (df["realisasi_tercapai_95persen"] == "Ya").sum()
    achieved_no = (df["realisasi_tercapai_95persen"] == "Tidak").sum()
    achieved_rate = 100 * achieved_yes / total if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total baris", f"{total}")
    c2.metric("Realisasi 95% = Ya", f"{achieved_yes}")
    c3.metric("Realisasi 95% = Tidak", f"{achieved_no}")
    c4.metric("Persentase tercapai", f"{achieved_rate:.1f}%")

    st.markdown("---")
    st.subheader("Filter Interaktif")
    with st.expander("Tampilkan filter data", expanded=True):
        kementerian = st.multiselect(
            "Nama Kementerian",
            options=sorted(df["nama_kementerian"].unique()),
            default=sorted(df["nama_kementerian"].unique()),
        )
        provinsi = st.multiselect(
            "Provinsi",
            options=sorted(df["provinsi"].unique()),
            default=sorted(df["provinsi"].unique()),
        )
        tipe_satker = st.multiselect(
            "Tipe Satker",
            options=sorted(df["tipe_satker"].unique()),
            default=sorted(df["tipe_satker"].unique()),
        )
        jenis_belanja = st.multiselect(
            "Jenis Belanja Utama",
            options=sorted(df["jenis_belanja_utama"].unique()),
            default=sorted(df["jenis_belanja_utama"].unique()),
        )
        capaian = st.multiselect(
            "Realisasi Tercapai 95%",
            options=sorted(df["realisasi_tercapai_95persen"].unique()),
            default=sorted(df["realisasi_tercapai_95persen"].unique()),
        )

    filtered = df.loc[
        df["nama_kementerian"].isin(kementerian)
        & df["provinsi"].isin(provinsi)
        & df["tipe_satker"].isin(tipe_satker)
        & df["jenis_belanja_utama"].isin(jenis_belanja)
        & df["realisasi_tercapai_95persen"].isin(capaian)
    ]

    st.subheader("Ringkasan setelah filter")
    st.write(f"Menampilkan {len(filtered)} baris yang sesuai filter.")
    st.dataframe(filtered.reset_index(drop=True), use_container_width=True)

    if len(filtered) > 0:
        st.markdown("---")
        col1, col2 = st.columns(2)
        success_rate = (
            filtered.groupby("tipe_satker")["realisasi_tercapai_95persen"]
            .apply(lambda x: (x == "Ya").mean() * 100)
            .sort_values(ascending=False)
        )
        col1.subheader("Persentase Capaian per Tipe Satker")
        col1.bar_chart(success_rate)

        trend = (
            filtered.groupby("jenis_belanja_utama")[
                ["realisasi_tw1_persen", "realisasi_tw2_persen", "realisasi_tw3_persen"]
            ]
            .mean()
            .sort_index()
        )
        col2.subheader("Rata-rata capaian triwulan per jenis belanja")
        col2.line_chart(trend)

        st.markdown("---")
        st.subheader("Analisis korelasi cepat")
        correlation = filtered[
            ["deviasi_rpd_persen", "skor_ikpa", "realisasi_tw3_persen"]
        ].corr()
        st.dataframe(correlation.style.format("{:.3f}"))

        pivot = (
            filtered.groupby(["tipe_satker", "realisasi_tercapai_95persen"])
            .size()
            .unstack(fill_value=0)
        )
        st.subheader("Jumlah capaian 95% berdasarkan tipe satker")
        st.dataframe(pivot)

    else:
        st.warning("Filter terlalu spesifik sehingga tidak ada data yang ditampilkan.")


def render_prediction(df, model):
    st.header("🧠 Prediksi Realisasi 95%")
    st.markdown(
        "Gunakan model `Best_model.pkcls` untuk memprediksi apakah realisasi akan tercapai 95%. "
        "Model ini bekerja dengan fitur utama dari dataset."
    )

    st.subheader("Pilih contoh input")
    example_codes = ["Manual input"] + df["kode_satker"].tolist()
    selected_code = st.selectbox("Pilih kode satker atau gunakan manual", example_codes)
    selected_row = None
    if selected_code != "Manual input":
        selected_row = df[df["kode_satker"] == selected_code].iloc[0]

    tipe_satker = st.selectbox(
        "Tipe Satker",
        options=["Dekonsentrasi", "Kantor Daerah", "Kantor Pusat", "Tugas Pembantuan"],
        index=(
            ["Dekonsentrasi", "Kantor Daerah", "Kantor Pusat", "Tugas Pembantuan"].index(
                selected_row["tipe_satker"]
            )
            if selected_row is not None
            else 0
        ),
    )
    jumlah_spm = st.number_input(
        "Jumlah SPM",
        min_value=0,
        max_value=1000,
        value=int(selected_row["jumlah_spm"] if selected_row is not None else 100),
        step=1,
    )
    revisi_dipa = st.number_input(
        "Jumlah revisi DIPA",
        min_value=0,
        max_value=20,
        value=int(selected_row["revisi_dipa"] if selected_row is not None else 2),
        step=1,
    )
    deviasi_rpd_persen = st.slider(
        "Deviasi RPD (%)",
        min_value=0.0,
        max_value=60.0,
        value=float(selected_row["deviasi_rpd_persen"] if selected_row is not None else 15.0),
        step=0.1,
    )
    skor_ikpa = st.slider(
        "Skor IKPA",
        min_value=0.0,
        max_value=100.0,
        value=float(selected_row["skor_ikpa"] if selected_row is not None else 85.0),
        step=0.1,
    )

    if st.button("Jalankan prediksi"):
        predicted_label, probabilities = predict_realisasi(
            model,
            jumlah_spm,
            revisi_dipa,
            deviasi_rpd_persen,
            skor_ikpa,
            tipe_satker,
        )

        st.success(f"Prediksi: **{predicted_label}**")
        probability_text = "  \n".join(
            [f"- {label}: {probabilities[label] * 100:.2f}%" for label in probabilities]
        )
        st.markdown(f"**Probabilitas:**\n{probability_text}")

        if selected_row is not None:
            st.markdown("---")
            st.subheader("Data contoh yang dipilih")
            st.write(selected_row[
                [
                    "kode_satker",
                    "nama_kementerian",
                    "provinsi",
                    "tipe_satker",
                    "jenis_belanja_utama",
                    "jumlah_spm",
                    "revisi_dipa",
                    "deviasi_rpd_persen",
                    "skor_ikpa",
                    "realisasi_tercapai_95persen",
                ]
            ])
            st.info(
                f"Actual realisasi 95%: **{selected_row['realisasi_tercapai_95persen']}**"
            )

    st.markdown("---")
    st.markdown(
        "Model menggunakan fitur: `jumlah_spm`, `revisi_dipa`, `deviasi_rpd_persen`, `skor_ikpa`, dan `tipe_satker`. "
        "Hasil prediksi menunjukkan apakah realisasi 95% diperkirakan tercapai."
    )


def main():
    st.set_page_config(
        page_title="Dashboard Realisasi Anggaran",
        page_icon="📈",
        layout="wide",
    )

    df = load_data()
    model = load_model()

    tabs = st.tabs(["Dashboard", "Prediksi"])
    with tabs[0]:
        render_dashboard(df)
    with tabs[1]:
        render_prediction(df, model)


if __name__ == "__main__":
    main()
