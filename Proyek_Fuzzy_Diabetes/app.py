"""
GUI Streamlit - Prediksi Progresi Diabetes (FCM + TSK Sugeno + LSE/Hybrid)
Jalankan:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from fuzzy_core import (muat_data, SugenoTSK, FITUR, NAMA_FITUR, rmse, mae, r2,
                        kategori_risiko, NAMA_RISIKO, BATAS_RISIKO)

st.set_page_config(page_title="Fuzzy Diabetes", layout="wide")
st.title("Prediksi Progresi Diabetes - FCM + TSK Sugeno")
st.caption("Komputasi Lunak - Proyek Besar Individu. Dataset: Diabetes (Efron dkk., 2004). "
           "Output adalah skor progresi penyakit satu tahun ke depan, bukan diagnosis medis.")

Xdf, ydf = muat_data()
X, y = Xdf.values, ydf.values

# ---------------- Sidebar -----------------------------------------------
st.sidebar.header("Parameter model")
c = st.sidebar.slider("Jumlah cluster / aturan (c)", 2, 6, 3)
fs = st.sidebar.slider("Faktor lebar Gaussian", 0.8, 2.0, 1.5, 0.1)
lam = st.sidebar.select_slider("Regularisasi LSE (lambda)", options=[1e-3, 1e-2, 1e-1, 1.0, 10.0], value=1.0)
mode = st.sidebar.radio("Metode estimasi", ["LSE", "Hybrid (LSE + Gradient Descent)"])
epoch = st.sidebar.slider("Epoch (hybrid)", 10, 300, 100, 10) if mode.startswith("Hybrid") else 0

st.sidebar.header("Input pasien")
inp = {}
for f in FITUR:
    lo, hi = float(X[:, FITUR.index(f)].min()), float(X[:, FITUR.index(f)].max())
    inp[f] = st.sidebar.slider(NAMA_FITUR[f], lo, hi, float(np.median(X[:, FITUR.index(f)])))


@st.cache_resource(show_spinner="Melatih model ...")
def latih(c, fs, lam, mode, epoch):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m = SugenoTSK.dari_fcm(Xtr, ytr, c, faktor_sigma=fs)
    pusat0, sigma0 = m.pusat_asli(), m.sigma_asli()
    if mode.startswith("Hybrid"):
        itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, random_state=0)
        m.latih_hybrid(Xtr[itr], ytr[itr], epoch=epoch, lr=0.005, lam=lam,
                       X_val=Xtr[iva], y_val=ytr[iva], sabar=40)
        m.estimasi_lse(Xtr, ytr, lam)
    else:
        m.estimasi_lse(Xtr, ytr, lam)
    return m, (Xtr, Xte, ytr, yte), pusat0, sigma0


model, (Xtr, Xte, ytr, yte), pusat0, sigma0 = latih(c, fs, lam, mode, epoch)
pred_te = model.prediksi(Xte)

t1, t2, t3, t4 = st.tabs(["Keputusan akhir", "Hasil clustering", "Fungsi keanggotaan", "Kinerja model"])

# ---------------- Tab 1: inferensi & keputusan --------------------------
with t1:
    x = np.array([[inp[f] for f in FITUR]])
    Z = model._ternormalisasi(x)
    w, wbar = model._fase(Z)
    f = (np.hstack([Z, [[1.0]]]) @ model.Theta.T)[0] * model.sd_y + model.mu_y
    hasil = float(model.prediksi(x)[0])
    kat = int(kategori_risiko([hasil])[0])
    col1, col2 = st.columns([1, 1])
    with col1:
        st.metric("Skor progresi (prediksi)", f"{hasil:.1f}")
        warna = ["green", "orange", "red"][kat]
        st.markdown(f"### Kategori risiko: :{warna}[{NAMA_RISIKO[kat]}]")
        st.caption(f"Ambang: Rendah < {BATAS_RISIKO[0]:.0f} <= Sedang < {BATAS_RISIKO[1]:.0f} <= Tinggi")
    with col2:
        tabel = pd.DataFrame({"Kekuatan firing w": w[0], "w ternormalisasi": wbar[0],
                              "Output aturan f": f, "Kontribusi": wbar[0] * f},
                             index=[f"Aturan {i+1}" for i in range(c)])
        st.dataframe(tabel.style.format("{:.3f}"), width="stretch")
    st.markdown("**Basis aturan (label linguistik relatif terhadap kuantil data)**")
    q = np.quantile(X, [1 / 3, 2 / 3], axis=0)
    baris = []
    for i in range(c):
        kondisi = []
        for j, ft in enumerate(FITUR):
            v = model.pusat_asli()[i, j]
            lab = "Rendah" if v < q[0, j] else ("Sedang" if v < q[1, j] else "Tinggi")
            kondisi.append(f"{ft.upper()} {lab}")
        baris.append(f"R{i+1}: IF " + " AND ".join(kondisi) + " THEN f = fungsi linear dari input")
    st.code("\n".join(baris))

# ---------------- Tab 2: clustering -------------------------------------
with t2:
    Zall = model._ternormalisasi(Xtr)
    _, wb = model._fase(Zall)
    pc = float(np.sum((model.U_fcm ** 2)) / Xtr.shape[0]) if getattr(model, "U_fcm", None) is not None else float("nan")
    st.write(f"Jumlah cluster: **{c}** | Partition Coefficient: **{pc:.3f}** | Iterasi FCM: **{len(model.J_fcm)}**")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(Xtr[:, 0], Xtr[:, 2], c=model.U_fcm.argmax(0), cmap="viridis", s=12)
    ax[0].scatter(pusat0[:, 0], pusat0[:, 2], c="red", marker="X", s=120, edgecolor="k")
    ax[0].scatter(x[0, 0], x[0, 2], c="black", marker="*", s=200, label="Input")
    ax[0].set_xlabel("BMI"); ax[0].set_ylabel("S5"); ax[0].legend(); ax[0].set_title("Cluster (BMI vs S5)")
    ax[1].plot(model.J_fcm, "o-", ms=3); ax[1].set_title("Konvergensi FCM"); ax[1].set_xlabel("Iterasi"); ax[1].set_ylabel("J")
    st.pyplot(fig)
    st.markdown("**Pusat cluster (skala asli)**")
    st.dataframe(pd.DataFrame(pusat0, columns=[f.upper() for f in FITUR],
                              index=[f"Cluster {i+1}" for i in range(c)]).round(2))

# ---------------- Tab 3: fungsi keanggotaan -----------------------------
with t3:
    fig, ax = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True)
    for j, ft in enumerate(FITUR):
        xs = np.linspace(X[:, j].min(), X[:, j].max(), 300)
        for i in range(c):
            ax[j].plot(xs, np.exp(-0.5 * ((xs - model.pusat_asli()[i, j]) / model.sigma_asli()[i, j]) ** 2), label=f"R{i+1}")
        ax[j].axvline(x[0, j], color="k", ls="--"); ax[j].set_xlabel(NAMA_FITUR[ft], fontsize=8)
    ax[0].legend(fontsize=7); ax[0].set_ylabel("Derajat keanggotaan")
    st.pyplot(fig)
    st.markdown("**Parameter Gaussian hasil estimasi (pusat, lebar)**")
    d = {}
    for j, ft in enumerate(FITUR):
        d[ft.upper()] = [f"{model.pusat_asli()[i, j]:.2f} / {model.sigma_asli()[i, j]:.2f}" for i in range(c)]
    st.dataframe(pd.DataFrame(d, index=[f"Aturan {i+1}" for i in range(c)]))

# ---------------- Tab 4: kinerja ----------------------------------------
with t4:
    a, b, c3 = st.columns(3)
    a.metric("RMSE (uji)", f"{rmse(yte, pred_te):.2f}")
    b.metric("MAE (uji)", f"{mae(yte, pred_te):.2f}")
    c3.metric("R2 (uji)", f"{r2(yte, pred_te):.3f}")
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    ax.scatter(yte, pred_te, s=14); lim = [yte.min(), yte.max()]; ax.plot(lim, lim, "r--")
    ax.set_xlabel("Aktual"); ax.set_ylabel("Prediksi")
    st.pyplot(fig)
