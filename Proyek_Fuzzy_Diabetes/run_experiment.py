import os
os.makedirs("figs", exist_ok=True)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from fuzzy_core import *

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
FIG = "figs/"
SEED = 42
C_TERPILIH, FS, LAM, LR = 3, 1.5, 1.0, 0.005

Xdf, ydf = muat_data()
X, y = Xdf.values, ydf.values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
hasil = {"n": len(y), "n_train": len(ytr), "n_test": len(yte)}

# ---------------- 1. Penentuan jumlah cluster -----------------------------
Zs = (Xtr - Xtr.mean(0)) / Xtr.std(0)
iv = {}
for c in range(2, 9):
    V, U, J, it = fcm_terbaik(Zs, c)
    iv[c] = {**indeks_validitas(Zs, V, U), "iter": int(it), "J": float(J[-1])}
hasil["indeks"] = {str(k): {a: float(b) for a, b in v.items()} for k, v in iv.items()}

fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
cs = list(iv)
for a, k, jdl in zip(ax, ["PC", "PE", "XB"], ["Partition Coefficient (maks)", "Partition Entropy (min)", "Xie-Beni (min)"]):
    a.plot(cs, [iv[c][k] for c in cs], "o-"); a.set_title(jdl); a.set_xlabel("Jumlah cluster c")
plt.tight_layout(); plt.savefig(FIG + "validitas.png"); plt.close()

# ---------------- 2. Clustering final -------------------------------------
model0 = SugenoTSK.dari_fcm(Xtr, ytr, C_TERPILIH, faktor_sigma=FS)
Vz, U = model0.C.copy(), model0.U_fcm
Vasli = model0.pusat_asli()
hasil["pusat_cluster"] = Vasli.tolist()
hasil["J_fcm"] = [float(model0.J_fcm[0]), float(model0.J_fcm[-1])]
hasil["iter_fcm"] = len(model0.J_fcm)
hasil["ukuran_cluster"] = np.bincount(U.argmax(0), minlength=C_TERPILIH).tolist()
hasil["rerata_target_cluster"] = [float(ytr[U.argmax(0) == i].mean()) for i in range(C_TERPILIH)]
hasil["sample_membership"] = U[:, :8].T.tolist()
hasil["sample_x"] = Xtr[:8].tolist()

# validasi silang dengan scikit-fuzzy
try:
    import skfuzzy as fuzz
    cn, u2, *_ = fuzz.cmeans(Zs.T, C_TERPILIH, 2.0, error=1e-6, maxiter=500, seed=0)
    d = np.linalg.norm(cn[:, None] - Vz[None], axis=2).min(1)
    hasil["skfuzzy_selisih_pusat_maks"] = float(d.max())
except Exception as e:
    hasil["skfuzzy_selisih_pusat_maks"] = None

# visualisasi cluster (BMI vs S5) + riwayat J
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
sc = ax[0].scatter(Xtr[:, 0], Xtr[:, 2], c=U.argmax(0), cmap="viridis", s=12)
ax[0].scatter(Vasli[:, 0], Vasli[:, 2], c="red", marker="X", s=120, edgecolor="k")
ax[0].set_xlabel("BMI"); ax[0].set_ylabel("S5"); ax[0].set_title("Cluster (BMI vs S5)")
ax[1].scatter(Xtr[:, 0], Xtr[:, 1], c=U.max(0), cmap="magma", s=12)
ax[1].scatter(Vasli[:, 0], Vasli[:, 1], c="cyan", marker="X", s=120, edgecolor="k")
ax[1].set_xlabel("BMI"); ax[1].set_ylabel("BP"); ax[1].set_title("Derajat keanggotaan maks (BMI vs BP)")
ax[2].plot(model0.J_fcm, "o-", ms=3); ax[2].set_xlabel("Iterasi"); ax[2].set_ylabel("J"); ax[2].set_title("Konvergensi FCM")
plt.tight_layout(); plt.savefig(FIG + "cluster.png"); plt.close()

# ---------------- 3. Estimasi parameter -----------------------------------
# (a) tanpa estimasi: konsekuen = rata-rata target tertimbang cluster (orde-0, heuristik)
def model_heuristik(Xa, ya):
    m = SugenoTSK.dari_fcm(Xa, ya, C_TERPILIH, faktor_sigma=FS)
    Uu = m.U_fcm ** 2
    rata = (Uu @ ((ya - m.mu_y) / m.sd_y)) / Uu.sum(1)
    m.Theta = np.zeros((C_TERPILIH, Xa.shape[1] + 1)); m.Theta[:, -1] = rata
    return m

mA = model_heuristik(Xtr, ytr)
# (b) LSE
mB = SugenoTSK.dari_fcm(Xtr, ytr, C_TERPILIH, faktor_sigma=FS).estimasi_lse(Xtr, ytr, LAM)
# (c) Hybrid (LSE + GD) dengan early stopping pada validasi internal
itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, random_state=0)
# inisialisasi dari FCM data latih PENUH (urutan cluster konsisten dengan model0)
mC = SugenoTSK(model0.C, model0.S, model0.mu_x, model0.sd_x, model0.mu_y, model0.sd_y)
sig0, pusat0 = mC.S.copy(), mC.C.copy()
riw = mC.latih_hybrid(Xtr[itr], ytr[itr], epoch=300, lr=LR, lam=LAM, X_val=Xtr[iva], y_val=ytr[iva], sabar=40)
# fit ulang LSE pada seluruh data latih dengan MF hasil hybrid
mC.estimasi_lse(Xtr, ytr, LAM)
# (d) hybrid tanpa early stopping, seluruh data latih (untuk memperlihatkan overfitting)
mD = SugenoTSK.dari_fcm(Xtr, ytr, C_TERPILIH, faktor_sigma=FS)
riwD = mD.latih_hybrid(Xtr, ytr, epoch=300, lr=0.01, lam=1e-3)

ols = LinearRegression().fit(Xtr, ytr)

def evaluasi(nama, pred_tr, pred_te):
    return {"model": nama,
            "RMSE_train": rmse(ytr, pred_tr), "RMSE_test": rmse(yte, pred_te),
            "MAE_test": mae(yte, pred_te), "R2_test": r2(yte, pred_te),
            "Akurasi_risiko": float(accuracy_score(kategori_risiko(yte), kategori_risiko(pred_te)))}

tabel = [
    evaluasi("OLS (pembanding linear)", ols.predict(Xtr), ols.predict(Xte)),
    evaluasi("FCM-Sugeno tanpa estimasi (konsekuen heuristik)", mA.prediksi(Xtr), mA.prediksi(Xte)),
    evaluasi("FCM-Sugeno + LSE", mB.prediksi(Xtr), mB.prediksi(Xte)),
    evaluasi("FCM-Sugeno + Hybrid (early stopping)", mC.prediksi(Xtr), mC.prediksi(Xte)),
    evaluasi("FCM-Sugeno + Hybrid (tanpa early stopping)", mD.prediksi(Xtr), mD.prediksi(Xte)),
]
hasil["tabel"] = tabel
hasil["epoch_terbaik"] = riw["epoch_terbaik"]
hasil["epoch_total"] = len(riw["rmse_train"])

# validasi silang 5-fold pada seluruh data (distribusi kinerja yang lebih stabil)
kf = KFold(5, shuffle=True, random_state=7)
cv = {"OLS": [], "LSE": [], "Hybrid": []}
for a, b in kf.split(X):
    cv["OLS"].append(rmse(y[b], LinearRegression().fit(X[a], y[a]).predict(X[b])))
    m1 = SugenoTSK.dari_fcm(X[a], y[a], C_TERPILIH, faktor_sigma=FS).estimasi_lse(X[a], y[a], LAM)
    cv["LSE"].append(rmse(y[b], m1.prediksi(X[b])))
    ia, ib = train_test_split(a, test_size=0.2, random_state=0)
    m2 = SugenoTSK.dari_fcm(X[ia], y[ia], C_TERPILIH, faktor_sigma=FS)
    m2.latih_hybrid(X[ia], y[ia], epoch=300, lr=LR, lam=LAM, X_val=X[ib], y_val=y[ib], sabar=40)
    m2.estimasi_lse(X[a], y[a], LAM)
    cv["Hybrid"].append(rmse(y[b], m2.prediksi(X[b])))
hasil["cv"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in cv.items()}

# parameter hasil estimasi
hasil["parameter"] = {
    "pusat_awal": (pusat0 * mC.sd_x + mC.mu_x).tolist(),
    "sigma_awal": (sig0 * mC.sd_x).tolist(),
    "pusat_akhir": mC.pusat_asli().tolist(),
    "sigma_akhir": mC.sigma_asli().tolist(),
    "pusat_D": mD.pusat_asli().tolist(), "sigma_D": mD.sigma_asli().tolist(),
    "Theta_LSE_ternormalisasi": mB.Theta.tolist(),
    "Theta_final_ternormalisasi": mC.Theta.tolist(),
}
# konsekuen pada skala asli: f_i = a_i . x + b_i
def theta_asli(m):
    out = []
    for th in m.Theta:
        a = th[:-1] * m.sd_y / m.sd_x
        b = th[-1] * m.sd_y + m.mu_y - np.sum(a * m.mu_x)
        out.append(list(a) + [b])
    return out
hasil["konsekuen_asli"] = theta_asli(mC)

# ---------------- 4. Gambar: kurva latih, MF, prediksi ----------------------
fig, ax = plt.subplots(figsize=(4.6, 3))
ax.plot(riw["rmse_train"], label="RMSE latih"); ax.plot(riw["rmse_val"], label="RMSE validasi")
ax.axvline(riw["epoch_terbaik"] - 1, color="gray", ls="--", label="epoch terbaik")
ax.set_xlabel("Epoch"); ax.set_ylabel("RMSE"); ax.legend(); ax.set_title("Hybrid learning (early stopping)")
plt.tight_layout(); plt.savefig(FIG + "kurva_latih.png"); plt.close()

def gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)

fig, ax = plt.subplots(2, 4, figsize=(11, 4.6), sharey=True)
for j, f in enumerate(FITUR):
    xs = np.linspace(X[:, j].min(), X[:, j].max(), 300)
    for i in range(C_TERPILIH):
        ax[0, j].plot(xs, gauss(xs, (pusat0 * mC.sd_x + mC.mu_x)[i, j], (sig0 * mC.sd_x)[i, j]), label=f"R{i+1}")
        ax[1, j].plot(xs, gauss(xs, mD.pusat_asli()[i, j], mD.sigma_asli()[i, j]), label=f"R{i+1}")
    ax[1, j].set_xlabel(NAMA_FITUR[f], fontsize=8)
ax[0, 0].set_ylabel("Model final\n(FCM + early stop)"); ax[1, 0].set_ylabel("Hybrid 300 epoch\ntanpa early stop"); ax[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG + "mf.png"); plt.close()

p = mC.prediksi(Xte)
fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
ax[0].scatter(yte, p, s=14); lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "r--")
ax[0].set_xlabel("Aktual"); ax[0].set_ylabel("Prediksi"); ax[0].set_title("Prediksi vs aktual (uji)")
ax[1].hist(yte - p, bins=18); ax[1].set_title("Distribusi residual (uji)"); ax[1].set_xlabel("Residual")
plt.tight_layout(); plt.savefig(FIG + "prediksi.png"); plt.close()

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(kategori_risiko(yte), kategori_risiko(p), labels=[0, 1, 2])
hasil["confusion"] = cm.tolist()
fig, a = plt.subplots(figsize=(3.4, 3))
a.imshow(cm, cmap="Blues"); a.grid(False)
for i in range(3):
    for j in range(3):
        a.text(j, i, cm[i, j], ha="center", va="center")
a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(NAMA_RISIKO); a.set_yticklabels(NAMA_RISIKO)
a.set_xlabel("Prediksi"); a.set_ylabel("Aktual"); a.set_title("Kategori risiko")
plt.tight_layout(); plt.savefig(FIG + "confusion.png"); plt.close()

# contoh inferensi satu pasien (uji ke-0)
x0 = Xte[:1]
w, wbar = mC._fase(mC._ternormalisasi(x0))
hasil["contoh"] = {"x": x0[0].tolist(), "w": w[0].tolist(), "wbar": wbar[0].tolist(),
                   "f": (np.hstack([mC._ternormalisasi(x0), [[1]]]) @ mC.Theta.T)[0].tolist(),
                   "f_asli_skala": ((np.hstack([mC._ternormalisasi(x0), [[1]]]) @ mC.Theta.T)[0] * mC.sd_y + mC.mu_y).tolist(),
                   "prediksi": float(mC.prediksi(x0)[0]), "aktual": float(yte[0])}

# label linguistik per aturan (relatif terhadap kuantil data)
q = np.quantile(X, [1 / 3, 2 / 3], axis=0)
lab = []
for i in range(C_TERPILIH):
    row = []
    for j in range(len(FITUR)):
        v = mC.pusat_asli()[i, j]
        row.append("Rendah" if v < q[0, j] else ("Sedang" if v < q[1, j] else "Tinggi"))
    lab.append(row)
hasil["label_aturan"] = lab
hasil["kuantil"] = q.tolist()
hasil["korelasi"] = {f: float(np.corrcoef(Xdf[f], ydf)[0, 1]) for f in FITUR}

json.dump(hasil, open("hasil.json", "w"), indent=1)
import pickle
pickle.dump(mC, open("model_final.pkl", "wb"))
print(json.dumps({k: hasil[k] for k in ["tabel", "cv", "epoch_terbaik", "epoch_total", "label_aturan", "ukuran_cluster",
                                          "rerata_target_cluster", "skfuzzy_selisih_pusat_maks", "iter_fcm"]}, indent=1))
