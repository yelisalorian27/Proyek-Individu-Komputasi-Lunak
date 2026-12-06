"""
fuzzy_core.py
Modul inti studi kasus: Prediksi progresi diabetes dengan
Fuzzy C-Means (FCM) + TSK Sugeno orde-1 + Hybrid Learning (LSE + Gradient Descent).
Hanya bergantung pada numpy / pandas / scikit-learn.
"""
import numpy as np
from sklearn.datasets import load_diabetes

FITUR = ["bmi", "bp", "s5", "s3"]
NAMA_FITUR = {
    "bmi": "BMI (kg/m2)",
    "bp": "Tekanan darah rata-rata (mmHg)",
    "s5": "Log trigliserida serum (s5)",
    "s3": "Kolesterol HDL (s3, mg/dL)",
}


def muat_data(fitur=FITUR):
    """Dataset diabetes (Efron et al., 2004) pada skala ASLI (bukan terstandarisasi)."""
    d = load_diabetes(as_frame=True, scaled=False)
    df = d.frame
    return df[list(fitur)].copy(), df["target"].copy()


# ----------------------------------------------------------------------
# 1. FUZZY C-MEANS
# ----------------------------------------------------------------------
def fcm(X, c, m=2.0, eps=1e-6, max_iter=500, seed=0):
    """
    Fuzzy C-Means (Bezdek, 1981).
    X : (N, d). Mengembalikan pusat V (c, d), matriks keanggotaan U (c, N),
    riwayat fungsi objektif J, dan jumlah iterasi.
    J = sum_i sum_k u_ik^m ||x_k - v_i||^2
    """
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    U = rng.random((c, N))
    U /= U.sum(axis=0, keepdims=True)
    riwayat = []
    for it in range(1, max_iter + 1):
        Um = U ** m
        V = (Um @ X) / Um.sum(axis=1, keepdims=True)                 # pusat cluster
        D = np.linalg.norm(X[None, :, :] - V[:, None, :], axis=2)    # (c, N)
        D = np.fmax(D, 1e-12)
        U_baru = 1.0 / (D ** (2 / (m - 1)) * np.sum(D ** (-2 / (m - 1)), axis=0, keepdims=True))
        J = np.sum((U_baru ** m) * D ** 2)
        riwayat.append(J)
        selesai = np.max(np.abs(U_baru - U)) < eps                   # kriteria konvergensi
        U = U_baru
        if selesai:
            break
    return V, U, np.array(riwayat), it


def fcm_terbaik(X, c, m=2.0, n_init=10, **kw):
    """Jalankan FCM beberapa kali (inisialisasi acak berbeda), ambil J terkecil."""
    best = None
    for s in range(n_init):
        hasil = fcm(X, c, m=m, seed=s, **kw)
        if best is None or hasil[2][-1] < best[2][-1]:
            best = hasil
    return best


def indeks_validitas(X, V, U, m=2.0):
    """Partition Coefficient, Partition Entropy, dan Xie-Beni index."""
    N = X.shape[0]
    pc = np.sum(U ** 2) / N
    pe = -np.sum(U * np.log(np.fmax(U, 1e-12))) / N
    D2 = np.sum((X[None, :, :] - V[:, None, :]) ** 2, axis=2)
    jarak_v = np.sum((V[:, None, :] - V[None, :, :]) ** 2, axis=2)
    jarak_v[np.diag_indices_from(jarak_v)] = np.inf
    xb = np.sum((U ** m) * D2) / (N * jarak_v.min())
    return {"PC": pc, "PE": pe, "XB": xb}


# ----------------------------------------------------------------------
# 2. TSK SUGENO ORDE-1 DENGAN MF GAUSSIAN
# ----------------------------------------------------------------------
class SugenoTSK:
    """
    Aturan ke-i:  IF x1 is G(c_i1, s_i1) AND ... AND xd is G(c_id, s_id)
                  THEN f_i = p_i . x + r_i
    Operator AND = perkalian (product), agregasi = rata-rata terbobot ternormalisasi.
    Input dinormalisasi z-score di dalam model.
    """

    def __init__(self, pusat, sigma, mu_x, sd_x, mu_y, sd_y):
        self.C = pusat.copy()         # (R, d)  pusat Gaussian (ruang ter-normalisasi)
        self.S = sigma.copy()         # (R, d)  lebar Gaussian
        self.mu_x, self.sd_x = mu_x, sd_x
        self.mu_y, self.sd_y = mu_y, sd_y
        self.Theta = None             # (R, d+1) parameter konsekuen

    # --- inisialisasi dari hasil FCM -----------------------------------
    @classmethod
    def dari_fcm(cls, X, y, c, m=2.0, n_init=10, faktor_sigma=1.0):
        mu_x, sd_x = X.mean(0), X.std(0)
        mu_y, sd_y = y.mean(), y.std()
        Z = (X - mu_x) / sd_x
        V, U, J, _ = fcm_terbaik(Z, c, m=m, n_init=n_init)
        Um = U ** m
        # lebar Gaussian = simpangan baku terboboti keanggotaan per dimensi
        var = (Um[:, :, None] * (Z[None, :, :] - V[:, None, :]) ** 2).sum(1) / Um.sum(1)[:, None]
        sigma = faktor_sigma * np.sqrt(var)
        model = cls(V, sigma, mu_x, sd_x, mu_y, sd_y)
        model.U_fcm, model.J_fcm = U, J
        return model

    # --- forward ---------------------------------------------------------
    def _ternormalisasi(self, X):
        return (np.asarray(X, float) - self.mu_x) / self.sd_x

    def kekuatan_firing(self, Z):
        S = np.fmax(self.S, 1e-3)
        expo = -0.5 * (((Z[:, None, :] - self.C[None]) / S[None]) ** 2).sum(2)   # (N, R)
        expo -= expo.max(1, keepdims=True)                                        # stabilitas numerik
        return np.exp(expo)

    def _fase(self, Z):
        w = self.kekuatan_firing(Z)
        wbar = w / (w.sum(1, keepdims=True) + 1e-300)
        return w, wbar

    def _desain(self, Z, wbar):
        Zb = np.hstack([Z, np.ones((Z.shape[0], 1))])                              # (N, d+1)
        return (wbar[:, :, None] * Zb[:, None, :]).reshape(Z.shape[0], -1)         # (N, R(d+1))

    def estimasi_lse(self, X, y, lam=1e-3):
        """LSE (ridge kecil): theta = (A'A + lam I)^-1 A' t"""
        Z = self._ternormalisasi(X)
        t = (np.asarray(y, float) - self.mu_y) / self.sd_y
        _, wbar = self._fase(Z)
        A = self._desain(Z, wbar)
        theta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ t)
        self.Theta = theta.reshape(self.C.shape[0], -1)
        return self

    def prediksi(self, X):
        Z = self._ternormalisasi(X)
        _, wbar = self._fase(Z)
        Zb = np.hstack([Z, np.ones((Z.shape[0], 1))])
        f = Zb @ self.Theta.T                                                      # (N, R)
        return (wbar * f).sum(1) * self.sd_y + self.mu_y

    # --- hybrid learning --------------------------------------------------
    def latih_hybrid(self, X, y, epoch=150, lr=0.01, lam=1e-3, X_val=None, y_val=None, sabar=15, verbose=False):
        """
        Hybrid learning (Jang, 1993):
          forward pass : LSE untuk parameter konsekuen
          backward pass: gradient descent (Adam) untuk pusat & lebar Gaussian
        """
        Z = self._ternormalisasi(X)
        t = (np.asarray(y, float) - self.mu_y) / self.sd_y
        N = Z.shape[0]
        mC, vC = np.zeros_like(self.C), np.zeros_like(self.C)
        mS, vS = np.zeros_like(self.S), np.zeros_like(self.S)
        b1, b2, e = 0.9, 0.999, 1e-8
        riwayat = {"rmse_train": [], "rmse_val": [], "epoch_terbaik": None}
        terbaik = None          # (rmse_val, C, S) untuk early stopping
        tanpa_perbaikan = 0
        for ep in range(1, epoch + 1):
            self.estimasi_lse(X, y, lam)                                           # forward: LSE
            w, wbar = self._fase(Z)
            Zb = np.hstack([Z, np.ones((N, 1))])
            f = Zb @ self.Theta.T
            out = (wbar * f).sum(1)
            err = out - t
            rm = np.sqrt(np.mean(err ** 2)) * self.sd_y
            riwayat["rmse_train"].append(rm)
            if X_val is not None:
                rv = np.sqrt(np.mean((self.prediksi(X_val) - np.asarray(y_val)) ** 2))
                riwayat["rmse_val"].append(rv)
                if terbaik is None or rv < terbaik[0] - 1e-6:
                    terbaik = (rv, self.C.copy(), self.S.copy(), ep)
                    tanpa_perbaikan = 0
                else:
                    tanpa_perbaikan += 1
                    if sabar and tanpa_perbaikan >= sabar:
                        break
            # backward: gradien MSE terhadap C dan S
            Ssafe = np.fmax(self.S, 1e-3)
            sumw = w.sum(1, keepdims=True) + 1e-300
            dL_dw = (2.0 / N) * err[:, None] * (f - out[:, None]) / sumw           # (N, R)
            diff = Z[:, None, :] - self.C[None]                                    # (N, R, d)
            gC = (dL_dw[:, :, None] * w[:, :, None] * diff / Ssafe[None] ** 2).sum(0)
            gS = (dL_dw[:, :, None] * w[:, :, None] * diff ** 2 / Ssafe[None] ** 3).sum(0)
            mC = b1 * mC + (1 - b1) * gC; vC = b2 * vC + (1 - b2) * gC ** 2
            mS = b1 * mS + (1 - b1) * gS; vS = b2 * vS + (1 - b2) * gS ** 2
            self.C -= lr * (mC / (1 - b1 ** ep)) / (np.sqrt(vC / (1 - b2 ** ep)) + e)
            self.S -= lr * (mS / (1 - b1 ** ep)) / (np.sqrt(vS / (1 - b2 ** ep)) + e)
            self.S = np.fmax(self.S, 0.05)
            if verbose and ep % 25 == 0:
                print(f"epoch {ep:4d}  RMSE train={rm:.3f}")
        if terbaik is not None:                                                    # early stopping: pulihkan parameter terbaik
            self.C, self.S = terbaik[1].copy(), terbaik[2].copy()
            riwayat["epoch_terbaik"] = terbaik[3]
        self.estimasi_lse(X, y, lam)                                               # LSE final
        return riwayat

    # --- utilitas ---------------------------------------------------------
    def pusat_asli(self):
        return self.C * self.sd_x + self.mu_x

    def sigma_asli(self):
        return self.S * self.sd_x


# ----------------------------------------------------------------------
# 3. METRIK & KEPUTUSAN
# ----------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


BATAS_RISIKO = (100.0, 200.0)   # <100 Rendah, 100-200 Sedang, >200 Tinggi


def kategori_risiko(nilai):
    nilai = np.asarray(nilai, float)
    return np.where(nilai < BATAS_RISIKO[0], 0, np.where(nilai < BATAS_RISIKO[1], 1, 2))


NAMA_RISIKO = ["Rendah", "Sedang", "Tinggi"]
