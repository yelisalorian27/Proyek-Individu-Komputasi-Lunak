# Prediksi Progresi Diabetes - FCM + TSK Sugeno + Hybrid Learning
Proyek Besar Individu, Komputasi Lunak (Informatika Undip).

Berkas:
- fuzzy_core.py                 modul inti (FCM, indeks validitas, Sugeno orde-1, LSE, hybrid learning)
- Proyek_Fuzzy_Diabetes.ipynb   notebook mandiri (Google Colab / Jupyter)
- run_experiment.py             reproduksi seluruh angka & gambar laporan (hasil.json, figs/)
- app.py                        GUI Streamlit
- Laporan_Proyek_Besar_Fuzzy_Diabetes.pdf   laporan

Menjalankan:
    pip install -r requirements.txt
    python run_experiment.py
    streamlit run app.py
Dataset: Diabetes (Efron dkk., 2004), bawaan scikit-learn (tidak perlu unduh).
