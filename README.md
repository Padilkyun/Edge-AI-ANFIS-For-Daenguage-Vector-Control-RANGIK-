# RANGIK — Python Simulation Suite

Sistem simulasi deteksi potensi jentik nyamuk berbasis ANFIS Sugeno
untuk wilayah Kota Padang, Sumatera Barat.

## Struktur Proyek

```
rangik/
├── anfis_model.py          # Engine inferensi ANFIS (load pkl, predict)
├── simulator.py            # Generator data sensor + orchestrator loop
├── map_viz.py              # Builder peta Folium interaktif
├── dashboard.py            # CLI entry point dengan Rich terminal UI
├── model_anfis_jentik.pkl  # Bobot model hasil training
└── requirements.txt
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Penggunaan

### 1. CLI — Simulasi Otomatis

```bash
# 20 titik, interval 1 detik, buka browser otomatis
python dashboard.py --steps 20 --interval 1.0 --open

# 50 titik cepat, output ke file kustom
python dashboard.py --steps 50 --interval 0.3 --output peta_padang.html

# Tambah input manual setelah simulasi selesai
python dashboard.py --steps 15 --manual

# Mode headless (tanpa Rich UI, cocok untuk logging/piping)
python dashboard.py --steps 30 --no-ui > log_inspeksi.txt
```

### 2. Sebagai Library Python

```python
from anfis_model import ANFISEngine, SensorReading
from simulator import RANGIKSimulator
from map_viz import RANGIKMapBuilder

# Load model
engine = ANFISEngine("model_anfis_jentik.pkl")

# Predict satu titik
reading = SensorReading(suhu=28.5, ph=6.9, turbidity=80, tds=250)
result = engine.predict(reading)
print(result)                    # [Potensi Jentik] score=0.6569 ...
print(result.larvicide_triggered)  # True / False

# Simulasi 30 titik
sim = RANGIKSimulator(engine=engine, interval=0.0, seed=42)
records = list(sim.iter_inspections(max_steps=30))

# Tambah titik manual
sim.inspect_manual("Pasar Raya", suhu=29, ph=7.1, turbidity=100, tds=300)

# Export ke peta HTML
builder = RANGIKMapBuilder(show_heatmap=True)
builder.save(sim.records, "output_map.html")

# Export ke DataFrame / CSV
import pandas as pd
df = pd.DataFrame(sim.export_records())
df.to_csv("inspeksi.csv", index=False)
print(sim.stats)
```

### 3. Subscribe Pattern (untuk integrasi realtime)

```python
def kirim_ke_dashboard(record):
    # Callback dipanggil setiap ada inspeksi baru
    print(f"Baru: {record.location.name} → {record.result.label}")

sim.subscribe(kirim_ke_dashboard)
sim.run(max_steps=20)  # blocking loop, Ctrl+C untuk berhenti
```

## Arsitektur ANFIS

```
Input: Suhu (°C), pH, Turbidity (NTU), TDS (ppm)
          │
    Layer 1: Fuzzifikasi (Gaussian MF)
          │   Suhu → [Dingin | Optimal | Panas]   (3 MF)
          │   pH   → [Asam   | Netral  | Basa]    (3 MF)
          │   Turb → [Jernih | Keruh]              (2 MF)
          │   TDS  → [Rendah | Tinggi]             (2 MF)
          │
    Layer 2: Rule Layer — firing strength (3×3×2×2 = 36 rules)
          │   wᵢ = μ_suhu × μ_pH × μ_turb × μ_tds
          │
    Layer 3: Normalisasi
          │   w̄ᵢ = wᵢ / Σwⱼ
          │
    Layer 4: Consequent (Sugeno Order-0)
          │   ōᵢ = w̄ᵢ · fᵢ  (fᵢ = bobot terlatih)
          │
    Layer 5: Output = Σ ōᵢ  ∈ [0, 1]
          │
Output:  Risk Score → Aman (<0.35) | Sedang (0.35–0.65) | Potensi Jentik (≥0.65)
```

## Threshold Keputusan

| Risk Score | Label           | Aksi                    |
|-----------|-----------------|-------------------------|
| ≥ 0.65    | Potensi Jentik  | Aktifkan pompa larvasida|
| 0.35–0.65 | Sedang          | Catat & monitor         |
| < 0.35    | Aman            | Log saja                |
