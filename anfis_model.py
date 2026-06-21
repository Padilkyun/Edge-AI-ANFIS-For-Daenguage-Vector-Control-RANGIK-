"""
anfis_model.py
==============
RANGIK — ANFIS inference engine untuk prediksi potensi jentik nyamuk.

Memuat bobot dari file .pkl hasil training dan mengekspos interface
predict() yang bersih untuk digunakan modul lain.

Arsitektur: Sugeno Order-1, 4 input, Gaussian MF, 36 rules
Input  : Suhu (°C), pH, Turbidity (NTU), TDS (ppm)
Output : Risk Score 0.0–1.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class SensorReading(NamedTuple):
    """Satu pembacaan sensor air."""
    suhu: float       # °C,  range 24–36
    ph: float         # —,   range 4–9
    turbidity: float  # NTU, range 0–2000
    tds: float        # ppm, range 0–1200

    def validate(self) -> None:
        """Lempar ValueError jika ada nilai di luar batas fisik."""
        checks = [
            (0 <= self.suhu <= 50,   f"Suhu {self.suhu} di luar batas (0–50 °C)"),
            (0 <= self.ph <= 14,     f"pH {self.ph} di luar batas (0–14)"),
            (self.turbidity >= 0,    f"Turbidity {self.turbidity} tidak boleh negatif"),
            (self.tds >= 0,          f"TDS {self.tds} tidak boleh negatif"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)


@dataclass(frozen=True)
class PredictionResult:
    """Hasil inferensi ANFIS untuk satu titik pembacaan."""
    reading: SensorReading
    risk_score: float              # 0.0 – 1.0
    label: str                     # "Aman", "Sedang", "Potensi Jentik"
    larvicide_triggered: bool      # True jika risk_score >= threshold

    @property
    def risk_level(self) -> str:
        """Versi singkat untuk display."""
        return self.label

    def __str__(self) -> str:
        return (
            f"[{self.label}] score={self.risk_score:.4f} "
            f"(Suhu={self.reading.suhu:.1f}°C, pH={self.reading.ph:.2f}, "
            f"Turb={self.reading.turbidity:.0f} NTU, TDS={self.reading.tds:.0f} ppm)"
        )


# ---------------------------------------------------------------------------
# Membership function helpers
# ---------------------------------------------------------------------------

def _gaussian_mf(x: float, center: float, sigma: float) -> float:
    """Gaussian membership function μ(x) = exp(-(x-c)² / 2σ²)."""
    return float(np.exp(-((x - center) ** 2) / (2 * sigma ** 2)))


# ---------------------------------------------------------------------------
# MF parameter definitions
# (dikalibrasi dari rentang literatur + distribusi dataset training)
# ---------------------------------------------------------------------------

_MF_PARAMS: dict[str, dict] = {
    "Suhu": {
        "centers": [26.5, 28.5, 32.0],   # Low / Medium / High
        "sigmas":  [1.5,  1.5,  2.0],
        "labels":  ["Dingin", "Optimal", "Panas"],
    },
    "pH": {
        "centers": [5.25, 6.90, 8.05],   # Asam / Netral / Basa
        "sigmas":  [0.75, 0.90, 0.25],
        "labels":  ["Asam", "Netral", "Basa"],
    },
    "Turbidity": {
        "centers": [100.0, 800.0],        # Jernih / Keruh
        "sigmas":  [100.0, 300.0],
        "labels":  ["Jernih", "Keruh"],
    },
    "TDS": {
        "centers": [200.0, 600.0],        # Rendah / Tinggi
        "sigmas":  [100.0, 200.0],
        "labels":  ["Rendah", "Tinggi"],
    },
}

# Urutan fitur harus konsisten dengan rules di pkl
_FEATURE_ORDER = ["Suhu", "pH", "Turbidity", "TDS"]


# ---------------------------------------------------------------------------
# Main ANFIS engine
# ---------------------------------------------------------------------------

class ANFISEngine:
    """
    Engine inferensi ANFIS Sugeno Order-0 (bobot konsekuen skalar).

    Parameters
    ----------
    model_path : str | Path
        Path ke file .pkl hasil training (joblib format).
    high_threshold : float
        Batas bawah risk score untuk label "Potensi Jentik" (default 0.65).
    mid_threshold : float
        Batas bawah risk score untuk label "Sedang" (default 0.35).
    """

    def __init__(
        self,
        model_path: str | Path,
        high_threshold: float = 0.65,
        mid_threshold: float = 0.35,
    ) -> None:
        self.model_path = Path(model_path)
        self.high_threshold = high_threshold
        self.mid_threshold = mid_threshold
        self._rules: np.ndarray
        self._weights: np.ndarray
        self._classification_threshold: float

        self._load_model()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {self.model_path}")

        raw: dict = joblib.load(self.model_path)

        required_keys = {"rules", "consequent_weights", "threshold"}
        missing = required_keys - raw.keys()
        if missing:
            raise KeyError(f"Key tidak lengkap di pkl: {missing}")

        self._rules = np.asarray(raw["rules"], dtype=int)           # (N_rules, 4)
        self._weights = np.asarray(raw["consequent_weights"])       # (N_rules,)
        self._classification_threshold = float(raw["threshold"])

        logger.info(
            "Model dimuat: %s | %d rules | threshold=%.2f",
            raw.get("model_name", self.model_path.name),
            len(self._rules),
            self._classification_threshold,
        )

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def _compute_firing_strengths(self, reading: SensorReading) -> np.ndarray:
        """
        Layer 1 (Fuzzification) → Layer 2 (Rule firing strength).

        Firing strength rule-i  =  ∏ μ_j(x_j)  untuk j ∈ {Suhu, pH, Turb, TDS}
        """
        values = [reading.suhu, reading.ph, reading.turbidity, reading.tds]

        # Hitung derajat keanggotaan untuk setiap fitur
        memberships: list[list[float]] = []
        for feat, val in zip(_FEATURE_ORDER, values):
            params = _MF_PARAMS[feat]
            mu = [
                _gaussian_mf(val, c, s)
                for c, s in zip(params["centers"], params["sigmas"])
            ]
            memberships.append(mu)

        # Kalkulasi firing strength tiap rule via product T-norm
        n_rules = len(self._rules)
        fs = np.empty(n_rules)
        for i, rule in enumerate(self._rules):
            fs[i] = (
                memberships[0][rule[0]]   # Suhu
                * memberships[1][rule[1]] # pH
                * memberships[2][rule[2]] # Turbidity
                * memberships[3][rule[3]] # TDS
            )
        return fs

    def predict(self, reading: SensorReading) -> PredictionResult:
        """
        Jalankan inferensi ANFIS penuh untuk satu SensorReading.

        Layer 1: Fuzzification (Gaussian MF)
        Layer 2: Rule firing strength (T-norm product)
        Layer 3: Normalisasi  w̄_i = w_i / Σw_j
        Layer 4: Consequent   ō_i = w̄_i · f_i  (Sugeno order-0: f_i = const)
        Layer 5: Output = Σ ō_i  (defuzzification)
        """
        reading.validate()

        fs = self._compute_firing_strengths(reading)
        total = fs.sum()

        if total < 1e-12:
            logger.warning("Semua firing strength ≈ 0; output di-default ke 0.")
            risk_score = 0.0
        else:
            normalized = fs / total
            risk_score = float(np.dot(normalized, self._weights))

        # Clip untuk menghindari floating-point overshoot
        risk_score = float(np.clip(risk_score, 0.0, 1.0))

        if risk_score >= self.high_threshold:
            label = "Potensi Jentik"
        elif risk_score >= self.mid_threshold:
            label = "Sedang"
        else:
            label = "Aman"

        return PredictionResult(
            reading=reading,
            risk_score=risk_score,
            label=label,
            larvicide_triggered=risk_score >= self.high_threshold,
        )

    def predict_batch(self, readings: list[SensorReading]) -> list[PredictionResult]:
        """Prediksi batch untuk daftar SensorReading."""
        return [self.predict(r) for r in readings]

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def membership_degrees(self, reading: SensorReading) -> dict[str, list[float]]:
        """
        Kembalikan derajat keanggotaan tiap MF untuk debugging/visualisasi.

        Returns
        -------
        dict berisi {'Suhu': [μ_low, μ_med, μ_high], 'pH': [...], ...}
        """
        reading.validate()
        values = [reading.suhu, reading.ph, reading.turbidity, reading.tds]
        result = {}
        for feat, val in zip(_FEATURE_ORDER, values):
            params = _MF_PARAMS[feat]
            result[feat] = [
                round(_gaussian_mf(val, c, s), 6)
                for c, s in zip(params["centers"], params["sigmas"])
            ]
        return result

    @property
    def n_rules(self) -> int:
        return len(self._rules)

    @property
    def mf_params(self) -> dict:
        return _MF_PARAMS

    def __repr__(self) -> str:
        return (
            f"ANFISEngine(rules={self.n_rules}, "
            f"high_th={self.high_threshold}, mid_th={self.mid_threshold})"
        )
