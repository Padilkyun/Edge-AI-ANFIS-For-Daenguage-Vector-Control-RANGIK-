"""
simulator.py
============
RANGIK — Simulator data sensor untuk wilayah Kota Padang.

Menggenerate pembacaan sintetik yang realistis berdasarkan distribusi
probabilistik parameter air, lalu mengirimnya ke ANFISEngine secara
iteratif (looping) dengan interval yang dapat dikonfigurasi.

Pola sensor dimodelkan berdasarkan literatur:
  Hidayah & Rahmawati (2019), Permana (2022), Novrianti (2021)
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterator

import numpy as np

from anfis_model import ANFISEngine, PredictionResult, SensorReading

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lokasi referensi di Kota Padang
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lng: float
    district: str


PADANG_LOCATIONS: list[Location] = [
    Location("Pasar Raya Padang",       -0.9470, 100.3620, "Padang Barat"),
    Location("Pantai Padang",            -0.9600, 100.3510, "Padang Barat"),
    Location("Indarung",                 -0.9850, 100.4130, "Lubuk Kilangan"),
    Location("Lubuk Begalung",           -0.9820, 100.3810, "Lubuk Begalung"),
    Location("Kuranji",                  -0.9330, 100.3950, "Kuranji"),
    Location("Siteba",                   -0.9400, 100.3580, "Nanggalo"),
    Location("Nanggalo",                 -0.9250, 100.3680, "Nanggalo"),
    Location("Padang Timur",             -0.9510, 100.3800, "Padang Timur"),
    Location("Lubuk Kilangan",           -0.9980, 100.4100, "Lubuk Kilangan"),
    Location("Koto Tangah",              -0.8750, 100.3550, "Koto Tangah"),
    Location("Air Tawar",                -0.9130, 100.3620, "Padang Utara"),
    Location("Ulak Karang",              -0.9080, 100.3480, "Padang Utara"),
    Location("Alai",                     -0.9200, 100.3750, "Padang Utara"),
    Location("Bandar Buat",              -0.9750, 100.3920, "Lubuk Kilangan"),
    Location("Bungus",                   -1.0250, 100.3720, "Bungus Teluk Kabung"),
    Location("Gunung Panggilun",         -0.9280, 100.3850, "Padang Utara"),
    Location("Lapai",                    -0.9320, 100.3700, "Nanggalo"),
    Location("Belimbing",                -0.9550, 100.4100, "Kuranji"),
    Location("Dadok Tunggul Hitam",      -0.8800, 100.3720, "Koto Tangah"),
    Location("Bypass Padang",            -0.9700, 100.4050, "Lubuk Begalung"),
]

# Batas koordinat peta Padang
PADANG_BBOX = {
    "lat_min": -1.040,
    "lat_max": -0.860,
    "lng_min":  100.340,
    "lng_max":  100.430,
}


# ---------------------------------------------------------------------------
# Sensor noise model
# ---------------------------------------------------------------------------

@dataclass
class SensorNoiseProfile:
    """Distribusi noise Gaussian untuk tiap sensor."""
    suhu_mean: float = 28.5
    suhu_std: float = 2.5

    ph_mean: float = 6.8
    ph_std: float = 1.0

    turbidity_mean: float = 280.0
    turbidity_std: float = 350.0

    tds_mean: float = 350.0
    tds_std: float = 220.0

    # Probability bias untuk menghasilkan kondisi "potensi jentik"
    high_risk_bias: float = 0.35  # 35% pembacaan dikondisikan ke zona risiko tinggi


def generate_sensor_reading(
    profile: SensorNoiseProfile | None = None,
    rng: random.Random | None = None,
) -> SensorReading:
    """
    Generate satu SensorReading sintetik yang realistis.

    Distribusi:
    - Suhu    : N(μ=28.5, σ=2.5) clip [24, 36]
    - pH      : N(μ=6.8,  σ=1.0) clip [4.5, 8.5]
    - Turbidity: LogNormal(μ=5.0, σ=1.2) clip [0, 2000]
    - TDS     : N(μ=350,  σ=220) clip [50, 1200]

    Dengan probability `high_risk_bias`, nilai dikondisikan ke zona
    optimal perkembangbiakan (suhu 27–30°C, pH 6–7.8, turbidity rendah).
    """
    if profile is None:
        profile = SensorNoiseProfile()

    _rng = rng or random
    np_rng = np.random.default_rng(int(_rng.random() * 2**31))

    if _rng.random() < profile.high_risk_bias:
        # Kondisi favorabel untuk jentik (berdasarkan Hidayah 2019)
        suhu      = float(np_rng.normal(28.5, 0.8))
        ph        = float(np_rng.normal(6.9,  0.4))
        turbidity = float(abs(np_rng.normal(90, 40)))
        tds       = float(np_rng.normal(280, 80))
    else:
        suhu      = float(np_rng.normal(profile.suhu_mean, profile.suhu_std))
        ph        = float(np_rng.normal(profile.ph_mean, profile.ph_std))
        turbidity = float(abs(np_rng.lognormal(5.0, 1.2)))
        tds       = float(abs(np_rng.normal(profile.tds_mean, profile.tds_std)))

    # Clipping ke batas fisik
    suhu      = float(np.clip(suhu,      24.0,    36.0))
    ph        = float(np.clip(ph,         4.5,     8.5))
    turbidity = float(np.clip(turbidity,  0.0,  2000.0))
    tds       = float(np.clip(tds,       50.0,  1200.0))

    return SensorReading(
        suhu=round(suhu, 2),
        ph=round(ph, 3),
        turbidity=round(turbidity, 1),
        tds=round(tds, 1),
    )


# ---------------------------------------------------------------------------
# Inspection record
# ---------------------------------------------------------------------------

@dataclass
class InspectionRecord:
    """Satu catatan inspeksi lapangan lengkap."""
    timestamp: datetime
    location: Location
    reading: SensorReading
    result: PredictionResult
    is_manual: bool = False

    def to_dict(self) -> dict:
        return {
            "timestamp":           self.timestamp.isoformat(),
            "location_name":       self.location.name,
            "district":            self.location.district,
            "lat":                 self.location.lat,
            "lng":                 self.location.lng,
            "suhu":                self.reading.suhu,
            "ph":                  self.reading.ph,
            "turbidity":           self.reading.turbidity,
            "tds":                 self.reading.tds,
            "risk_score":          round(self.result.risk_score, 6),
            "label":               self.result.label,
            "larvicide_triggered": self.result.larvicide_triggered,
            "is_manual":           self.is_manual,
        }

    def __str__(self) -> str:
        ts = self.timestamp.strftime("%H:%M:%S")
        src = "MANUAL" if self.is_manual else "AUTO  "
        return (
            f"[{ts}] {src} | {self.location.name:<28} | "
            f"score={self.result.risk_score:.4f} | {self.result.label}"
        )


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

@dataclass
class SimulationStats:
    total: int = 0
    high_risk: int = 0
    moderate: int = 0
    safe: int = 0
    larvicide_count: int = 0

    def update(self, result: PredictionResult) -> None:
        self.total += 1
        if result.risk_score >= 0.65:
            self.high_risk += 1
        elif result.risk_score >= 0.35:
            self.moderate += 1
        else:
            self.safe += 1
        if result.larvicide_triggered:
            self.larvicide_count += 1

    def __str__(self) -> str:
        return (
            f"Total={self.total} | Tinggi={self.high_risk} | "
            f"Sedang={self.moderate} | Aman={self.safe} | "
            f"Larvicide aktivasi={self.larvicide_count}x"
        )


class RANGIKSimulator:
    """
    Simulator inspeksi RANGIK untuk wilayah Padang.

    Mengorkestrasi:
    1. Pemilihan lokasi (round-robin + shuffle untuk coverage)
    2. Generate sensor data
    3. ANFIS inference
    4. Callback ke subscriber (visualizer, logger, dsb.)
    5. State management (pause/resume/reset)

    Parameters
    ----------
    engine : ANFISEngine
        Instance ANFIS yang sudah dimuat.
    interval : float
        Jeda antar titik dalam detik (default 1.5).
    noise_profile : SensorNoiseProfile | None
        Profil noise sensor; None = default.
    seed : int | None
        Seed untuk reproducibility.
    """

    def __init__(
        self,
        engine: ANFISEngine,
        interval: float = 1.5,
        noise_profile: SensorNoiseProfile | None = None,
        seed: int | None = None,
    ) -> None:
        self.engine = engine
        self.interval = interval
        self.noise_profile = noise_profile or SensorNoiseProfile()
        self._rng = random.Random(seed)

        self._records: list[InspectionRecord] = []
        self._stats = SimulationStats()
        self._running = False
        self._paused = False

        # Lokasi yang belum dikunjungi dalam satu siklus
        self._location_pool: list[Location] = []

        # Callbacks dipanggil setiap ada record baru
        self._callbacks: list[Callable[[InspectionRecord], None]] = []

    # ------------------------------------------------------------------
    # Subscriber pattern
    # ------------------------------------------------------------------

    def subscribe(self, callback: Callable[[InspectionRecord], None]) -> None:
        """Daftarkan fungsi yang dipanggil setiap ada inspeksi baru."""
        self._callbacks.append(callback)

    def _notify(self, record: InspectionRecord) -> None:
        for cb in self._callbacks:
            try:
                cb(record)
            except Exception:
                logger.exception("Error di callback subscriber")

    # ------------------------------------------------------------------
    # Location pool management
    # ------------------------------------------------------------------

    def _next_location(self) -> Location:
        """Ambil lokasi berikutnya; shuffle ulang saat pool habis."""
        if not self._location_pool:
            self._location_pool = list(PADANG_LOCATIONS)
            self._rng.shuffle(self._location_pool)
        return self._location_pool.pop()

    # ------------------------------------------------------------------
    # Inspeksi tunggal
    # ------------------------------------------------------------------

    def _run_inspection(
        self,
        location: Location,
        reading: SensorReading | None = None,
        is_manual: bool = False,
    ) -> InspectionRecord:
        if reading is None:
            reading = generate_sensor_reading(self.noise_profile, self._rng)

        result = self.engine.predict(reading)
        record = InspectionRecord(
            timestamp=datetime.now(),
            location=location,
            reading=reading,
            result=result,
            is_manual=is_manual,
        )
        self._records.append(record)
        self._stats.update(result)
        self._notify(record)
        return record

    # ------------------------------------------------------------------
    # Public API — manual entry
    # ------------------------------------------------------------------

    def inspect_manual(
        self,
        location_name: str,
        suhu: float,
        ph: float,
        turbidity: float,
        tds: float,
        lat: float | None = None,
        lng: float | None = None,
    ) -> InspectionRecord:
        """
        Tambahkan titik inspeksi manual dengan koordinat & sensor eksplisit.

        Jika lat/lng tidak diberikan, lokasi di-random di dalam bbox Padang.
        """
        if lat is None:
            lat = self._rng.uniform(PADANG_BBOX["lat_min"], PADANG_BBOX["lat_max"])
        if lng is None:
            lng = self._rng.uniform(PADANG_BBOX["lng_min"], PADANG_BBOX["lng_max"])

        loc = Location(
            name=location_name,
            lat=round(lat, 6),
            lng=round(lng, 6),
            district="Manual",
        )
        reading = SensorReading(
            suhu=float(suhu),
            ph=float(ph),
            turbidity=float(turbidity),
            tds=float(tds),
        )
        return self._run_inspection(loc, reading, is_manual=True)

    # ------------------------------------------------------------------
    # Generator interface (untuk headless / testing)
    # ------------------------------------------------------------------

    def iter_inspections(self, max_steps: int | None = None) -> Iterator[InspectionRecord]:
        """
        Generator yang menghasilkan InspectionRecord satu per satu.

        Gunakan ini untuk headless run, unit test, atau pipeline custom.

        Example
        -------
        >>> for record in sim.iter_inspections(max_steps=10):
        ...     print(record)
        """
        step = 0
        while max_steps is None or step < max_steps:
            loc = self._next_location()
            yield self._run_inspection(loc)
            step += 1

    # ------------------------------------------------------------------
    # Blocking simulation loop (CLI / non-GUI)
    # ------------------------------------------------------------------

    def run(self, max_steps: int | None = None) -> None:
        """
        Jalankan loop simulasi blocking.

        Tekan Ctrl+C untuk berhenti.
        """
        self._running = True
        logger.info("Simulasi dimulai. Ctrl+C untuk berhenti.")
        try:
            for record in self.iter_inspections(max_steps):
                if not self._running:
                    break
                logger.info(str(record))
                time.sleep(self.interval)
        except KeyboardInterrupt:
            logger.info("Simulasi dihentikan oleh pengguna.")
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # State & results
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset semua record, statistik, dan location pool."""
        self._records.clear()
        self._stats = SimulationStats()
        self._location_pool.clear()
        logger.info("Simulator di-reset.")

    @property
    def records(self) -> list[InspectionRecord]:
        return list(self._records)

    @property
    def stats(self) -> SimulationStats:
        return self._stats

    def export_records(self) -> list[dict]:
        """Export semua record ke list of dict (siap ke DataFrame / JSON)."""
        return [r.to_dict() for r in self._records]
