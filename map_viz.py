"""
map_viz.py
==========
RANGIK — Spatial risk map builder menggunakan Folium.

Membangun peta interaktif HTML dari daftar InspectionRecord,
dengan marker berwarna, tooltip detail sensor, heatmap risiko,
dan summary panel.

Bisa dijalankan standalone atau dipanggil dari dashboard.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import folium
from folium.plugins import HeatMap, MarkerCluster

if TYPE_CHECKING:
    from simulator import InspectionRecord

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color scheme (konsisten dengan presentasi RANGIK)
# ---------------------------------------------------------------------------

_RISK_COLORS = {
    "Potensi Jentik": "#E24B4A",
    "Sedang":         "#EF9F27",
    "Aman":           "#1D9E75",
}

_RISK_ICONS = {
    "Potensi Jentik": "exclamation-sign",
    "Sedang":         "warning-sign",
    "Aman":           "ok-circle",
}


def _score_to_color(score: float) -> str:
    """Interpolasi warna smooth dari hijau → kuning → merah."""
    if score >= 0.65:
        return "#E24B4A"
    if score >= 0.35:
        # Interpolasi kuning ke merah
        t = (score - 0.35) / 0.30
        r = int(0xEF + t * (0xE2 - 0xEF))
        g = int(0x9F + t * (0x4B - 0x9F))
        b = int(0x27 + t * (0x4A - 0x27))
        return f"#{r:02X}{g:02X}{b:02X}"
    # Interpolasi hijau ke kuning
    t = score / 0.35
    r = int(0x1D + t * (0xEF - 0x1D))
    g = int(0x9E + t * (0x9F - 0x9E))
    b = int(0x75 + t * (0x27 - 0x75))
    return f"#{r:02X}{g:02X}{b:02X}"


# ---------------------------------------------------------------------------
# Tooltip HTML builder
# ---------------------------------------------------------------------------

def _build_tooltip(record: "InspectionRecord") -> str:
    r = record.result
    rd = record.reading
    color = _RISK_COLORS.get(r.label, "#888")
    src_badge = (
        '<span style="background:#E65C00;color:#fff;padding:1px 6px;'
        'border-radius:3px;font-size:10px">MANUAL</span>'
        if record.is_manual else ""
    )
    larvicide_row = ""
    if r.larvicide_triggered:
        larvicide_row = (
            '<tr><td colspan="2" style="padding-top:4px">'
            '<span style="color:#E24B4A;font-size:11px">⚠ Pompa larvasida diaktifkan</span>'
            "</td></tr>"
        )

    return f"""
    <div style="font-family:sans-serif;min-width:200px">
      <div style="font-weight:600;font-size:13px;margin-bottom:6px">
        {record.location.name} {src_badge}
      </div>
      <div style="background:{color};color:#fff;padding:3px 10px;border-radius:4px;
                  font-size:12px;font-weight:600;text-align:center;margin-bottom:8px">
        {r.label} — {r.risk_score:.4f}
      </div>
      <table style="font-size:12px;width:100%;border-collapse:collapse">
        <tr>
          <td style="color:#666;padding:2px 4px">Suhu</td>
          <td style="text-align:right;padding:2px 4px"><b>{rd.suhu:.1f} °C</b></td>
        </tr>
        <tr>
          <td style="color:#666;padding:2px 4px">pH</td>
          <td style="text-align:right;padding:2px 4px"><b>{rd.ph:.2f}</b></td>
        </tr>
        <tr>
          <td style="color:#666;padding:2px 4px">Turbidity</td>
          <td style="text-align:right;padding:2px 4px"><b>{rd.turbidity:.0f} NTU</b></td>
        </tr>
        <tr>
          <td style="color:#666;padding:2px 4px">TDS</td>
          <td style="text-align:right;padding:2px 4px"><b>{rd.tds:.0f} ppm</b></td>
        </tr>
        <tr>
          <td style="color:#666;padding:2px 4px">Waktu</td>
          <td style="text-align:right;padding:2px 4px">
            {record.timestamp.strftime("%H:%M:%S")}
          </td>
        </tr>
        {larvicide_row}
      </table>
    </div>
    """


# ---------------------------------------------------------------------------
# Summary panel HTML
# ---------------------------------------------------------------------------

def _build_summary_html(records: list["InspectionRecord"]) -> str:
    if not records:
        return ""

    total  = len(records)
    high   = sum(1 for r in records if r.result.risk_score >= 0.65)
    mid    = sum(1 for r in records if 0.35 <= r.result.risk_score < 0.65)
    safe   = total - high - mid
    avg_sc = sum(r.result.risk_score for r in records) / total
    larv   = sum(1 for r in records if r.result.larvicide_triggered)

    pct_h = round(high / total * 100) if total else 0
    pct_m = round(mid  / total * 100) if total else 0
    pct_s = round(safe / total * 100) if total else 0

    return f"""
    <div style="font-family:sans-serif;padding:12px;min-width:200px">
      <div style="font-weight:700;font-size:14px;margin-bottom:10px;color:#1a1a1a">
        Ringkasan Inspeksi
      </div>
      <div style="font-size:12px;color:#444;margin-bottom:8px">Total titik: <b>{total}</b></div>
      <div style="display:flex;gap:4px;margin-bottom:10px">
        <div style="flex:{pct_h};background:#E24B4A;height:8px;border-radius:2px 0 0 2px" title="Tinggi {pct_h}%"></div>
        <div style="flex:{pct_m};background:#EF9F27;height:8px" title="Sedang {pct_m}%"></div>
        <div style="flex:{pct_s};background:#1D9E75;height:8px;border-radius:0 2px 2px 0" title="Aman {pct_s}%"></div>
      </div>
      <table style="font-size:12px;width:100%;border-collapse:collapse">
        <tr>
          <td><span style="color:#E24B4A">● Potensi Jentik</span></td>
          <td style="text-align:right"><b>{high}</b> ({pct_h}%)</td>
        </tr>
        <tr>
          <td><span style="color:#EF9F27">● Sedang</span></td>
          <td style="text-align:right"><b>{mid}</b> ({pct_m}%)</td>
        </tr>
        <tr>
          <td><span style="color:#1D9E75">● Aman</span></td>
          <td style="text-align:right"><b>{safe}</b> ({pct_s}%)</td>
        </tr>
        <tr style="border-top:1px solid #eee">
          <td style="padding-top:6px;color:#666">Rata-rata skor</td>
          <td style="text-align:right;padding-top:6px"><b>{avg_sc:.4f}</b></td>
        </tr>
        <tr>
          <td style="color:#E24B4A">Larvicide aktif</td>
          <td style="text-align:right"><b>{larv}x</b></td>
        </tr>
      </table>
    </div>
    """


# ---------------------------------------------------------------------------
# Map builder
# ---------------------------------------------------------------------------

class RANGIKMapBuilder:
    """
    Builder untuk peta interaktif Folium dari inspeksi RANGIK.

    Parameters
    ----------
    center : tuple[float, float]
        Koordinat pusat peta (lat, lng). Default: pusat kota Padang.
    zoom_start : int
        Zoom awal Folium (default 13).
    use_cluster : bool
        Aktifkan MarkerCluster untuk banyak titik (default False).
    show_heatmap : bool
        Tampilkan layer heatmap risk score (default True).
    """

    PADANG_CENTER = (-0.9471, 100.3618)

    def __init__(
        self,
        center: tuple[float, float] = PADANG_CENTER,
        zoom_start: int = 13,
        use_cluster: bool = False,
        show_heatmap: bool = True,
    ) -> None:
        self.center = center
        self.zoom_start = zoom_start
        self.use_cluster = use_cluster
        self.show_heatmap = show_heatmap

    def build(self, records: list["InspectionRecord"]) -> folium.Map:
        """
        Bangun objek folium.Map dari daftar InspectionRecord.

        Returns objek Map yang bisa di-save atau di-render ke HTML.
        """
        m = folium.Map(
            location=self.center,
            zoom_start=self.zoom_start,
            tiles="CartoDB positron",
            control_scale=True,
        )

        # Tambahkan tile layer alternatif
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
        folium.TileLayer("CartoDB dark_matter", name="Dark Mode").add_to(m)

        # --- Heatmap layer ---
        if self.show_heatmap and records:
            heat_data = [
                [r.location.lat, r.location.lng, r.result.risk_score]
                for r in records
            ]
            HeatMap(
                heat_data,
                name="Heatmap Risiko",
                min_opacity=0.3,
                max_zoom=16,
                radius=25,
                blur=20,
                gradient={
                    "0.0":  "#1D9E75",
                    "0.35": "#EF9F27",
                    "0.65": "#E24B4A",
                    "1.0":  "#7B0000",
                },
            ).add_to(m)

        # --- Marker layer ---
        marker_layer = folium.FeatureGroup(name="Titik Inspeksi", show=True)

        container = MarkerCluster() if self.use_cluster else marker_layer

        for record in records:
            r = record.result
            color = _RISK_COLORS.get(r.label, "#888")
            icon_name = _RISK_ICONS.get(r.label, "info-sign")

            folium.CircleMarker(
                location=[record.location.lat, record.location.lng],
                radius=10 if record.is_manual else 8,
                color="#fff",
                weight=2,
                fill=True,
                fill_color=color,
                fill_opacity=0.85,
                tooltip=folium.Tooltip(
                    _build_tooltip(record),
                    sticky=True,
                ),
            ).add_to(container if not self.use_cluster else container)

        if self.use_cluster:
            container.add_to(m)
        marker_layer.add_to(m)

        # --- Summary panel ---
        if records:
            summary_html = _build_summary_html(records)
            summary = folium.Element(f"""
            <div style="position:fixed;bottom:30px;right:10px;z-index:1000;
                        background:white;border-radius:8px;
                        border:1px solid #ddd;box-shadow:0 2px 8px rgba(0,0,0,.15)">
              {summary_html}
            </div>
            """)
            m.get_root().html.add_child(summary)

        # --- Legend ---
        legend_html = """
        <div style="position:fixed;top:80px;right:10px;z-index:1000;
                    background:white;padding:10px 14px;border-radius:8px;
                    border:1px solid #ddd;font-family:sans-serif;font-size:12px">
          <div style="font-weight:700;margin-bottom:6px">Zona Risiko DBD</div>
          <div><span style="color:#E24B4A">●</span> Potensi Jentik ≥ 0.65</div>
          <div><span style="color:#EF9F27">●</span> Sedang  0.35–0.65</div>
          <div><span style="color:#1D9E75">●</span> Aman  &lt; 0.35</div>
          <div style="margin-top:6px;color:#666;font-size:10px">
            Model: ANFIS Sugeno · RANGIK
          </div>
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))

        # Layer control
        folium.LayerControl(collapsed=False).add_to(m)

        return m

    def save(
        self,
        records: list["InspectionRecord"],
        output_path: str | Path = "rangik_map.html",
    ) -> Path:
        """Build dan simpan peta ke file HTML."""
        out = Path(output_path)
        m = self.build(records)
        m.save(str(out))
        logger.info("Peta disimpan: %s (%d titik)", out.resolve(), len(records))
        return out
