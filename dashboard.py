from __future__ import annotations

import argparse
import logging
import sys
import time
import webbrowser
from pathlib import Path

# ── Rich (terminal UI) ──────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
    from rich.table import Table
    from rich.text import Text
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from anfis_model import ANFISEngine, SensorReading
from map_viz import RANGIKMapBuilder
from simulator import (
    PADANG_LOCATIONS,
    RANGIKSimulator,
    SensorNoiseProfile,
    InspectionRecord,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("rangik.dashboard")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MODEL_PATH = Path(__file__).parent / "model_anfis_jentik.pkl"
DEFAULT_OUTPUT = Path("rangik_map.html")


# ---------------------------------------------------------------------------
# Rich helpers
# ---------------------------------------------------------------------------

_RISK_STYLES = {
    "Potensi Jentik": "bold red",
    "Sedang":         "bold yellow",
    "Aman":           "bold green",
}

def _risk_text(label: str) -> Text:
    return Text(label, style=_RISK_STYLES.get(label, "white"))

def _score_bar(score: float, width: int = 20) -> Text:
    filled = round(score * width)
    bar = "█" * filled + "░" * (width - filled)
    style = "red" if score >= 0.65 else "yellow" if score >= 0.35 else "green"
    return Text(f"[{bar}] {score:.4f}", style=style)


def build_live_panel(records: list[InspectionRecord], stats) -> Panel:
    """Bangun panel Rich dari record terbaru."""
    # Stats row
    stat_table = Table.grid(padding=(0, 3))
    stat_table.add_column(justify="left")
    stat_table.add_column(justify="right")
    stat_table.add_column(justify="left")
    stat_table.add_column(justify="right")
    stat_table.add_row(
        "Total titik",   Text(str(stats.total),          style="bold"),
        "Risiko tinggi", Text(str(stats.high_risk),       style="bold red"),
    )
    stat_table.add_row(
        "Sedang",        Text(str(stats.moderate),        style="bold yellow"),
        "Aman",          Text(str(stats.safe),            style="bold green"),
    )
    stat_table.add_row(
        "Larvicide aktif", Text(str(stats.larvicide_count) + "x", style="bold red"),
        "", "",
    )

    # Log table (10 terakhir)
    log_table = Table(
        show_header=True,
        header_style="bold dim",
        box=None,
        padding=(0, 1),
        expand=True,
    )
    log_table.add_column("Waktu",    width=10, style="dim")
    log_table.add_column("Src",      width=7)
    log_table.add_column("Lokasi",   min_width=26)
    log_table.add_column("Suhu",     width=7, justify="right")
    log_table.add_column("pH",       width=6, justify="right")
    log_table.add_column("Turb",     width=8, justify="right")
    log_table.add_column("TDS",      width=8, justify="right")
    log_table.add_column("Score",    width=30)
    log_table.add_column("Label",    width=16)

    for rec in reversed(records[-10:]):
        rd = rec.reading
        src = Text("MANUAL", style="bold #E65C00") if rec.is_manual else Text("AUTO", style="dim")
        log_table.add_row(
            rec.timestamp.strftime("%H:%M:%S"),
            src,
            rec.location.name,
            f"{rd.suhu:.1f}°C",
            f"{rd.ph:.2f}",
            f"{rd.turbidity:.0f}",
            f"{rd.tds:.0f}",
            _score_bar(rec.result.risk_score),
            _risk_text(rec.result.label),
        )

    from rich.columns import Columns
    from rich import box as rbox

    content = Panel(stat_table, title="[bold]Statistik", border_style="dim", padding=(0,1))
    log_panel = Panel(log_table, title="[bold]Log Inspeksi (10 terbaru)", border_style="dim")

    from rich.console import Group
    return Panel(
        Group(content, log_panel),
        title="[bold #E65C00]⬡ RANGIK — Simulasi ANFIS Padang[/]",
        subtitle="[dim]Ctrl+C untuk berhenti[/]",
        border_style="#E65C00",
        padding=(0, 1),
    )


# ---------------------------------------------------------------------------
# Interactive manual input
# ---------------------------------------------------------------------------

def prompt_manual_inspection(sim: RANGIKSimulator, console) -> None:
    """Prompt user untuk input titik manual via terminal."""
    console.print("\n[bold]— Input Manual —[/]")
    try:
        name     = input("  Nama lokasi            : ").strip() or "Titik Manual"
        suhu     = float(input("  Suhu (°C)  [24–36]    : ") or "28")
        ph       = float(input("  pH         [4.5–8.5]  : ") or "7.0")
        turbidity= float(input("  Turbidity  (NTU)      : ") or "100")
        tds      = float(input("  TDS        (ppm)      : ") or "300")
    except (ValueError, EOFError):
        console.print("[red]Input tidak valid, dilewati.[/]")
        return

    rec = sim.inspect_manual(name, suhu, ph, turbidity, tds)
    console.print(
        f"\n  [bold]Hasil:[/] {rec.result.label} — "
        f"[bold]score={rec.result.risk_score:.4f}[/]"
    )
    if rec.result.larvicide_triggered:
        console.print("  [bold red]⚠ Pompa larvasida diaktifkan![/]")
    console.print()


# ---------------------------------------------------------------------------
# Main simulation runner
# ---------------------------------------------------------------------------

def run_simulation(
    model_path: Path,
    steps: int,
    interval: float,
    output: Path,
    do_manual: bool,
    no_ui: bool,
    open_browser: bool,
) -> None:

    # 1. Load model
    engine = ANFISEngine(model_path=model_path)

    # 2. Buat simulator
    sim = RANGIKSimulator(
        engine=engine,
        interval=interval,
        noise_profile=SensorNoiseProfile(high_risk_bias=0.35),
        seed=42,
    )

    # 3. Run
    if no_ui or not HAS_RICH:
        # ── Headless mode ──────────────────────────────────────────────────
        print(f"RANGIK Simulator — {steps} langkah, interval {interval}s")
        print("-" * 70)

        def print_record(rec: InspectionRecord) -> None:
            print(rec)

        sim.subscribe(print_record)

        try:
            for record in sim.iter_inspections(max_steps=steps):
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nDihentikan.")

    else:
        # ── Rich live UI ───────────────────────────────────────────────────
        console = Console()
        records_live: list[InspectionRecord] = []

        def on_record(rec: InspectionRecord) -> None:
            records_live.append(rec)

        sim.subscribe(on_record)

        try:
            with Live(
                build_live_panel(records_live, sim.stats),
                console=console,
                refresh_per_second=4,
                screen=False,
            ) as live:
                for _ in sim.iter_inspections(max_steps=steps):
                    live.update(build_live_panel(records_live, sim.stats))
                    time.sleep(interval)

        except KeyboardInterrupt:
            console.print("\n[dim]Simulasi dihentikan.[/]")

        # ── Manual input setelah simulasi ──────────────────────────────────
        if do_manual and HAS_RICH:
            while True:
                console.print(
                    "\n[bold]Tambah titik manual?[/] "
                    "([green]y[/] = ya, [red]n[/] = selesai)"
                )
                ans = input("  > ").strip().lower()
                if ans != "y":
                    break
                prompt_manual_inspection(sim, console)

        # ── Print final stats ──────────────────────────────────────────────
        console.print(f"\n[bold]Statistik akhir:[/] {sim.stats}")

    # 4. Build & save map
    builder = RANGIKMapBuilder(
        use_cluster=len(sim.records) > 40,
        show_heatmap=len(sim.records) >= 5,
    )
    out_path = builder.save(sim.records, output)

    if HAS_RICH and not no_ui:
        from rich.console import Console as C
        C().print(f"\n[bold green]✓ Peta disimpan:[/] {out_path.resolve()}")
    else:
        print(f"\nPeta disimpan: {out_path.resolve()}")

    if open_browser:
        webbrowser.open(out_path.resolve().as_uri())


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RANGIK — Simulasi ANFIS deteksi jentik nyamuk, Padang",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        metavar="PATH",
        help="Path ke model_anfis_jentik.pkl (default: direktori yang sama)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        metavar="N",
        help="Jumlah langkah simulasi otomatis (default: 20)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        metavar="SEC",
        help="Jeda antar titik dalam detik (default: 1.0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="FILE",
        help="Nama file output peta HTML (default: rangik_map.html)",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Aktifkan prompt input manual setelah simulasi selesai",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Mode headless tanpa Rich UI (output teks biasa)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Buka peta di browser setelah selesai",
    )

    args = parser.parse_args()

    run_simulation(
        model_path=args.model,
        steps=args.steps,
        interval=args.interval,
        output=args.output,
        do_manual=args.manual,
        no_ui=args.no_ui,
        open_browser=args.open_browser,
    )


if __name__ == "__main__":
    main()
