"""Bandingkan hasil program dengan ukuran asli (ground truth).

Membaca ringkasan dari ``tools/ukur_video.py`` dan ``ground_truth.json``,
lalu mencetak tabel error per besaran + MAE/MAPE, dan menulis laporan
Markdown siap tempel ke README.

Contoh:
    python tools/evaluasi.py --ringkasan hasil/rekaman_ringkasan.json
    python tools/evaluasi.py --ringkasan hasil/rekaman_ringkasan.json --md hasil/evaluasi.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_GT = Path("ground_truth.json")
DEFAULT_MD = Path("hasil") / "evaluasi.md"


def latest_summary() -> Path | None:
    folder = Path("hasil")
    if not folder.is_dir():
        return None
    files = sorted(folder.glob("*_ringkasan.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def lookup(summary: dict, segmen: str, ukuran: str) -> float | None:
    block = (summary.get("segmen") or {}).get(segmen)
    if not isinstance(block, dict):
        return None
    value = block.get(ukuran)
    return float(value) if isinstance(value, (int, float)) else None


def build_rows(summary: dict, ground_truth: dict) -> list[dict]:
    rows = []
    for item in ground_truth.get("pembanding", []):
        asli = item.get("asli_cm")
        segmen = str(item.get("segmen", ""))
        ukuran = str(item.get("ukuran", ""))
        program = lookup(summary, segmen, ukuran)
        row = {
            "nama": item.get("nama", ukuran),
            "asli_cm": float(asli) if isinstance(asli, (int, float)) else None,
            "segmen": segmen,
            "ukuran": ukuran,
            "program_cm": program,
            "galat_cm": None,
            "galat_persen": None,
        }
        if row["asli_cm"] is not None and program is not None and row["asli_cm"] != 0:
            row["galat_cm"] = program - row["asli_cm"]
            row["galat_persen"] = row["galat_cm"] / row["asli_cm"] * 100.0
        rows.append(row)
    return rows


def to_markdown(rows: list[dict], summary: dict, mae: float | None, mape: float | None) -> str:
    lines = [
        "# Evaluasi pengukuran",
        "",
        f"Kalibrasi: `{summary.get('kalibrasi', '-')}`  ",
        f"Sumber: `{summary.get('sumber', '-')}`  ",
        f"Dibuat: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "| Besaran | Asli (cm) | Program (cm) | Galat (cm) | Galat (%) |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        asli = "-" if row["asli_cm"] is None else f"{row['asli_cm']:.1f}"
        program = "-" if row["program_cm"] is None else f"{row['program_cm']:.1f}"
        galat = "-" if row["galat_cm"] is None else f"{row['galat_cm']:+.1f}"
        persen = "-" if row["galat_persen"] is None else f"{row['galat_persen']:+.1f}"
        lines.append(f"| {row['nama']} | {asli} | {program} | {galat} | {persen} |")
    lines.append("")
    if mae is not None:
        lines.append(f"- MAE: **{mae:.2f} cm**")
    if mape is not None:
        lines.append(f"- MAPE: **{mape:.2f}%**")
    lines.append("")

    koreksi = summary.get("koreksi_jarak") or {}
    if koreksi:
        aktif = "aktif" if koreksi.get("aktif") else "tidak aktif"
        lines.append(
            f"Koreksi jarak: {aktif} "
            f"(B' {koreksi.get('baseline_efektif', '-')} {koreksi.get('satuan', '')}, "
            f"delta {koreksi.get('delta_px', '-')} px)"
        )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluasi hasil pengukuran terhadap ground truth.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--ringkasan", help="file *_ringkasan.json (default: terbaru di hasil/)")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="file ground truth")
    parser.add_argument("--md", default=str(DEFAULT_MD), help="laporan Markdown keluaran")
    args = parser.parse_args(argv)

    summary_path = Path(args.ringkasan) if args.ringkasan else latest_summary()
    if summary_path is None or not summary_path.is_file():
        raise SystemExit(
            "Ringkasan tidak ditemukan. Jalankan tools/ukur_video.py dulu, "
            "atau berikan --ringkasan hasil/<nama>_ringkasan.json"
        )
    gt_path = Path(args.gt)
    if not gt_path.is_file():
        raise SystemExit(f"Ground truth tidak ditemukan: {gt_path}")

    summary = json.loads(summary_path.read_text("utf-8"))
    ground_truth = json.loads(gt_path.read_text("utf-8"))
    rows = build_rows(summary, ground_truth)

    print(f"[info] ringkasan: {summary_path}")
    print(f"[info] ground truth: {gt_path}")
    print()
    header = f"{'besaran':<34} {'asli':>7} {'program':>9} {'galat':>8} {'galat %':>8}"
    print(header)
    print("-" * len(header))
    for row in rows:
        asli = "-" if row["asli_cm"] is None else f"{row['asli_cm']:.1f}"
        program = "-" if row["program_cm"] is None else f"{row['program_cm']:.1f}"
        galat = "-" if row["galat_cm"] is None else f"{row['galat_cm']:+.1f}"
        persen = "-" if row["galat_persen"] is None else f"{row['galat_persen']:+.1f}"
        print(f"{row['nama']:<34} {asli:>7} {program:>9} {galat:>8} {persen:>8}")

    valid = [r for r in rows if r["galat_cm"] is not None]
    mae = mape = None
    if valid:
        mae = sum(abs(r["galat_cm"]) for r in valid) / len(valid)
        mape = sum(abs(r["galat_persen"]) for r in valid) / len(valid)
        print(f"\nMAE  : {mae:.2f} cm")
        print(f"MAPE : {mape:.2f}%")
    missing = [r for r in rows if r["asli_cm"] is None]
    if missing:
        print(
            f"\n[info] {len(missing)} baris belum diisi di {gt_path.name}. "
            f"Isi 'asli_cm' dengan hasil ukur manual agar ikut dievaluasi."
        )
    no_data = [r for r in rows if r["asli_cm"] is not None and r["program_cm"] is None]
    if no_data:
        print("\n[info] besaran berikut tidak ada di ringkasan (cek nama segmen):")
        for row in no_data:
            print(f"  - {row['nama']}: segmen '{row['segmen']}', ukuran '{row['ukuran']}'")

    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(to_markdown(rows, summary, mae, mape), "utf-8")
    print(f"\n[hasil] laporan evaluasi: {md_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
