import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import csv


_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#1b4f72", "#b03a2e",
]


def _method_style(method: str, idx: int) -> tuple[str, str]:
    """Trả về (màu, marker) riêng biệt cho từng phương án."""
    color = _PALETTE[idx % len(_PALETTE)]
    if method.startswith("naive"):
        marker = "o"
    elif method.startswith("mixed"):
        marker = "s"
    elif method.startswith("pairwise"):
        marker = "^"
    elif method.startswith("kahan"):
        marker = "D"
    else:
        marker = "x"
    return color, marker


def err_plot(rows: list[dict], out_path: Path | str) -> None:
    """Ve do thi sai so tuong doi tang theo kich co tren thang log-log"""
    fig, ax = plt.subplots(figsize=(8, 5))

    grouped = {}
    for row in rows:
        method = str(row["phuong_an"])
        size = float(row["kich_co"])
        err = float(row["sai_so"])
        grouped.setdefault(method, []).append((size, err))

    for idx, (method, pairs) in enumerate(grouped.items()):
        pairs.sort(key = lambda p: p[0])
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        color, marker = _method_style(method, idx)
        ax.plot(xs, ys, marker = marker, color = color, label = method)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kích cỡ N")
    ax.set_ylabel("Sai số tương đối")
    ax.set_title("Sai số theo kích cỡ N")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=8.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

def time_plot(rows: list[dict], out_path: Path | str) -> None:
    """Ve do thi thoi gian chay tang theo kich co N tren thang log-log"""
    fig, ax = plt.subplots(figsize=(8, 5))

    grouped = {}
    for row in rows:
        method = str(row["phuong_an"])
        run_time = float(row["thoi_gian_s"])
        size = float(row["kich_co"])
        grouped.setdefault(method, []).append((size, run_time))

    for idx, (method, pairs) in enumerate(grouped.items()):
        pairs.sort(key = lambda p: p[0])
        xs = np.array([p[0] for p in pairs], dtype = float)
        ys = np.array([p[1] for p in pairs], dtype = float)
        color, marker = _method_style(method, idx)

        if len(set(xs)) < 2:
            ax.plot(xs, ys, marker=marker, color=color, label=method)
            continue
        log_xs, log_ys = np.log(xs), np.log(ys)
        slope, intercept = np.polyfit(log_xs, log_ys, 1)

        line = ax.plot(xs, ys, marker = marker, color = color, label = f"{method} (doc = {slope:.2f})")[0]
        ax.plot(xs, np.exp(intercept + slope * log_xs), linestyle = "--", alpha = 0.6, color = line.get_color())

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kích cỡ N")
    ax.set_ylabel("Thời gian(s)")
    ax.set_title("Thời gian chạy theo kích cỡ N")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=8.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

def adversarial_plot(rows: list[dict], out_path: Path | str) -> None:
    """Bieu do ngang do bac sai so cua cac phuong an"""
    methods = []
    errs = []
    colors = []

    for row in rows:
        case = row["bai_toan"].split(":")[-1]
        methods.append(f"{row['phuong_an']} ({case})")
        err = float(row["sai_so"])
        if np.isfinite(err):
            errs.append(max(err, 1e-16))
            colors.append("tab:blue")
        else:
            # Nan hoac INF thi cho sai so tuong doi la 1.0
            errs.append(1.0)
            colors.append("tab:red")

    fig, ax = plt.subplots(figsize=(8, max(5, len(methods) * 0.32)))
    ax.barh(methods, errs, color=colors)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Sai số (thang log)")
    ax.set_title("So sánh sai số trong thí nghiệm nghịch")
    ax.grid(True, axis="x", which="both", linestyle="--", alpha=0.5)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

def generate_all(results_dir: str | Path = "results", *, csv_path: str | Path | None = None) -> None:
    """Doc ket_qua.csv va xuat hinh .png vao results_dir"""
    rdir = Path(results_dir)
    csv_path = Path(csv_path) if csv_path is not None else rdir / "ket_qua.csv"
    with csv_path.open("r", encoding = "utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    layers = [r for r in rows if r["bai_toan"].startswith("layer:")]
    normal = layers or [r for r in rows if "adversarial" not in r["bai_toan"].lower()]
    large = [r for r in rows if "large" in r["bai_toan"].lower()]
    adv = [r for r in rows if "adversarial" in r["bai_toan"].lower()]

    if normal:
        err_plot(normal, rdir / "sai_so_theo_N.png")
    if large:
        time_plot(large, rdir / "thoi_gian_log_log.png")
    if adv:
        adversarial_plot(adv, rdir / "thi_nghiem_nghich.png")
