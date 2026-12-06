#!/usr/bin/env python3
"""Analisis hasil continuous_sac: satu grafik = satu berkas, semua di hasil_analisis/.

Memakai ulang fungsi gambar dari ../continuous_qlearning/analisis.py (peta, reward, success rate, dst) dan menambah
grafik khusus SAC (suhu alpha, Q rata-rata, kecepatan roda rata-rata). Tidak ada epsilon dan tidak ada tabel aksi.

Pakai (dari folder ini, di luar Webots):
    python analisis.py                  # episode_log.csv + eval_result.json -> hasil_analisis/*.png
    python analisis.py --best           # file *_best -> hasil_analisis/*_best.png
    python analisis.py --gif --episode 3   # animasi uji evaluasi ke-3

Berkas yang dibuat (nomor sama dengan continuous_dqn bila ada padanannya):
    01_reward                 05_langkah_area_bahaya      09_heatmap_tabrakan
    02_success_rate_alpha     06_q_rata_rata              10_jalur_peta_rintangan, 11_heatmap_tabrakan_peta_rintangan
    03_langkah_episode_sukses 07_jalur_evaluasi               (hanya bila ada eval_result_rintangan[_best].json, atau --rintangan)
    04_komposisi_hasil        08_titik_akhir              lalu animasi (--gif), kecepatan_roda, ringkasan.txt
Tiap nama berakhiran _best bila memakai --best.
"""
import argparse
import csv
import importlib.util
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_QA = HERE.parent / "continuous_qlearning" / "analisis.py"
sys.path.insert(0, str(_QA.parent))
_spec = importlib.util.spec_from_file_location("analisis_q", _QA)
qa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qa)
plt, moving, save_one = qa.plt, qa.moving, qa.save_one

Y_MAX = 8.0     # batas atas target (sac_agent.py), skala imbalan x0,05


def load_sac(path):
    txt = Path(path).read_bytes().replace(b"\x00", b"").decode("utf-8", "ignore")
    need = ("alpha", "decisions", "reward", "outcome", "hazard_steps", "states")
    rows = [r for r in csv.DictReader(io.StringIO(txt))
            if (r.get("episode") or "").strip().isdigit() and all(r.get(k) not in (None, "") for k in need)]
    if not rows:
        raise SystemExit(f"{path} tidak berisi baris episode yang valid")

    def col(name, cast=float, default=0.0):
        return np.array([cast(r[name]) if r.get(name) not in (None, "") else default for r in rows])

    return {"ep": col("episode", int), "alpha": col("alpha"), "dec": col("decisions", int), "rew": col("reward"),
            "out": np.array([r["outcome"] for r in rows]), "haz": col("hazard_steps", int),
            "states": col("states", int), "x": col("end_x"), "y": col("end_y"), "head": col("start_heading"),
            "wl": col("wl_rata"), "wr": col("wr_rata"), "putar": col("putar_frac"),
            "entropi": col("entropi"), "q": col("q_rata")}


def panel_success_alpha(ax, d, W):
    goal = d["out"] == "goal"
    ax.plot(d["ep"], moving(goal.astype(float), W), color=qa.COL["goal"], lw=2, label=f"success rate ({W} ep)")
    ax.set(title="Success rate dan suhu entropi alpha", xlabel="episode", ylabel="success rate", ylim=(-0.02, 1.02))
    a2 = ax.twinx()
    a2.plot(d["ep"], d["alpha"], color="#4477cc", lw=1.3, ls="--", label="alpha")
    a2.set_ylabel("alpha", color="#4477cc")
    a2.set_yscale("log")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    ax.grid(alpha=.25)


def panel_q(ax, d, W):
    ax.scatter(d["ep"], d["q"], s=5, c="#7a4fb5", alpha=.3)
    ax.plot(d["ep"], moving(d["q"], W), "k", lw=1.8, label=f"rata-rata {W}")
    ax.axhline(Y_MAX, color="#d64545", ls="--", lw=1, label=f"batas target {Y_MAX:g}")
    ax.axhline(0, color="#999", lw=.8)
    ax.set(title="Q kritik rata-rata (skala imbalan x0,05)", xlabel="episode", ylabel="Q")
    ax.legend(fontsize=8)
    ax.grid(alpha=.25)


def panel_wheels(ax, d, W):
    ax.plot(d["ep"], moving(d["wl"], W), color="#2d6fd6", lw=1.8, label="roda kiri rata-rata")
    ax.plot(d["ep"], moving(d["wr"], W), color="#d6772d", lw=1.8, label="roda kanan rata-rata")
    a2 = ax.twinx()
    a2.plot(d["ep"], moving(d["putar"], W), color="#7a4fb5", lw=1.2, ls="--", label="porsi putar di tempat")
    a2.set_ylim(0, 1)
    a2.set_ylabel("porsi putar di tempat")
    ax.axhline(0, color="#999", lw=.8)
    ax.set(title=f"Kecepatan roda rata-rata per episode (rata-rata {W})", xlabel="episode", ylabel="rad/s")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax.grid(alpha=.25)


def summary(d, lay, W):
    n = len(d["ep"])
    cnt = {k: int((d["out"] == k).sum()) for k in qa.OUTCOMES}
    m = moving((d["out"] == "goal").astype(float), W)
    k = int(np.argmax(m[W - 1:])) + W - 1 if n >= W else int(np.argmax(m))
    L = ["RINGKASAN TRAINING (SAC, aksi kontinu: kecepatan roda kiri/kanan)",
         f"  episode            : {n} (ep {d['ep'][0]}-{d['ep'][-1]})",
         f"  hasil              : goal {cnt['goal']} ({cnt['goal'] / n * 100:.0f}%), tabrakan {cnt['collision']}, "
         f"macet {cnt['stuck']}, timeout {cnt['timeout']}",
         f"  success rate maks  : {m[k]:.2f} (jendela {W}) di episode {d['ep'][k]}",
         f"  alpha akhir        : {d['alpha'][-1]:.4f}",
         f"  langkah di bahaya  : rata-rata {d['haz'].mean():.1f} per episode"]
    L += ["", "EVALUASI GREEDY (aksi rata-rata aktor)", f"  sampai target      : {lay['success']}/{lay['n']}"]
    for h, outs in (lay.get("by_heading") or {}).items():
        L.append(f"  arah {float(h):5.1f} deg    : {sum(o == 'goal' for o in outs)}/{len(outs)} goal")
    dec = [e["decisions"] for e in lay["episodes"] if e["outcome"] == "goal"]
    if dec:
        L.append(f"  langkah (goal)     : {min(dec)}-{max(dec)} keputusan (~{max(dec) * 0.128:.0f} s)")
    tail = slice(max(0, n - 100), n)
    c = Counter(d["out"][tail])
    g = d["out"][tail] == "goal"
    L += ["", "100 EPISODE TERAKHIR", "  hasil              : " + ", ".join(f"{k} {c.get(k, 0)}" for k in qa.OUTCOMES)]
    if g.any():
        dd = d["dec"][tail][g]
        L.append(f"  keputusan per goal : rata-rata {dd.mean():.0f} (min {dd.min()}, maks {dd.max()})")
    L.append(f"  Q rata-rata        : {d['q'][tail].mean():.2f} (batas atas target {Y_MAX:g})")
    L.append(f"  roda kiri / kanan  : {d['wl'][tail].mean():.2f} / {d['wr'][tail].mean():.2f} rad/s; "
             f"putar di tempat {d['putar'][tail].mean() * 100:.0f}% keputusan")
    bad = d["out"][tail] != "goal"
    if bad.any():
        cc = Counter((str(o), round(float(x), 1), round(float(y), 1))
                     for o, x, y in zip(d["out"][tail][bad], d["x"][tail][bad], d["y"][tail][bad]))
        L.append("  titik gagal terbanyak (jenis, x, y): " + "; ".join(f"{k} x{v}" for k, v in cc.most_common(5)))
    L += ["", "EVALUASI PER ARAH (detail uji)"]
    for e in lay["episodes"]:
        L.append(f"  arah {e['heading']:5.1f}: {e['outcome']:9s} {e['decisions']:4d} keputusan, hazard {e['hazard_steps']}")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--last", type=int, default=0)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--bins", type=int, default=240)
    ap.add_argument("--sigma", type=float, default=0.065)
    ap.add_argument("--rintangan", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    sfx = "_best" if a.best else ""
    csv_path = Path(a.csv) if a.csv else HERE / f"episode_log{sfx}.csv"
    eval_path = Path(a.eval) if a.eval else HERE / f"eval_result{sfx}.json"
    outdir = Path(a.outdir) if a.outdir else HERE / "hasil_analisis"
    for p in (csv_path, eval_path):
        if not p.exists():
            raise SystemExit(f"tidak ada {p.name} (jalankan training dulu)")
    outdir.mkdir(parents=True, exist_ok=True)

    d = load_sac(csv_path)
    keep = d["ep"] >= a.start
    if a.last:
        keep &= d["ep"] > d["ep"].max() - a.last
    d = {k: v[keep] for k, v in d.items()}
    d["eps"] = d["alpha"]           # kunci "eps" dibaca sebagian panel bersama; di SAC tidak dipakai
    lay = json.loads(eval_path.read_text(encoding="utf-8"))
    W = a.window
    wide, square = (9, 5.5), (7.5, 7.5)

    save_one(outdir, "01_reward", sfx, wide, lambda ax: qa.panel_reward(ax, d, W))
    save_one(outdir, "02_success_rate_alpha", sfx, wide, lambda ax: panel_success_alpha(ax, d, W))
    save_one(outdir, "03_langkah_episode_sukses", sfx, wide, lambda ax: qa.panel_steps_goal(ax, d, W))
    save_one(outdir, "04_komposisi_hasil", sfx, wide, lambda ax: qa.panel_composition(ax, d, W))
    save_one(outdir, "05_langkah_area_bahaya", sfx, wide, lambda ax: qa.panel_hazard(ax, d, W))
    save_one(outdir, "06_q_rata_rata", sfx, wide, lambda ax: panel_q(ax, d, W))
    save_one(outdir, "07_jalur_evaluasi", sfx, square, lambda ax: qa.panel_paths(ax, lay))
    save_one(outdir, "08_titik_akhir", sfx, square, lambda ax: qa.panel_endpoints(ax, d, lay))
    col = d["out"] == "collision"
    h = qa.heat_hist(d, lay, a.bins, col, a.sigma)

    def draw_heat(ax):
        im = qa.panel_heat(ax, d, lay, h, max(1, h.max()), f"Heatmap tabrakan: {int(col.sum())} tabrakan",
                           np.ones(len(d["ep"]), bool))
        ax.figure.colorbar(im, ax=ax, fraction=.046, pad=.02, label="tabrakan per 0,1 m × 0,1 m (dihaluskan)")

    save_one(outdir, "09_heatmap_tabrakan", sfx, square, draw_heat)
    n_r = qa.peta_rintangan(outdir, sfx, a.rintangan or HERE / f"eval_result_rintangan{sfx}.json", 10, a.bins, a.sigma)
    k = 10 + n_r
    j = k + (1 if a.gif else 0)
    save_one(outdir, f"{j}_kecepatan_roda", sfx, wide, lambda ax: panel_wheels(ax, d, W))
    txt = "\n".join(summary(d, lay, W)) + "\n"
    (outdir / f"ringkasan{sfx}.txt").write_text(txt, encoding="utf-8")
    print("ditulis:", outdir / f"ringkasan{sfx}.txt")
    if a.gif:
        qa.make_gif(lay, a.episode, outdir / f"{k}_animasi_jalur_evaluasi{sfx}.gif")


if __name__ == "__main__":
    main()
