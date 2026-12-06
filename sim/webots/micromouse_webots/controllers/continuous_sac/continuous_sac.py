"""SAC (aksi KONTINU): robot menemukan dan mencapai target di arena kontinu, world sama dengan Q-learning dan DQN.

Beda dengan DQN/Q-learning: aksi BUKAN salah satu dari 10 pasangan tetap, melainkan kecepatan roda (kiri, kanan)
bernilai riil dalam [W_LO, W_HI] = [-5, 10] rad/s (rentang yang sama dengan tabel ACTIONS). Aktor mengeluarkan
a dalam [-1, 1]^2 lalu dipetakan linear ke kecepatan roda.

Disamakan dengan DQN supaya apple to apple: lingkungan dan reward (arena_env.py + konstanta reward yang diatur
continuous_dqn, diimpor langsung), 13 fitur state (features() milik continuous_dqn, tanpa lapisan buatan),
gamma 0,995 dengan target 20-langkah, jendela konvergen 50 episode >= 0,95, seleksi model dengan evaluasi greedy
(5 arah x 2) tiap 25 episode setelah rate >= 0,9, evaluasi akhir dari 5 arah awal. Tidak ada lapisan pengaman,
pemecah loop, atau ingatan sisi. Tidak ada epsilon: eksplorasi dari entropi (suhu alpha belajar sendiri) dan
MM_WARMUP keputusan acak seragam di awal. Evaluasi greedy memakai aksi rata-rata aktor.

Variabel lingkungan (opsional, hanya bila Webots dijalankan dari terminal):
  MM_EPISODES, MM_SEED, MM_PATIENCE, MM_OUT, MM_EARLY_STOP, MM_SELEKSI, MM_EVAL_ONLY=1 (muat sac_model_best.pt atau
  berkas MM_MODEL; MM_EVAL_HEADINGS, MM_EVAL_REPEATS), MM_WARMUP, MICROMOUSE_QUIT=1
Keluaran di folder ini (atau MM_OUT): episode_log.csv, sac_model.pt, sac_model_last.pt, eval_result.json,
stuck_hotspots.json.
Kolom episode_log.csv: alpha (suhu entropi, pengganti epsilon), states (transisi di replay buffer), wl_rata/wr_rata
(kecepatan roda rata-rata episode, rad/s), putar_frac (porsi keputusan yang dihitung putar di tempat, arena_env.is_spin), entropi, q_rata.
"""
import csv
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "continuous_dqn"))
sys.path.insert(0, str(HERE.parent / "continuous_qlearning"))
sys.path.insert(0, str(HERE))
import arena_env                                       # noqa: E402
from arena_env import ArenaEnv                         # noqa: E402
import continuous_dqn as cd                            # noqa: E402  (konstanta reward, features, HUD, seleksi)
from sac_agent import SACAgent                         # noqa: E402

N_FEATURES = cd.N_FEATURES
GAMMA = float(os.environ.get("MM_GAMMA", "0.995"))
N_STEP = int(os.environ.get("MM_NSTEP", "20"))
HIDDEN = 256                     # 2 lapis x 256 unit (QNet milik DQN: 2 x 128)
W_LO, W_HI = -5.0, 10.0           # batas kecepatan roda (rad/s) = rentang tabel ACTIONS milik Q-learning dan DQN
WARMUP = int(os.environ.get("MM_WARMUP", "3000"))     # keputusan acak awal (~ fase epsilon tinggi pada DQN)
WINDOW, CONVERGED = cd.WINDOW, cd.CONVERGED
SELECT = cd.SELECT
SEL_MIN_RATE, SEL_EVERY = cd.SEL_MIN_RATE, cd.SEL_EVERY
EARLY_STOP = cd.EARLY_STOP
PATIENCE_START = 2000             # patience dihitung mulai episode ini (DQN: sesudah epsilon minimum, ~episode 2.000)
EVAL_HEADINGS, EVAL_REPEATS = cd.EVAL_HEADINGS, cd.EVAL_REPEATS
EPISODES = int(os.environ.get("MM_EPISODES", "6000"))
SEED = int(os.environ.get("MM_SEED", "7"))
PATIENCE = int(os.environ.get("MM_PATIENCE", "800"))
EVAL_ONLY = os.environ.get("MM_EVAL_ONLY") == "1"
OUT_DIR = Path(os.environ.get("MM_OUT") or HERE)
START_HEADING = cd.START_HEADING


def to_wheels(a):
    """a in [-1, 1]^2 -> (wl, wr) rad/s."""
    return tuple(float(W_LO + (v + 1.0) * 0.5 * (W_HI - W_LO)) for v in a)


def dump_hotspots(env):
    def fmt(spots):
        return [{"x": round(h[0], 3), "y": round(h[1], 3), "n": h[2]}
                for h in sorted(spots, key=lambda h: -h[2])]
    (OUT_DIR / "stuck_hotspots.json").write_text(json.dumps(
        {"stuck": fmt(env.hotspots), "tabrakan": fmt(env.crash_spots)}), encoding="utf-8")


def run_episode(env, agent, learn, record_path=False, start_yaw=None):
    env.record_stuck = learn
    raw = env.reset(start_yaw)
    s, _ = cd.features(raw, env.arena, 0)
    display = env.robot.getDevice("state_hud")
    total, path = 0.0, []
    sum_wl = sum_wr = n_spin = 0.0
    q_sum, q_n = 0.0, 0
    while True:
        a = agent.act(s, deterministic=not learn)
        wl, wr = to_wheels(a)
        raw, r, outcome = env.step((wl, wr))
        s2, _ = cd.features(raw, env.arena, env.n_decisions)
        sum_wl += wl
        sum_wr += wr
        n_spin += arena_env.is_spin(wl, wr)
        if learn:
            agent.remember(s, a, r, s2, outcome is not None)
            agent.learn()
            q_sum += agent.last_q
            q_n += 1
        total += r
        cd.draw_state_hud(display, s2, f"wl={wl:+.1f} wr={wr:+.1f}", env.n_decisions, agent.alpha, r, total)
        if record_path:
            x, y, _ = env.true_pose()
            path.append((round(x, 4), round(y, 4)))
        s = s2
        if outcome:
            if learn:
                agent.end_episode(outcome == "goal")
            n = max(env.n_decisions, 1)
            agent.ep_wl, agent.ep_wr, agent.ep_spin = sum_wl / n, sum_wr / n, n_spin / n
            agent.ep_q = q_sum / q_n if q_n else 0.0
            return outcome, env.n_decisions, total, path


def eval_runs(env, agent, verbose=True, record_path=True):
    """Evaluasi greedy (aksi rata-rata aktor) dari beberapa arah awal; format sama dengan Q-learning dan DQN."""
    results, k = [], 0
    n = len(EVAL_HEADINGS) * EVAL_REPEATS
    for h in EVAL_HEADINGS:
        for _ in range(EVAL_REPEATS):
            k += 1
            outcome, steps, total, path = run_episode(env, agent, False, record_path,
                                                      start_yaw=math.radians(90.0 - h))
            results.append({"heading": h, "outcome": outcome, "decisions": steps,
                            "reward": round(total, 2), "sim_time": round(steps * 0.128, 1),
                            "hazard_steps": env.hazard_steps, "path": path})
            if verbose:
                print(f"EVAL {k}/{n}: arah={h:5.1f} {outcome:9s} decisions={steps} R={total:.1f} "
                      f"hazard_steps={env.hazard_steps}")
    return results


eval_score = cd.eval_score


def evaluate(env, agent, fname="eval_result.json", meta=None):
    n = len(EVAL_HEADINGS) * EVAL_REPEATS
    results = eval_runs(env, agent)
    ok = sum(r["outcome"] == "goal" for r in results)
    by_heading = {}
    for r in results:
        by_heading.setdefault(str(r["heading"]), []).append(r["outcome"])
    print("EVAL ringkasan per arah awal (kompas, 0 = utara, 90 = timur):")
    for h, outs in by_heading.items():
        print(f"  {float(h):5.1f} deg: {sum(o == 'goal' for o in outs)}/{len(outs)} goal  {outs}")
    print(f"EVAL success: {ok}/{n}")
    lay = env.layout
    (OUT_DIR / fname).write_text(json.dumps({
        "success": ok, "n": n, "arena": env.arena, "target": list(lay["target"]), "start": list(env.start),
        "target_r": env.target_r, "obstacles": lay["obstacles"], "hazards": lay["hazards"],
        "headings": list(EVAL_HEADINGS), "repeats": EVAL_REPEATS, "by_heading": by_heading,
        "algoritma": "SAC", "wheel_range": [W_LO, W_HI], "gamma": GAMMA, "n_step": N_STEP, "seed": SEED,
        "train": meta or {}, "episodes": results}), encoding="utf-8")


def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = ArenaEnv()
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    agent = SACAgent(N_FEATURES, rng, gamma=GAMMA, n_step=N_STEP, warmup=WARMUP, hidden=HIDDEN)
    print(f"continuous_sac: seed={SEED} episodes<={EPISODES} gamma={GAMMA} n_step={N_STEP} warmup={WARMUP}")
    print(f"  aksi kontinu: kecepatan roda kiri/kanan dalam [{W_LO}, {W_HI}] rad/s; target_known={arena_env.TARGET_KNOWN}")
    print(f"  reward: r_step={arena_env.R_STEP} r_goal_time={arena_env.R_GOAL_TIME} r_stuck={arena_env.R_STUCK} "
          f"r_spin={arena_env.R_SPIN}")
    print(f"  start_heading={START_HEADING}")

    if EVAL_ONLY:
        agent.load_state_dict(torch.load(os.environ.get("MM_MODEL") or HERE / "sac_model_best.pt")["state"])
        evaluate(env, agent)
        return env

    log = open(OUT_DIR / "episode_log.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(log)
    w.writerow(["episode", "alpha", "decisions", "reward", "outcome", "hazard_steps", "sim_time", "states",
                "start_heading", "end_x", "end_y", "wl_rata", "wr_rata", "putar_frac", "entropi", "q_rata"])
    heading_rng = random.Random(SEED + 1)
    window = deque(maxlen=WINDOW)
    best_rate, since_best, stop, rate = -1.0, 0, "max_episodes", 0.0
    best_sd, best_ep = None, 0
    sel_sd, sel_ep, sel_score, last_sel = None, 0, (-1, 0.0), -10 ** 9
    for ep in range(1, EPISODES + 1):
        heading = heading_rng.uniform(*START_HEADING)
        outcome, steps, total, _ = run_episode(env, agent, True, start_yaw=math.radians(90.0 - heading))
        end_x, end_y, _ = env.true_pose()
        window.append(outcome == "goal")
        rate = sum(window) / len(window)
        w.writerow([ep, f"{agent.alpha:.4f}", steps, f"{total:.2f}", outcome, env.hazard_steps,
                    f"{env.sim_time():.1f}", agent.size, f"{heading:.1f}", f"{end_x:.3f}", f"{end_y:.3f}",
                    f"{agent.ep_wl:.2f}", f"{agent.ep_wr:.2f}", f"{agent.ep_spin:.3f}",
                    f"{agent.last_entropy:.3f}", f"{agent.ep_q:.3f}"])
        log.flush()
        if ep % 50 == 0:
            dump_hotspots(env)
            torch.save({"state": agent.state_dict(), "rate": rate, "episode": ep}, OUT_DIR / "sac_model_last.pt")
        print(f"EP {ep:4d} alpha={agent.alpha:.3f} {outcome:9s} decisions={steps:3d} R={total:7.1f} "
              f"hazard={env.hazard_steps:3d} rate{len(window)}={rate:.2f} loss={agent.last_loss:.4f} "
              f"buffer={agent.size} sukses={agent.succ.size} H={agent.last_entropy:.2f} Q={agent.ep_q:.2f}")
        if len(window) == WINDOW:
            if rate > best_rate:
                best_rate, since_best = rate, 0
                best_sd, best_ep = agent.state_dict(), ep
                if not SELECT:
                    torch.save({"state": best_sd, "rate": rate, "episode": ep}, OUT_DIR / "sac_model.pt")
            elif ep >= PATIENCE_START:
                since_best += 1
            if SELECT and rate >= SEL_MIN_RATE and (ep - last_sel >= SEL_EVERY or (EARLY_STOP and rate >= CONVERGED)):
                last_sel = ep
                sc = eval_score(eval_runs(env, agent, verbose=False, record_path=False))
                print(f"SELEKSI ep {ep}: evaluasi greedy {sc[0]}/{len(EVAL_HEADINGS) * EVAL_REPEATS} goal, "
                      f"keputusan rata-rata {-sc[1]:.0f}" + ("  <- terbaik" if sc > sel_score else ""))
                if sc > sel_score:
                    sel_score, sel_ep, sel_sd = sc, ep, agent.state_dict()
                    torch.save({"state": sel_sd, "rate": rate, "episode": ep, "eval_goal": sc[0]}, OUT_DIR / "sac_model.pt")
            if EARLY_STOP and rate >= CONVERGED:
                stop = "converged"
                break
            if EARLY_STOP and since_best >= PATIENCE:
                stop = "patience"
                break
    log.close()
    dump_hotspots(env)
    print(f"TRAINING selesai: {stop}, episode={ep}, rate_akhir={rate:.2f}, buffer={agent.size}")
    torch.save({"state": agent.state_dict(), "rate": rate, "episode": ep}, OUT_DIR / "sac_model_last.pt")
    if sel_sd is not None:
        print(f"Model terpilih (evaluasi greedy): episode {sel_ep}, {sel_score[0]}/{len(EVAL_HEADINGS) * EVAL_REPEATS} goal, "
              f"keputusan rata-rata {-sel_score[1]:.0f} (disimpan di sac_model.pt)")
    elif best_sd is not None:
        print(f"Model rate tertinggi: episode {best_ep}, success rate {best_rate:.2f} (disimpan di sac_model.pt)")
        if SELECT:
            torch.save({"state": best_sd, "rate": best_rate, "episode": best_ep}, OUT_DIR / "sac_model.pt")
    else:
        torch.save({"state": agent.state_dict(), "rate": rate, "episode": ep}, OUT_DIR / "sac_model.pt")
    use_sd, use_ep = (sel_sd, sel_ep) if sel_sd is not None else (best_sd, best_ep)
    meta = {"stop": stop, "episodes": ep, "updates": agent.updates, "wall_seconds": round(time.time() - t_start),
            "rate_akhir": round(rate, 3), "best_rate": round(best_rate, 3), "best_episode": best_ep,
            "seleksi": SELECT, "model_episode": use_ep if use_sd is not None else ep,
            "seleksi_goal": sel_score[0] if sel_sd is not None else None}
    last_sd = agent.state_dict()
    if use_sd is not None:
        agent.load_state_dict(use_sd)
    print(f"Evaluasi UTAMA: model episode {use_ep if use_sd is not None else ep} -> eval_result.json; "
          f"updates={agent.updates} waktu={meta['wall_seconds']} s")
    evaluate(env, agent, "eval_result.json", meta)
    if use_sd is not None and use_ep != ep:
        agent.load_state_dict(last_sd)
        print(f"Evaluasi pembanding: jaringan terakhir (episode {ep}) -> eval_result_terakhir.json")
        evaluate(env, agent, "eval_result_terakhir.json", meta)
    return env


if __name__ == "__main__":
    env = main()
    if os.environ.get("MICROMOUSE_QUIT") == "1":
        env.robot.simulationQuit(0)
    else:
        while env.robot.step(16) != -1:
            pass
