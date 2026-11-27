"""
LNN vs PID benchmark for Drone-Navigation-Using-Liquid-Neural-Network.

How to run (needs your normal project setup: torch, numpy, fastapi):
    cd Drone-Navigation-Using-Liquid-Neural-Network/backend
    python drone_benchmark.py            # 30 seeds per difficulty
    python drone_benchmark.py --seeds 10 # quicker

It uses your own SimulationEngine, trained lnn_weights.pt and PID controller
unchanged. Both drones fly the same wind (same seed) on each run.
Reports, per difficulty: mean distance-to-target while flying, missions
completed within the step cap, and collisions.
"""
import argparse, io, contextlib
import numpy as np
from main import SimulationEngine
from simulation.environment import Environment

def run(difficulty, seed, cap):
    with contextlib.redirect_stdout(io.StringIO()):
        eng = SimulationEngine()
        eng.reset(difficulty)
    eng.env = Environment(seed=seed)
    eng.env.set_difficulty(difficulty)
    l_err, p_err, l_done, p_done = [], [], False, False
    for _ in range(cap):
        eng.step()
        if not l_done:
            l_err.append(eng.lnn_errors[-1]); l_done = eng.lnn_mission.all_complete()
        if not p_done:
            p_err.append(eng.pid_errors[-1]); p_done = eng.pid_mission.all_complete()
        if l_done and p_done:
            break
    return dict(l_err=np.mean(l_err), p_err=np.mean(p_err), l_done=l_done, p_done=p_done,
                l_col=eng.lnn_collisions, p_col=eng.pid_collisions)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--cap", type=int, default=2500, help="max steps per run (dt = 0.05 s)")
    a = ap.parse_args()
    print(f"{'difficulty':9s} {'LNN err':>8s} {'PID err':>8s} {'LNN done':>9s} {'PID done':>9s} {'LNN col':>8s} {'PID col':>8s}")
    tot_l = tot_p = tot = 0
    for d in ["calm", "normal", "stormy", "extreme"]:
        rs = [run(d, s, a.cap) for s in range(1, a.seeds + 1)]
        m = lambda k: np.mean([r[k] for r in rs])
        ld, pd = sum(r["l_done"] for r in rs), sum(r["p_done"] for r in rs)
        tot_l += ld; tot_p += pd; tot += len(rs)
        print(f"{d:9s} {m('l_err'):8.2f} {m('p_err'):8.2f} {ld:>6d}/{len(rs)} {pd:>6d}/{len(rs)} {m('l_col'):8.1f} {m('p_col'):8.1f}")
    print(f"\nMissions completed overall: LNN {tot_l}/{tot}, PID {tot_p}/{tot}")
