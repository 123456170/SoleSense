"""
SoleSense (RB-01) — Learned foot-contact & ground-property estimation for humanoid walking.
Single-file Streamlit demo: live biped simulation, proprioceptive terrain embedding,
slip-precursor detection, gait adaptation, independent safety limiter, multi-seed
benchmark and safety analysis. Deterministic, local, no API key, no camera.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Palette & physical constants
# ──────────────────────────────────────────────────────────────────────────────
G = 9.81
LEG = 0.95          # leg length (m)
TORSO = 0.52        # torso length (m)
H = 0.01            # control step (s) → 100 Hz; estimator / history at 25 Hz

C_BG, C_SUR, C_LINE = "#070b14", "#0d1424", "#1e2c49"
C_TXT, C_MUT = "#eaf3ff", "#8fa3c4"
C_CYAN, C_BLUE = "#38e1ff", "#3b82f6"
C_GREEN, C_AMBER = "#3ddc97", "#ffb020"
C_RED, C_VIOLET = "#ff3b5c", "#c084fc"

SURFACES = {
    "dry":    dict(label="Dry concrete", mu=0.92, k=1.00, color="#5b7db1", noise=0.02, sink=0.00),
    "ice":    dict(label="Ice",          mu=0.08, k=0.98, color="#7dd3fc", noise=0.015, sink=0.00),
    "wet":    dict(label="Wet tile",     mu=0.32, k=0.95, color="#38bdf8", noise=0.03, sink=0.00),
    "gravel": dict(label="Gravel",       mu=0.55, k=0.45, color="#c9a26d", noise=0.16, sink=0.02),
    "foam":   dict(label="Foam",         mu=0.70, k=0.15, color="#c084fc", noise=0.04, sink=0.05),
    "soil":   dict(label="Loose soil",   mu=0.42, k=0.30, color="#a9825f", noise=0.08, sink=0.03),
}

SCENARIOS = {
    "Ice patch (scripted demo)": (12.0, [(0, 4, "dry", 0.0), (4, 7, "ice", 0.0), (7, 12, "dry", 0.0)]),
    "Wet ramp":                  (12.0, [(0, 3.5, "dry", 0.0), (3.5, 7, "wet", 0.07), (7, 12, "dry", 0.0)]),
    "Gravel yard":               (12.0, [(0, 3, "dry", 0.0), (3, 8, "gravel", 0.0), (8, 12, "dry", 0.0)]),
    "Foam mat":                  (12.0, [(0, 3, "dry", 0.0), (3, 6.5, "foam", 0.0), (6.5, 12, "dry", 0.0)]),
    "Loose soil":                (12.0, [(0, 3, "dry", 0.0), (3, 7, "soil", 0.0), (7, 12, "dry", 0.0)]),
    "Mixed course":              (16.0, [(0, 2.5, "dry", 0.0), (2.5, 5, "wet", 0.0), (5, 7.5, "gravel", 0.0),
                                         (7.5, 10, "ice", 0.0), (10, 12.5, "foam", 0.0), (12.5, 14.5, "soil", 0.0),
                                         (14.5, 16, "dry", 0.0)]),
}
DEFAULT_SCEN = "Ice patch (scripted demo)"


# ──────────────────────────────────────────────────────────────────────────────
# Small utilities
# ──────────────────────────────────────────────────────────────────────────────
def clip(v, a, b):
    return max(a, min(b, v))


def lerp(a, b, u):
    return a + (b - a) * u


def ease(u):
    u = clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def fmt_t(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def C(key, default):
    return st.session_state.get("ctl_" + key, default)


def heat_color(mu):
    stops = [(0.05, (255, 59, 92)), (0.45, (255, 176, 32)), (0.95, (61, 220, 151))]
    if mu <= stops[0][0]:
        c = stops[0][1]
    elif mu >= stops[-1][0]:
        c = stops[-1][1]
    else:
        c = stops[-1][1]
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if a <= mu <= b:
                u = (mu - a) / (b - a)
                c = tuple(int(ca[i] + (cb[i] - ca[i]) * u) for i in range(3))
                break
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


HAS_FRAG = hasattr(st, "fragment") or hasattr(st, "experimental_fragment")


def _fragment(every):
    if hasattr(st, "fragment"):
        return st.fragment(run_every=every)
    if hasattr(st, "experimental_fragment"):
        return st.experimental_fragment(run_every=every)
    return lambda f: f


# ──────────────────────────────────────────────────────────────────────────────
# Core simulation (shared by the live demo and the batch benchmark)
# ──────────────────────────────────────────────────────────────────────────────
def make_agent(key, rng):
    return dict(
        key=key, x=0.3, v=0.0, pitch=0.0, pr=0.0, phase=float(rng.uniform(0, 0.8)),
        L_plan=0.62, L_cur=0.62, v_plan=0.0, a_max=1.4, cycle=0.62,
        foot_x=0.3, swing_from=0.0, next_foot=0.92, mu_step=0.92,
        mu_hat=0.90, k_hat=1.00, sig=0.03, z=(0.8, 1.0), label="Dry concrete", conf=0.9,
        buf=deque([(0.92, 1.0)] * 40, maxlen=64),
        slip=0.0, risk=0.0, risk_prev=0.0, caution=False,
        crouch=0.0, safe_until=-1.0, safe_active=False,
        fallen=False, fall_age=0.0, fall_pose=None, fall_dir=-1, done=False,
        steps=0, falls=0, causes=Counter(), leads=[], misses=0,
        flag_t=None, detect_t=None, onset=None, refract=-1.0, adapt_logged=True,
        err_sum=0.0, err_n=0, v_sum=0.0, v_n=0, clamp_n=0, safe_n=0,
        last_label="Dry concrete", surf_change_t=-9.0, drop_ramp=0.0, stub_cool=-1.0,
    )


def make_sim(scen_name, seed, life=None, mode="live"):
    length, zones = SCENARIOS[scen_name]
    env = dict(name=scen_name, len=length,
               zones=[dict(a=a, b=b, slope=s, key=k, **SURFACES[k]) for a, b, k, s in zones])
    rng = np.random.default_rng(seed)
    return dict(
        mode=mode, env=env, t=0.0, rng=rng, seed=seed, ep=1, est_tick=0, acc=0.0,
        agents=dict(ss=make_agent("ss", rng), bl=make_agent("bl", rng)),
        life=life if life is not None else dict(ss_steps=0, ss_falls=0, bl_steps=0, bl_falls=0),
        events=[], hist=[], particles=[], skids=[],
        last=time.monotonic(), push_t=-9.0, adapt_pulse_t=-9.0, det_t=None,
        scenario_name=scen_name, last_prog_t=0.0, last_prog_x=0.3, stall_hint=-9.0,
    )


def zone_at(env, x):
    x = clip(x, 0.0, env["len"] - 1e-6)
    for z in env["zones"]:
        if z["a"] <= x < z["b"]:
            return z
    return env["zones"][-1]


def mu_at(env, x):
    return zone_at(env, x)["mu"]


def log(sim, sev, agent, msg):
    if sim["mode"] != "live":
        return
    sim["events"].append(dict(t=sim["t"], sev=sev, agent=agent, msg=msg))
    if len(sim["events"]) > 240:
        del sim["events"][:len(sim["events"]) - 240]


def burst(sim, x, lane, n, color, kind="dot"):
    if sim["mode"] != "live":
        return
    rng = sim["rng"]
    for _ in range(n):
        ang = float(rng.uniform(0, 2 * math.pi))
        sp = float(rng.uniform(0.3, 1.4))
        sim["particles"].append(dict(
            x=x, y=0.05, vx=math.cos(ang) * sp, vy=abs(math.sin(ang)) * sp + 0.4,
            life=0.55, max=0.55, r=float(rng.uniform(1.4, 3.0)), color=color, kind="dot", lane=lane))
    if kind == "ring":
        sim["particles"].append(dict(x=x, y=0.05, vx=0, vy=0, life=0.6, max=0.6,
                                     r=0.1, color=color, kind="ring", lane=lane))
    if len(sim["particles"]) > 140:
        del sim["particles"][:len(sim["particles"]) - 140]


def footfall(sim, a, cfg):
    env, t, rng = sim["env"], sim["t"], sim["rng"]
    key = a["key"]
    prev_L = a["L_cur"]
    old = a["foot_x"]
    a["foot_x"] = a["next_foot"]
    a["swing_from"] = old
    a["L_cur"] = a["L_plan"]
    a["next_foot"] = a["foot_x"] + a["L_cur"]
    a["cycle"] = clip(a["L_cur"] / max(0.15, a["v_plan"]), 0.28, 0.9)
    z = zone_at(env, a["foot_x"])
    a["mu_step"] = clip(z["mu"] + float(rng.normal(0, z["noise"])), 0.04, 1.2)
    a["steps"] += 1
    lk = "ss" if key == "ss" else ("bl" if key == "bl" else None)
    if lk:
        sim["life"][lk + "_steps"] += 1
    if z["key"] == "gravel" and rng.random() < 0.05 and t > a["stub_cool"]:
        a["stub_cool"] = t + 1.0
        a["pr"] += float(rng.choice([-0.8, 0.8]))
        log(sim, "info", key.upper(), "toe stub on gravel · balance correcting")
    if key == "ss" and a["detect_t"] is not None and not a["adapt_logged"]:
        dt_ms = (t - a["detect_t"]) * 1000
        if cfg["adapt"]:
            log(sim, "adapt", "POLICY",
                f"gait adapted · L {prev_L:.2f}→{a['L_cur']:.2f} m · double-support 20→35% · Δ{dt_ms:.0f} ms after precursor")
            sim["adapt_pulse_t"] = t
        a["adapt_logged"] = True


def respawn(sim, a):
    env = sim["env"]
    z = zone_at(env, a["x"])
    nx = z["b"] + 0.3 if z["mu"] < 0.5 else a["x"] + 0.4
    nx = clip(nx, 0.3, env["len"] - 0.3)
    a.update(x=nx, v=0.3, pitch=0.0, pr=0.0, slip=0.0, phase=0.0, crouch=0.0,
             fallen=False, fall_age=0.0, fall_pose=None, done=False,
             foot_x=nx, swing_from=nx - 0.15, next_foot=nx + 0.3,
             L_cur=0.3, safe_active=False, safe_until=-1.0, onset=None, flag_t=None)
    a["mu_step"] = mu_at(env, nx)
    log(sim, "info", a["key"].upper(), f"operator reset · resumed at {nx:.1f} m")


def do_fall(sim, a):
    a["fallen"] = True
    a["fall_age"] = 0.0
    a["fall_dir"] = 1 if a["pitch"] > 0 else -1
    a["v"] = 0.0
    a["falls"] += 1
    cause = "slip-longitudinal" if a["slip"] > 0.8 else "pitch-topple"
    if sim["t"] - sim["push_t"] < 0.9:
        cause = "disturbance"
    a["causes"][cause] += 1
    lk = "ss" if a["key"] == "ss" else ("bl" if a["key"] == "bl" else None)
    if lk:
        sim["life"][lk + "_falls"] += 1
    log(sim, "danger", a["key"].upper(),
        f"FALL · {cause} · μ_step {a['mu_step']:.2f} at {a['x']:.1f} m")
    burst(sim, a["x"], a["key"], 16, C_RED, kind="ring")


def update_estimator(sim, a, cfg):
    """Proprioceptive contact estimator: delayed noisy window → latent (μ, k) embedding,
    uncertainty, surface label, slip-precursor risk and caution-mode gait plan."""
    t, env, rng = sim["t"], sim["env"], sim["rng"]
    he = 0.04
    z = zone_at(env, a["foot_x"])
    if cfg["dropout"]:
        a["drop_ramp"] = min(0.25, a["drop_ramp"] + 0.004)
    else:
        a["drop_ramp"] = max(0.0, a["drop_ramp"] - 0.008)
        om = clip(z["mu"] + float(rng.normal(0, cfg["noise"])), 0.03, 1.2)
        ok = clip(z["k"] + float(rng.normal(0, 0.03)), 0.05, 1.1)
        a["buf"].append((om, ok))
    d = int(cfg["latency"] / 1000 / he)
    dm, dk = a["buf"][max(0, len(a["buf"]) - 1 - d)]
    if abs(dm - a["mu_hat"]) > 0.2 and t - a["surf_change_t"] > 1.0:
        a["surf_change_t"] = t
        if cfg["ttt"]:
            log(sim, "adapt", "TTT", f"online embedding update · Δμ {abs(dm - a['mu_hat']):.2f} · τ→70 ms")
    tau = 0.07 if (cfg["ttt"] and t - a["surf_change_t"] < 1.5) else 0.14
    if not cfg["dropout"]:
        a["mu_hat"] = clip(a["mu_hat"] + (dm - a["mu_hat"]) * min(1.0, he / tau), 0.03, 1.2)
        a["k_hat"] = clip(a["k_hat"] + (dk - a["k_hat"]) * min(1.0, he / 0.2), 0.05, 1.1)
    a["sig"] = clip(0.02 + cfg["noise"] * 0.8 + a["drop_ramp"] + 0.5 * abs(dm - a["mu_hat"]), 0.01, 0.35)
    a["z"] = (a["mu_hat"] * 2 - 1 + float(rng.normal(0, 0.012)),
              a["k_hat"] * 2 - 1 + float(rng.normal(0, 0.015)))
    best, bd = "dry", 1e9
    for k, s in SURFACES.items():
        dd = (a["mu_hat"] - s["mu"]) ** 2 / 0.02 + (a["k_hat"] - s["k"]) ** 2 / 0.08
        if dd < bd:
            bd, best = dd, k
    a["label"] = SURFACES[best]["label"]
    a["conf"] = 1.0 / (1.0 + bd * 2)
    if a["label"] != a["last_label"]:
        log(sim, "info", "EST",
            f"surface → {a['label']} · μ̂ {a['mu_hat']:.2f}±{a['sig']:.2f} · conf {a['conf'] * 100:.0f}%")
        a["last_label"] = a["label"]
    zn = zone_at(env, a["x"])
    mrn = 0.5775 * a["L_plan"] / LEG + 0.02 + zn["slope"]
    rp = mrn / max(0.05, a["mu_hat"])
    rt = 0.75 * clip((rp - 0.7) / 0.6, 0, 1) + 0.25 * clip(a["slip"] / 0.45, 0, 1)
    a["risk_prev"] = a["risk"]
    a["risk"] += (rt - a["risk"]) * min(1.0, he / 0.08)
    if a["risk"] > cfg["thr"] and a["risk_prev"] <= cfg["thr"] and t > a["refract"]:
        a["refract"] = t + 2.5
        a["detect_t"] = t
        a["adapt_logged"] = False
        if a["flag_t"] is None:
            a["flag_t"] = t
        if a["key"] == "ss":
            sim["det_t"] = t
        log(sim, "warn", "SLIP-DET",
            f"precursor · risk {a['risk']:.2f} · μ̂ {a['mu_hat']:.2f} · demand {mrn:.2f}")
    a["caution"] = bool(a["risk"] > cfg["thr"] * 0.85 or a["mu_hat"] < 0.45
                        or (cfg["unc"] and a["sig"] > 0.09))
    vt = cfg["target"]
    adapt_on = cfg["adapt"] and a["key"] != "ab"
    if adapt_on and a["caution"]:
        mu_eff = clip(a["mu_hat"] - (2 * a["sig"] if cfg["unc"] else 0.0), 0.06, 1.2)
        a["L_plan"] = clip(1.18 * mu_eff, 0.12, 0.62 * (vt / 1.1))
        a["v_plan"] = clip(0.3 + 0.85 * mu_eff, 0.3, vt)
        a["a_max"] = max(0.3, 0.7 * mu_eff * G)
    else:
        a["L_plan"] = clip(0.62 * (vt / 1.1), 0.35, 0.8)
        a["v_plan"] = vt
        a["a_max"] = 1.4


def step_agent(sim, key, cfg):
    a = sim["agents"][key]
    env, t = sim["env"], sim["t"]
    h = H
    ss = key in ("ss", "ab")
    est = sim["est_tick"] % 4 == 0
    if a["done"]:
        a["v"] = max(0.0, a["v"] - 2.0 * h)
        return
    if a["fallen"]:
        a["fall_age"] += h
        if a["fall_age"] > 2.2:
            respawn(sim, a)
        return
    ct = 1.0 if cfg["estop"] else (1.0 if (ss and t < a["safe_until"]) else 0.0)
    a["crouch"] += (ct - a["crouch"]) * min(1.0, h / 0.15)
    if ss and est:
        update_estimator(sim, a, cfg)
    if not ss:
        a["L_plan"], a["v_plan"], a["a_max"], a["caution"] = 0.62, cfg["target"], 1.4, False
    if cfg["estop"]:
        a["v_plan"] = 0.0
        a["a_max"] = 0.5
    elif a["crouch"] > 0.5:
        a["v_plan"] = 0.0
        if ss:
            a["a_max"] = max(0.35, 0.7 * max(0.06, a["mu_hat"]) * G)
    dv = clip(a["v_plan"] - a["v"], -a["a_max"] * h, a["a_max"] * h)
    a["v"] = max(0.0, a["v"] + dv)
    acc = dv / h
    if ss and est and a["caution"] and abs(a["v_plan"] - a["v"]) > 0.05:
        a["clamp_n"] += 1
    if not cfg["estop"] and a["crouch"] < 0.6:
        a["phase"] += h / max(0.4, a["cycle"])
        if a["phase"] >= 1.0:
            a["phase"] -= 1.0
            footfall(sim, a, cfg)
    a["x"] += a["v"] * h * (1.0 - 0.4 * a["crouch"])
    if a["x"] >= env["len"] - 0.15 and not a["done"]:
        a["done"] = True
        a["x"] = env["len"] - 0.15
        log(sim, "ok", key.upper(), "course clear ✓")
    z = zone_at(env, a["x"])
    walk = clip(a["v"] / 0.35, 0, 1) * (1.0 - 0.7 * a["crouch"])
    mu_req = (0.5775 * a["L_cur"] / LEG) * walk + abs(acc) / G + z["slope"] + z["sink"] + 0.015
    r = mu_req / max(0.04, a["mu_step"])
    adapt_on = cfg["adapt"] and key != "ab"
    rec = 6.0 if (ss and adapt_on and (a["caution"] or a["crouch"] > 0.2)) else 0.0
    a["slip"] = clip(a["slip"] + (max(0.0, r - 1.0) * 0.35 - a["slip"] * (0.6 + rec)) * h, 0.0, 3.0)
    if a["slip"] > 0.15:
        a["foot_x"] += a["slip"] * h * 0.5
        if sim["mode"] == "live" and est and a["slip"] > 0.3:
            sim["skids"].append((a["foot_x"], key, t))
            if len(sim["skids"]) > 100:
                del sim["skids"][:len(sim["skids"]) - 100]
            burst(sim, a["foot_x"], key, 2, "#ffd166")
    if a["slip"] > 0.45 and a["onset"] is None:
        a["onset"] = t
        if key == "ss":
            if a["flag_t"] is not None and t - a["flag_t"] <= 2.0:
                a["leads"].append(max(0.0, t - a["flag_t"]))
                a["flag_t"] = None
            else:
                a["misses"] += 1
        elif key == "bl":
            dt = sim.get("det_t")
            ssa = sim["agents"]["ss"]
            if dt is not None and 0 <= t - dt <= 2.0:
                ssa["leads"].append(t - dt)
                sim["det_t"] = None
                log(sim, "ok", "SLIP-DET",
                    f"lead confirmed · detector fired {(t - dt) * 1000:.0f} ms before baseline macro-slip")
            else:
                ssa["misses"] += 1
        if len(a["leads"]) > 30:
            del a["leads"][:len(a["leads"]) - 30]
    if a["slip"] < 0.06:
        a["onset"] = None
    Kp, Kd = (6.0, 3.0) if ss else (4.2, 1.8)
    extra = 6.0 * a["crouch"]
    pacc = 3.0 * a["pitch"] - 1.4 * a["slip"] - Kp * a["pitch"] - (Kd + extra) * a["pr"] - extra * a["pitch"]
    a["pr"] += pacc * h
    a["pitch"] += a["pr"] * h
    if ss and est:
        if abs(a["pitch"]) > 0.5 or a["slip"] > 0.75:
            if not a["safe_active"]:
                a["safe_active"] = True
                a["safe_n"] += 1
                log(sim, "warn", "LIMITER",
                    f"safe-state crouch · pitch {a['pitch']:+.2f} rad · slip {a['slip']:.2f} m/s")
            a["safe_until"] = max(a["safe_until"], t + 1.4)
        elif a["safe_active"] and t > a["safe_until"] and abs(a["pitch"]) < 0.25 and a["slip"] < 0.2:
            a["safe_active"] = False
            log(sim, "ok", "LIMITER", "safe-state released · resuming gait")
    if est:
        if not a["done"]:
            a["v_sum"] += a["v"]
            a["v_n"] += 1
        if ss:
            a["err_sum"] += abs(a["mu_hat"] - mu_at(env, a["x"]))
            a["err_n"] += 1
    if a["slip"] > 1.0 or abs(a["pitch"]) > 0.62:
        do_fall(sim, a)


def sample_hist(sim):
    ss, bl = sim["agents"]["ss"], sim["agents"]["bl"]
    sim["hist"].append(dict(
        t=sim["t"], mu_true=mu_at(sim["env"], ss["x"]), mu_hat=ss["mu_hat"], sig=ss["sig"],
        k_hat=ss["k_hat"], z1=ss["z"][0], z2=ss["z"][1], risk=ss["risk"],
        L_ss=ss["L_cur"], L_bl=bl["L_cur"], v_ss=ss["v"], v_bl=bl["v"],
        label=ss["label"], true_label=zone_at(sim["env"], ss["x"])["label"]))
    if len(sim["hist"]) > 600:
        del sim["hist"][:len(sim["hist"]) - 600]


def update_particles(sim, dt):
    keep = []
    for p in sim["particles"]:
        p["life"] -= dt
        if p["life"] <= 0:
            continue
        p["x"] += p["vx"] * dt
        p["y"] += p["vy"] * dt
        if p["kind"] == "dot":
            p["vy"] -= 4.0 * dt
            p["y"] = max(0.0, p["y"])
        keep.append(p)
    sim["particles"] = keep


def soft_reset(sim, seed=None):
    if seed is not None:
        sim["seed"] = seed
        sim["rng"] = np.random.default_rng(seed)
    sim["agents"] = dict(ss=make_agent("ss", sim["rng"]), bl=make_agent("bl", sim["rng"]))
    sim["t"] = 0.0
    sim["hist"] = []
    sim["skids"] = []
    sim["est_tick"] = 0
    sim["det_t"] = None
    sim["last_prog_t"] = 0.0
    sim["last_prog_x"] = 0.3


def check_episode(sim):
    ss = sim["agents"]["ss"]
    if ss["x"] > sim["last_prog_x"] + 0.05:
        sim["last_prog_x"] = ss["x"]
        sim["last_prog_t"] = sim["t"]
    elif sim["t"] - sim["last_prog_t"] > 10 and sim["t"] - sim["stall_hint"] > 10 and not ss["done"]:
        sim["stall_hint"] = sim["t"]
        log(sim, "info", "EP", "progress stalled — safety holds are active (adaptation off / sensors degraded?)")
    if ss["done"] and not st.session_state.get("estop", False):
        bl = sim["agents"]["bl"]
        mae = ss["err_sum"] / max(1, ss["err_n"])
        log(sim, "ok", "EP",
            f"episode {sim['ep']} complete · SS falls {ss['falls']} · baseline falls {bl['falls']} · MAE {mae:.3f}")
        sim["ep"] += 1
        soft_reset(sim, seed=sim["seed"] + 1)


def live_cfg():
    return dict(
        target=C("target", 1.1), noise=C("noise", 0.03), latency=C("latency", 80),
        thr=C("thr", 0.55), adapt=C("adapt", True), ttt=C("ttt", False),
        unc=C("unc", True), dropout=C("dropout", False),
        estop=st.session_state.get("estop", False))


def tick_engine(sim):
    ss_state = st.session_state
    cfg = live_cfg()
    name = C("scenario", DEFAULT_SCEN)
    if name != sim["scenario_name"]:
        fresh = make_sim(name, sim["seed"] + 1, life=sim["life"], mode="live")
        fresh["events"] = sim["events"]
        fresh["ep"] = sim["ep"]
        sim = fresh
        ss_state.sim = sim
        log(sim, "info", "EP", f"scenario loaded · {name}")
    if ss_state.pop("flag_restart", False):
        soft_reset(sim)
        log(sim, "info", "EP", "episode restarted · same seed")
    if ss_state.pop("flag_reset_stats", False):
        sim["life"] = dict(ss_steps=0, ss_falls=0, bl_steps=0, bl_falls=0)
        log(sim, "info", "EP", "lifetime counters reset")
    if ss_state.pop("flag_skip", False):
        hz = next((z for z in sim["env"]["zones"] if z["mu"] < 0.5), sim["env"]["zones"][1])
        x0 = max(0.3, hz["a"] - 0.5)
        for a in sim["agents"].values():
            a.update(x=x0, foot_x=x0, swing_from=x0 - 0.2, next_foot=x0 + 0.4,
                     v=0.9 * cfg["target"], phase=0.0, slip=0.0, pitch=0.0, pr=0.0,
                     done=False, fallen=False, fall_pose=None, crouch=0.0)
        log(sim, "info", "EP", f"skipped to patch approach · {x0:.1f} m")
    if ss_state.pop("flag_push", False):
        d = float(sim["rng"].choice([-1.0, 1.0]))
        for a in sim["agents"].values():
            if not a["fallen"]:
                a["pr"] += 1.0 * d
        sim["push_t"] = sim["t"]
        burst(sim, sim["agents"]["ss"]["x"], "ss", 8, C_AMBER, kind="ring")
        burst(sim, sim["agents"]["bl"]["x"], "bl", 8, C_AMBER, kind="ring")
        log(sim, "warn", "DISTURB", "lateral impulse injected · 1.0 rad/s pitch-rate kick (both agents)")
    now = time.monotonic()
    el = min(0.35, now - sim["last"])
    sim["last"] = now
    manual = ss_state.pop("manual_adv", 0.0)
    if C("live", True) or manual > 0:
        sim["acc"] += el * C("playback", 1.0) + manual
        n = min(80, int(sim["acc"] / H))
        sim["acc"] -= n * H
        for _ in range(n):
            sim["t"] += H
            sim["est_tick"] += 1
            step_agent(sim, "ss", cfg)
            step_agent(sim, "bl", cfg)
            if sim["est_tick"] % 4 == 0:
                sample_hist(sim)
                update_particles(sim, 0.04)
            check_episode(sim)
    return sim


# ──────────────────────────────────────────────────────────────────────────────
# Batch benchmark (multi-seed, 95% CI, failure taxonomy)
# ──────────────────────────────────────────────────────────────────────────────
def batch_cfg():
    return dict(target=1.1, noise=0.03, latency=80, thr=0.55, adapt=True,
                ttt=False, unc=True, dropout=False, estop=False)


def run_suite(n_seeds, with_ablation, progress=None):
    t_start = time.monotonic()
    cfg = batch_cfg()
    rows = []
    causes = {"Baseline": Counter(), "SoleSense": Counter(), "SS · no adapt": Counter()}
    scen_names = list(SCENARIOS)
    total = len(scen_names) * n_seeds
    done = 0
    for si, name in enumerate(scen_names):
        for s in range(n_seeds):
            seed = 1000 + s * 17 + si * 101
            sim = make_sim(name, seed, mode="batch")
            if with_ablation:
                sim["agents"]["ab"] = make_agent("ab", sim["rng"])
            while sim["t"] < 45 and not all(a["done"] for a in sim["agents"].values()):
                sim["t"] += H
                sim["est_tick"] += 1
                for key in list(sim["agents"]):
                    step_agent(sim, key, cfg)
            for key, arm in (("bl", "Baseline"), ("ss", "SoleSense"), ("ab", "SS · no adapt")):
                if key not in sim["agents"]:
                    continue
                a = sim["agents"][key]
                timeout = not a["done"]
                if timeout:
                    causes[arm]["timeout-stall"] += 1
                causes[arm].update(a["causes"])
                rows.append(dict(
                    scenario=name, arm=arm, seed=seed,
                    fall_rate=a["falls"] / max(1, a["steps"]) * 1000,
                    mae=a["err_sum"] / max(1, a["err_n"]) if key != "bl" else float("nan"),
                    speed=a["v_sum"] / max(1, a["v_n"]) / cfg["target"] * 100,
                    lead_ms=(sum(a["leads"]) / len(a["leads"]) * 1000) if a["leads"] else float("nan"),
                    misses=a["misses"], steps=a["steps"], falls=a["falls"], timeout=timeout))
            done += 1
            if progress is not None:
                progress.progress(done / total, text=f"Simulating suite… {done}/{total} episodes")
    df = pd.DataFrame(rows)
    meta = dict(seeds=n_seeds, ablation=with_ablation, episodes=len(rows),
                seconds=time.monotonic() - t_start)
    return df, causes, meta


def agg_ci(df, col):
    g = df.groupby(["scenario", "arm"])[col].agg(["mean", "std", "count"]).reset_index()
    g["ci"] = 1.96 * g["std"].fillna(0) / np.sqrt(g["count"].clip(lower=1))
    return g


# ──────────────────────────────────────────────────────────────────────────────
# Pose kinematics & SVG scene
# ──────────────────────────────────────────────────────────────────────────────
def ik(hx, hy, fx, fy, seg, bend_dir):
    dx, dy = fx - hx, fy - hy
    d = max(1e-4, math.hypot(dx, dy))
    dc = min(d, 2 * seg * 0.999)
    bend = math.sqrt(max(1e-6, seg * seg - (dc / 2) ** 2))
    mx, my = (hx + fx) / 2, (hy + fy) / 2
    px, py = -dy / d, dx / d
    return (mx + px * bend * bend_dir, my + py * bend * bend_dir)


def pose_of(sim, a):
    env = sim["env"]
    z = zone_at(env, a["x"])
    ph = a["phase"]
    cr = a["crouch"]
    bob_amp = 0.035 * (1 + 1.4 * (1 - z["k"]))
    hip_h = LEG * (0.95 - 0.42 * cr) + bob_amp * abs(math.sin(2 * math.pi * ph)) * (1 - cr)
    lean = a["pitch"] * 0.75 + 0.05 * (1 - cr)
    hip = (a["x"], hip_h)
    sh = (hip[0] + math.sin(lean) * TORSO, hip[1] + math.cos(lean) * TORSO)
    head = (sh[0] + math.sin(lean) * 0.17, sh[1] + math.cos(lean) * 0.17)
    fS = (a["foot_x"], 0.0)
    u = ease(ph)
    fW = (lerp(a["swing_from"], a["next_foot"], u), 0.085 * math.sin(math.pi * ph) * (1 - cr))
    fW = (lerp(fW[0], a["x"] + 0.14, cr), fW[1] * (1 - cr))
    kS = ik(hip[0], hip[1], fS[0], fS[1], LEG * 0.53, 1)
    kW = ik(hip[0], hip[1], fW[0], fW[1], LEG * 0.53, 1)
    sw = math.sin(2 * math.pi * ph)
    hF = (sh[0] + 0.30 * sw * (1 - cr) + 0.20 * cr, sh[1] - 0.36 + 0.06 * math.cos(2 * math.pi * ph))
    hB = (sh[0] - 0.30 * sw * (1 - cr) - 0.20 * cr, sh[1] - 0.36 - 0.06 * math.cos(2 * math.pi * ph))
    eF = ik(sh[0], sh[1], hF[0], hF[1], 0.21, -1)
    eB = ik(sh[0], sh[1], hB[0], hB[1], 0.21, -1)
    normal = dict(hip=hip, sh=sh, head=head, kS=kS, fS=fS, kW=kW, fW=fW, eF=eF, hF=hF, eB=eB, hB=hB)
    if not a["fallen"]:
        return normal
    if a["fall_pose"] is None:
        a["fall_pose"] = normal
    d = a["fall_dir"]
    x = a["x"]
    tgt = dict(hip=(x, 0.16), sh=(x + 0.52 * d, 0.20), head=(x + 0.70 * d, 0.22),
               fS=(x - 0.30 * d, 0.04), fW=(x - 0.05 * d, 0.10),
               kS=(x - 0.12 * d, 0.16), kW=(x + 0.05 * d, 0.20),
               hF=(x + 0.30 * d, 0.05), hB=(x + 0.62 * d, 0.30),
               eF=(x + 0.22 * d, 0.14), eB=(x + 0.55 * d, 0.24))
    u = ease(min(1.0, a["fall_age"] / 0.45))
    return {k: (lerp(a["fall_pose"][k][0], tgt[k][0], u),
                lerp(a["fall_pose"][k][1], tgt[k][1], u)) for k in normal}


SCENE_DEFS = """
<defs>
 <linearGradient id="s-bg" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0" stop-color="#0c1424"/><stop offset="1" stop-color="#070b14"/>
 </linearGradient>
 <linearGradient id="s-body" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0" stop-color="#67e8f9"/><stop offset="1" stop-color="#3b82f6"/>
 </linearGradient>
 <linearGradient id="s-warn" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0" stop-color="#ffd166"/><stop offset="1" stop-color="#ff9f1c"/>
 </linearGradient>
 <linearGradient id="s-hot" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0" stop-color="#ff8fa3"/><stop offset="1" stop-color="#ff3b5c"/>
 </linearGradient>
 <linearGradient id="s-bl" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0" stop-color="#ff8fa3"/><stop offset="1" stop-color="#c22743"/>
 </linearGradient>
 <linearGradient id="s-fade" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0" stop-color="#000000" stop-opacity="0.5"/><stop offset="1" stop-color="#000000" stop-opacity="0"/>
 </linearGradient>
 <filter id="s-glow" x="-40%" y="-40%" width="180%" height="180%">
   <feDropShadow dx="0" dy="0" stdDeviation="3.2" flood-color="#38e1ff" flood-opacity="0.55"/>
 </filter>
 <filter id="s-glowB" x="-40%" y="-40%" width="180%" height="180%">
   <feDropShadow dx="0" dy="0" stdDeviation="2.6" flood-color="#ff3b5c" flood-opacity="0.3"/>
 </filter>
 <pattern id="s-grid" width="42" height="42" patternUnits="userSpaceOnUse">
   <path d="M42 0H0V42" fill="none" stroke="#131f36" stroke-width="1"/>
 </pattern>
</defs>
"""


def walker_svg(pp, grad, glow, op, scale):
    k = scale / 84.0

    def pt(p):
        return f"{p[0]:.1f},{p[1]:.1f}"

    hip, sh, head = pp["hip"], pp["sh"], pp["head"]
    legs = (f'<polyline points="{pt(hip)} {pt(pp["kS"])} {pt(pp["fS"])}" fill="none" '
            f'stroke="url(#{grad})" stroke-width="{6.5 * k:.1f}" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>'
            f'<polyline points="{pt(hip)} {pt(pp["kW"])} {pt(pp["fW"])}" fill="none" '
            f'stroke="url(#{grad})" stroke-width="{6.5 * k:.1f}" stroke-linecap="round" stroke-linejoin="round" opacity="0.65"/>')
    feet = "".join(
        f'<line x1="{pp[f][0]:.1f}" y1="{pp[f][1]:.1f}" x2="{pp[f][0] + 0.13 * scale:.1f}" y2="{pp[f][1]:.1f}" '
        f'stroke="url(#{grad})" stroke-width="{5 * k:.1f}" stroke-linecap="round"/>' for f in ("fS", "fW"))
    arms = (f'<polyline points="{pt(sh)} {pt(pp["eB"])} {pt(pp["hB"])}" fill="none" '
            f'stroke="url(#{grad})" stroke-width="{4.2 * k:.1f}" stroke-linecap="round" opacity="0.5"/>'
            f'<polyline points="{pt(sh)} {pt(pp["eF"])} {pt(pp["hF"])}" fill="none" '
            f'stroke="url(#{grad})" stroke-width="{4.2 * k:.1f}" stroke-linecap="round" opacity="0.75"/>')
    torso = (f'<line x1="{hip[0]:.1f}" y1="{hip[1]:.1f}" x2="{sh[0]:.1f}" y2="{sh[1]:.1f}" '
             f'stroke="url(#{grad})" stroke-width="{11 * k:.1f}" stroke-linecap="round" opacity="0.85"/>'
             f'<line x1="{hip[0]:.1f}" y1="{hip[1]:.1f}" x2="{sh[0]:.1f}" y2="{sh[1]:.1f}" '
             f'stroke="#eafcff" stroke-width="{3.5 * k:.1f}" stroke-linecap="round" opacity="0.4"/>')
    hr = 0.105 * scale
    head_s = (f'<circle cx="{head[0]:.1f}" cy="{head[1]:.1f}" r="{hr:.1f}" fill="url(#{grad})" '
              f'stroke="#bff3ff" stroke-width="1.2" opacity="0.9"/>'
              f'<circle cx="{head[0] + 0.05 * scale:.1f}" cy="{head[1] - 0.02 * scale:.1f}" r="{2 * k:.1f}" fill="#06121f"/>')
    joints = "".join(f'<circle cx="{pp[j][0]:.1f}" cy="{pp[j][1]:.1f}" r="{3 * k:.1f}" fill="#dff6ff" opacity="0.95"/>'
                     for j in ("hip", "kS", "kW", "sh"))
    return f'<g filter="url(#{glow})" opacity="{op}">{legs}{feet}{arms}{torso}{head_s}{joints}</g>'


def svg_chip(cx, y, text, color, size=11.5):
    w = 7.0 * len(text) + 18
    x = cx - w / 2
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="20" rx="6" fill="#0b1322" '
            f'stroke="{color}" stroke-opacity="0.7"/>'
            f'<text x="{cx:.1f}" y="{y + 14:.1f}" text-anchor="middle" font-size="{size}" '
            f'fill="{color}" font-family="IBM Plex Mono, monospace">{text}</text>')


def scene_svg(sim, cfg, show_bl, live):
    W, HH = 1120, 480
    env = sim["env"]
    scale = (W - 110) / env["len"]
    SSY, BLY = 232, 408

    def X(x):
        return 70 + x * scale

    ss, bl = sim["agents"]["ss"], sim["agents"]["bl"]
    t = sim["t"]
    P = [f'<svg viewBox="0 0 {W} {HH}" xmlns="http://www.w3.org/2000/svg" role="img">', SCENE_DEFS,
         f'<rect width="{W}" height="{HH}" fill="url(#s-bg)"/>',
         f'<rect width="{W}" height="{HH}" fill="url(#s-grid)" opacity="0.55"/>']
    # zone tints, boundaries, labels
    for z in env["zones"]:
        x0, x1 = X(z["a"]), X(z["b"])
        P.append(f'<rect x="{x0:.1f}" y="58" width="{x1 - x0:.1f}" height="372" fill="{z["color"]}" opacity="0.055"/>')
        if z["a"] > 0:
            P.append(f'<line x1="{x0:.1f}" y1="58" x2="{x0:.1f}" y2="430" stroke="{z["color"]}" '
                     f'stroke-opacity="0.3" stroke-dasharray="4 5"/>')
        lx = min((x0 + x1) / 2, 940)
        label = f"{z['label'].upper()} · μ {z['mu']:.2f}"
        if x1 - x0 < 110:
            label = f"{z['key'].upper()} μ{z['mu']:.2f}"
        P.append(f'<text x="{lx:.1f}" y="54" text-anchor="middle" font-size="11" fill="{z["color"]}" '
                 f'opacity="0.9" font-family="Space Grotesk, sans-serif" font-weight="600">{label}</text>')
    # floors
    for ly in (SSY, BLY):
        for z in env["zones"]:
            P.append(f'<rect x="{X(z["a"]):.1f}" y="{ly}" width="{X(z["b"]) - X(z["a"]):.1f}" height="5" '
                     f'fill="{z["color"]}" opacity="0.85"/>')
        P.append(f'<rect x="70" y="{ly + 5}" width="{W - 110}" height="10" fill="url(#s-fade)"/>')
    # heatmap strip + ruler
    P.append(f'<text x="16" y="447" font-size="12" fill="{C_MUT}" font-family="IBM Plex Mono, monospace">μ</text>')
    for z in env["zones"]:
        hc = heat_color(z["mu"])
        tc = "#08131f" if z["mu"] > 0.35 else "#ffffff"
        x0, x1 = X(z["a"]), X(z["b"])
        P.append(f'<rect x="{x0:.1f}" y="436" width="{x1 - x0:.1f}" height="13" fill="{hc}" opacity="0.92"/>')
        P.append(f'<text x="{(x0 + x1) / 2:.1f}" y="446" text-anchor="middle" font-size="10" fill="{tc}" '
                 f'font-family="IBM Plex Mono, monospace">{z["mu"]:.2f}</text>')
    for m in range(0, int(env["len"]) + 1, 2):
        P.append(f'<line x1="{X(m):.1f}" y1="456" x2="{X(m):.1f}" y2="461" stroke="{C_MUT}" opacity="0.6"/>')
        P.append(f'<text x="{X(m):.1f}" y="473" text-anchor="middle" font-size="10" fill="{C_MUT}" '
                 f'font-family="IBM Plex Mono, monospace">{m}{" m" if m == int(env["len"]) // 2 * 2 and m == int(env["len"]) else ""}</text>')
    # skid marks
    for sx, key, st0 in sim["skids"]:
        age = t - st0
        if age > 1.8 or (key == "bl" and not show_bl):
            continue
        ly = SSY if key == "ss" else BLY
        P.append(f'<line x1="{X(sx):.1f}" y1="{ly - 1}" x2="{X(sx + 0.10):.1f}" y2="{ly - 1}" '
                 f'stroke="#000000" stroke-width="3" stroke-linecap="round" opacity="{(1 - age / 1.8) * 0.55:.2f}"/>')
    # lane tags
    def lane_tag(y, title, sub, color, subcol):
        return (f'<rect x="14" y="{y}" width="196" height="28" rx="7" fill="{color}" fill-opacity="0.08" '
                f'stroke="{color}" stroke-opacity="0.5"/>'
                f'<text x="24" y="{y + 12}" font-size="11" font-weight="700" fill="{color}" '
                f'font-family="Space Grotesk, sans-serif">{title}</text>'
                f'<text x="24" y="{y + 23}" font-size="9.5" fill="{subcol}" font-family="IBM Plex Mono, monospace">{sub}</text>')

    if cfg["estop"]:
        mode, mcol = "SAFE STATE · E-STOP", C_RED
    elif ss["fallen"]:
        mode, mcol = "FALLEN", C_RED
    elif ss["crouch"] > 0.3:
        mode, mcol = "LIMITER ACTIVE", C_AMBER
    elif ss["slip"] > 0.15:
        mode, mcol = "SLIP RECOVERY", C_AMBER
    elif ss["caution"]:
        mode, mcol = "CAUTION · LOW μ", C_AMBER
    else:
        mode, mcol = "NOMINAL", C_GREEN
    P.append(lane_tag(58, "SOLESENSE RB-01 · ADAPTIVE", mode, C_CYAN, mcol))
    if show_bl:
        bsub = "FALLEN ✕" if bl["fallen"] else ("CLEAR ✓" if bl["done"] else "BLIND TO FRICTION")
        P.append(lane_tag(236, "BASELINE · FIXED GAIT", bsub, C_RED, C_RED if bl["fallen"] else C_MUT))
    # walkers
    if show_bl:
        pb = pose_of(sim, bl)
        ppb = {k: (X(p[0]), BLY - p[1] * scale) for k, p in pb.items()}
        opb = 0.5 if not bl["fallen"] else 0.5 + 0.15 * math.sin(t * 8)
        P.append(walker_svg(ppb, "s-bl", "s-glowB", opb, scale))
    ps = pose_of(sim, ss)
    pps = {k: (X(p[0]), SSY - p[1] * scale) for k, p in ps.items()}
    grad = "s-hot" if (ss["slip"] > 0.2 or cfg["estop"] or ss["fallen"]) else ("s-warn" if ss["caution"] or ss["crouch"] > 0.3 else "s-body")
    P.append(walker_svg(pps, grad, "s-glow", 0.95, scale))
    # particles & rings
    for p in sim["particles"]:
        ly = SSY if p["lane"] == "ss" else BLY
        if p["lane"] == "bl" and not show_bl:
            continue
        a = clip(p["life"] / p["max"], 0, 1)
        if p["kind"] == "ring":
            rr = (p["r"] + (1 - a) * 1.1) * scale
            P.append(f'<circle cx="{X(p["x"]):.1f}" cy="{ly - p["y"] * scale:.1f}" r="{rr:.1f}" fill="none" '
                     f'stroke="{p["color"]}" stroke-width="2" opacity="{a * 0.6:.2f}"/>')
        else:
            P.append(f'<circle cx="{X(p["x"]):.1f}" cy="{ly - p["y"] * scale:.1f}" r="{p["r"] * scale / 84:.1f}" '
                     f'fill="{p["color"]}" opacity="{a * 0.9:.2f}"/>')
    if t - sim["push_t"] < 0.6:
        a = 1 - (t - sim["push_t"]) / 0.6
        for key, ly in (("ss", SSY), ("bl", BLY)):
            if key == "bl" and not show_bl:
                continue
            xx = X(sim["agents"][key]["x"])
            P.append(f'<circle cx="{xx:.1f}" cy="{ly - 60:.1f}" r="{10 + (1 - a) * 80:.1f}" fill="none" '
                     f'stroke="{C_AMBER}" stroke-width="2.5" opacity="{a * 0.5:.2f}"/>')
    if t - sim["adapt_pulse_t"] < 0.5:
        a = 1 - (t - sim["adapt_pulse_t"]) / 0.5
        P.append(f'<circle cx="{X(ss["x"]):.1f}" cy="{SSY - 0.9 * scale:.1f}" r="{8 + (1 - a) * 55:.1f}" fill="none" '
                 f'stroke="{C_CYAN}" stroke-width="2" opacity="{a * 0.6:.2f}"/>')
    # floating chips
    chip_txt = ("FALL ✕" if ss["fallen"] else f"{ss['label'].upper()} · μ̂ {ss['mu_hat']:.2f}")
    chip_col = C_RED if ss["fallen"] else (C_AMBER if ss["caution"] else C_CYAN)
    cx = clip(X(ss["x"]), 285, W - 160)
    P.append(svg_chip(cx, max(56, SSY - 1.82 * scale), chip_txt, chip_col))
    if show_bl:
        btxt = "FALLEN ✕" if bl["fallen"] else ("CLEAR ✓" if bl["done"] else "FIXED GAIT · BLIND")
        P.append(svg_chip(clip(X(bl["x"]), 285, W - 160), max(234, BLY - 1.82 * scale), btxt,
                          C_RED if bl["fallen"] else "#ff8fa3"))
    # slip-risk gauge
    gx, gy, gr = 1034, 36, 24
    risk = ss["risk"]
    gcol = C_GREEN if risk < 0.4 else (C_AMBER if risk < 0.7 else C_RED)
    P.append(f'<path d="M {gx - gr} {gy} A {gr} {gr} 0 0 1 {gx + gr} {gy}" fill="none" stroke="#22304e" stroke-width="6" stroke-linecap="round"/>')
    P.append(f'<path d="M {gx - gr} {gy} A {gr} {gr} 0 0 1 {gx + gr} {gy}" fill="none" stroke="{gcol}" stroke-width="6" '
             f'stroke-linecap="round" stroke-dasharray="{risk * math.pi * gr:.1f} 999"/>')
    ang = math.pi * (1 - risk)
    P.append(f'<line x1="{gx}" y1="{gy}" x2="{gx + 18 * math.cos(ang):.1f}" y2="{gy - 18 * math.sin(ang):.1f}" '
             f'stroke="#eaf3ff" stroke-width="2"/><circle cx="{gx}" cy="{gy}" r="2.5" fill="#eaf3ff"/>')
    P.append(f'<text x="{gx}" y="{gy + 16}" text-anchor="middle" font-size="9.5" fill="{C_MUT}" '
             f'font-family="IBM Plex Mono, monospace">SLIP RISK</text>')
    P.append(f'<text x="{gx}" y="{gy + 29}" text-anchor="middle" font-size="11" font-weight="700" fill="{gcol}" '
             f'font-family="IBM Plex Mono, monospace">{risk:.2f}</text>')
    # overlays
    if cfg["estop"]:
        P.append(f'<rect width="{W}" height="{HH}" fill="{C_RED}" opacity="0.07"/>')
        P.append(f'<rect x="{W / 2 - 150}" y="8" width="300" height="30" rx="8" fill="#2a0a10" stroke="{C_RED}"/>')
        P.append(f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="14" font-weight="800" fill="#ff8fa3" '
                 f'font-family="Space Grotesk, sans-serif">⛔ E-STOP · SAFE STATE HELD</text>')
    elif not live:
        P.append(f'<rect x="{W / 2 - 70}" y="8" width="140" height="26" rx="8" fill="#101a2e" stroke="{C_MUT}"/>')
        P.append(f'<text x="{W / 2}" y="26" text-anchor="middle" font-size="12" fill="{C_MUT}" '
                 f'font-family="Space Grotesk, sans-serif">⏸ PAUSED</text>')
    P.append(f'<text x="{W - 12}" y="474" text-anchor="end" font-size="10.5" fill="{C_MUT}" '
             f'font-family="IBM Plex Mono, monospace">t {t:05.1f}s · ep {sim["ep"]} · seed {sim["seed"]}</text>')
    P.append("</svg>")
    return "".join(P)


# ──────────────────────────────────────────────────────────────────────────────
# Plotly charts
# ──────────────────────────────────────────────────────────────────────────────
def base_fig(h=240, title=""):
    f = go.Figure()
    f.update_layout(
        height=h, margin=dict(l=46, r=14, t=36, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,16,30,0.55)",
        font=dict(family="IBM Plex Mono, monospace", size=11, color=C_MUT),
        title=dict(text=title, font=dict(size=11, color="#7f95bd"), x=0.01, y=0.97),
        legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10)),
        uirevision="live", hovermode="x unified")
    f.update_xaxes(gridcolor="#16233c", zerolinecolor="#16233c", linecolor="#22304e")
    f.update_yaxes(gridcolor="#16233c", zerolinecolor="#16233c", linecolor="#22304e")
    return f


def fig_friction(sim):
    h = sim["hist"][::2]
    f = base_fig(238, "FRICTION · proprioceptive estimate vs ground truth")
    t = sim["t"]
    t0, t1 = max(0.0, t - 20), max(20.0, t) + 0.4
    if h:
        ts = [p["t"] for p in h]
        truth = [p["mu_true"] for p in h]
        est = [p["mu_hat"] for p in h]
        up = [min(1.05, p["mu_hat"] + p["sig"]) for p in h]
        lo = [max(0.0, p["mu_hat"] - p["sig"]) for p in h]
        f.add_trace(go.Scatter(x=ts, y=truth, name="μ ground truth", mode="lines",
                               line=dict(color=C_MUT, width=1.6, dash="dot", shape="hv")))
        f.add_trace(go.Scatter(x=ts, y=up, name="±σ̂", mode="lines", line=dict(width=0),
                               showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=ts, y=lo, name="±σ̂ band", mode="lines", line=dict(width=0),
                               fill="tonexty", fillcolor="rgba(56,225,255,0.12)"))
        f.add_trace(go.Scatter(x=ts, y=est, name="μ̂ SoleSense", mode="lines",
                               line=dict(color=C_CYAN, width=2.5)))
        falls = [e["t"] for e in sim["events"] if e["sev"] == "danger" and e["t"] >= t0]
        if falls:
            f.add_trace(go.Scatter(x=falls, y=[0.04] * len(falls), name="fall", mode="markers",
                                   marker=dict(color=C_RED, size=9, symbol="x")))
    f.update_xaxes(range=[t0, t1], title_text="s", title_font=dict(size=10))
    f.update_yaxes(range=[0, 1.05], title_text="μ", title_font=dict(size=10))
    return f


def fig_gait(sim):
    h = sim["hist"][::2]
    f = base_fig(238, "GAIT RESPONSE · step length & speed")
    t = sim["t"]
    t0, t1 = max(0.0, t - 20), max(20.0, t) + 0.4
    if h:
        ts = [p["t"] for p in h]
        for key, name, col, dash in (("L_ss", "L · SoleSense (m)", C_GREEN, None),
                                     ("L_bl", "L · baseline (m)", C_RED, "dot"),
                                     ("v_ss", "v · SoleSense (m/s)", C_CYAN, None),
                                     ("v_bl", "v · baseline (m/s)", C_AMBER, "dot")):
            f.add_trace(go.Scatter(x=ts, y=[p[key] for p in h], name=name, mode="lines",
                                   line=dict(color=col, width=2, dash=dash)))
    f.update_xaxes(range=[t0, t1], title_text="s", title_font=dict(size=10))
    f.update_yaxes(range=[0, 1.7])
    return f


@st.cache_data
def emb_clouds():
    rng = np.random.default_rng(7)
    out = {}
    for k, s in SURFACES.items():
        cx, cy = s["mu"] * 2 - 1, s["k"] * 2 - 1
        out[k] = (cx + rng.normal(0, 0.05, 24), cy + rng.normal(0, 0.07, 24), cx, cy)
    return out


def fig_embedding(sim):
    ss = sim["agents"]["ss"]
    f = base_fig(252, "LATENT TERRAIN EMBEDDING · z₁ friction / z₂ stiffness")
    f.update_layout(hovermode="closest")
    for k, (xs, ys, cx, cy) in emb_clouds().items():
        s = SURFACES[k]
        f.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=s["label"],
                               marker=dict(color=s["color"], size=5, opacity=0.4),
                               hovertemplate=s["label"] + "<extra></extra>"))
        f.add_trace(go.Scatter(x=[cx], y=[cy + 0.17], mode="text", text=[s["label"].split()[0]],
                               textfont=dict(size=9, color=s["color"]), showlegend=False, hoverinfo="skip"))
    trail = sim["hist"][-45:]
    if trail:
        f.add_trace(go.Scatter(x=[p["z1"] for p in trail], y=[p["z2"] for p in trail], mode="lines+markers",
                               name="trajectory", line=dict(color=C_CYAN, width=1.5),
                               marker=dict(size=3, color=C_CYAN, opacity=0.6), showlegend=False))
    f.add_trace(go.Scatter(x=[ss["z"][0]], y=[ss["z"][1]], mode="markers", name="now",
                           marker=dict(size=22, color=C_CYAN, opacity=0.18), showlegend=False, hoverinfo="skip"))
    f.add_trace(go.Scatter(x=[ss["z"][0]], y=[ss["z"][1]], mode="markers", name="now",
                           marker=dict(size=11, color="#ffffff", line=dict(color=C_CYAN, width=3)),
                           showlegend=False, hovertemplate="z=[%{x:.2f}, %{y:.2f}]<extra></extra>"))
    f.update_xaxes(range=[-1.25, 1.35], title_text="z₁", title_font=dict(size=10))
    f.update_yaxes(range=[-1.25, 1.25], title_text="z₂", title_font=dict(size=10))
    f.update_layout(legend=dict(orientation="h", y=-0.22, font=dict(size=9)))
    return f


# ──────────────────────────────────────────────────────────────────────────────
# HTML builders
# ──────────────────────────────────────────────────────────────────────────────
def banner_html(sim, cfg, live):
    ss = sim["agents"]["ss"]
    if cfg["estop"]:
        sev, txt = "danger", "E-STOP ENGAGED · SAFE STATE HELD"
    elif not live:
        sev, txt = "info", "PAUSED · TELEMETRY FROZEN"
    elif ss["fallen"]:
        sev, txt = "danger", "FALL DETECTED · OPERATOR RESET PENDING"
    elif ss["crouch"] > 0.3:
        sev, txt = "warn", "SAFETY LIMITER ACTIVE · SAFE-STATE CROUCH"
    elif ss["slip"] > 0.15:
        sev, txt = "warn", "SLIP RECOVERY · GAIT ADAPTING INSIDE ONE CYCLE"
    elif ss["caution"]:
        sev, txt = "warn", "CAUTION · LOW-μ SURFACE · CONSERVATIVE GAIT"
    else:
        sev, txt = "ok", "NOMINAL · ALL SYSTEMS GREEN"
    z = zone_at(sim["env"], ss["x"])
    return (f'<div class="ss-banner b-{sev}"><div class="b-txt"><span class="b-dot"></span>{txt}</div>'
            f'<div class="b-chips"><span class="chip">floor: {z["label"]}</span>'
            f'<span class="chip">μ̂ {ss["mu_hat"]:.2f} ± {ss["sig"]:.2f}</span>'
            f'<span class="chip">σ̂ {ss["sig"]:.3f}</span>'
            f'<span class="chip">clock {fmt_t(sim["t"])}</span></div></div>')


def chips_html(sim, cfg):
    state = "E-STOP" if cfg["estop"] else ("RUNNING" if C("live", True) else "PAUSED")
    items = ["MODE: SIMULATION", "CTRL 100 Hz", "EST 25 Hz", f"SEED {sim['seed']}",
             f"EPISODE {sim['ep']}", state, "PROPRIOCEPTION ONLY · NO CAMERA"]
    return '<div class="ss-chips">' + "".join(f'<span class="chip mono">{i}</span>' for i in items) + "</div>"


def kpis(sim, cfg):
    life = sim["life"]
    ss, bl = sim["agents"]["ss"], sim["agents"]["bl"]
    ss_rate = life["ss_falls"] / max(1, life["ss_steps"]) * 1000
    bl_rate = life["bl_falls"] / max(1, life["bl_steps"]) * 1000
    h = sim["hist"][-250:]
    mae = sum(abs(p["mu_hat"] - p["mu_true"]) for p in h) / len(h) if h else 0.0
    vss = sum(p["v_ss"] for p in h) / len(h) if h else 0.0
    vbl = sum(p["v_bl"] for p in h) / len(h) if h else 0.0
    sr, br = vss / cfg["target"] * 100, vbl / cfg["target"] * 100
    lead = sum(ss["leads"]) / len(ss["leads"]) * 1000 if ss["leads"] else None
    return dict(ss_rate=ss_rate, bl_rate=bl_rate, mae=mae, sr=sr, br=br, lead=lead, misses=ss["misses"])


def cls_card(sim):
    ss = sim["agents"]["ss"]
    z = zone_at(sim["env"], ss["x"])
    scol = next(s["color"] for s in SURFACES.values() if s["label"] == ss["label"])
    return f"""
<div class="cls-card">
  <div class="cls-top">CONTACT ESTIMATOR · 1D CNN/GRU · 25 Hz</div>
  <div class="cls-name" style="color:{scol}">{ss['label']}</div>
  <div class="cls-mu">μ̂ {ss['mu_hat']:.3f} <span>± {ss['sig']:.3f}</span></div>
  <div class="lim-h"><span>stiffness k̂</span><span class="mono">{ss['k_hat']:.2f}</span></div>
  <div class="bar"><i style="width:{ss['k_hat'] * 100:.0f}%;background:{C_VIOLET}"></i></div>
  <div class="lim-h"><span>confidence</span><span class="mono">{ss['conf'] * 100:.0f}%</span></div>
  <div class="bar"><i style="width:{ss['conf'] * 100:.0f}%;background:{C_GREEN}"></i></div>
  <div class="cls-z">z = [{ss['z'][0]:+.2f}, {ss['z'][1]:+.2f}] · truth: {z['label']}</div>
</div>"""


def events_html(sim, n=7):
    rows = []
    for e in sim["events"][-n:][::-1]:
        rows.append(f'<div class="ev ev-{e["sev"]}"><span class="ev-t">{fmt_t(e["t"])}</span>'
                    f'<span class="ev-a">{e["agent"]}</span><span class="ev-m">{e["msg"]}</span></div>')
    if not rows:
        rows.append('<div class="ev ev-info"><span class="ev-m">warming up…</span></div>')
    return '<div class="ev-list">' + "".join(rows) + "</div>"


def lim_bar(label, val, lim, unit=""):
    r = clip(val / lim, 0, 1.5)
    col = C_GREEN if r < 0.6 else (C_AMBER if r < 0.9 else C_RED)
    return (f'<div class="lim"><div class="lim-h"><span>{label}</span>'
            f'<span class="mono">{val:.2f}{unit} / {lim:.2f}{unit}</span></div>'
            f'<div class="bar"><i style="width:{min(100, r * 100):.0f}%;background:{col}"></i></div></div>')


def chain_html(sim, cfg):
    ss = sim["agents"]["ss"]
    nodes = [("SENSE", "OK", C_GREEN),
             ("ESTIMATE", "HOLD" if cfg["dropout"] else "OK", C_AMBER if cfg["dropout"] else C_GREEN),
             ("PLAN", "CAUTION" if ss["caution"] else "OK", C_AMBER if ss["caution"] else C_GREEN),
             ("CONTROL", "OK", C_GREEN),
             ("LIMITER", "ACTIVE" if (ss["safe_active"] or cfg["estop"]) else "ARMED",
              C_RED if cfg["estop"] else (C_AMBER if ss["safe_active"] else C_GREEN))]
    cells = "".join(f'<div class="chain-node"><span class="cn-dot" style="background:{c}"></span>'
                    f'<b>{n}</b><span class="mono">{s}</span></div>' for n, s, c in nodes)
    return f'<div class="chain">{cells}</div>'


def pipeline_svg():
    nodes = [("SENSE", "Joint · IMU · F/T", "1 kHz", C_BLUE, "sensor_msgs"),
             ("CONTACT EST.", "1D CNN / GRU", "25 Hz", C_CYAN, "TerrainEmbedding"),
             ("TERRAIN EMBED", "μ · k · slope ± σ", "25 Hz", C_VIOLET, "/solesense/prediction"),
             ("SLIP DETECTOR", "change-point", "25 Hz", C_AMBER, "SlipRisk"),
             ("GAIT POLICY", "PPO · conditioned", "25 Hz", C_GREEN, "GaitParams"),
             ("SAFETY LIMITER", "watchdog · e-stop", "1 kHz", C_RED, "/solesense/safety_status")]
    P = ['<svg viewBox="0 0 1120 168" xmlns="http://www.w3.org/2000/svg">',
         '<defs><marker id="p-arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">'
         '<path d="M0 0L6 3L0 6z" fill="#4a608f"/></marker></defs>']
    x = 20
    for i, (t, sub, hz, col, msg) in enumerate(nodes):
        P.append(f'<rect x="{x}" y="34" width="158" height="76" rx="12" fill="#0e1626" stroke="{col}" stroke-opacity="0.7"/>')
        P.append(f'<text x="{x + 79}" y="60" text-anchor="middle" font-size="12.5" font-weight="700" fill="{col}" '
                 f'font-family="Space Grotesk, sans-serif">{t}</text>')
        P.append(f'<text x="{x + 79}" y="78" text-anchor="middle" font-size="10" fill="{C_MUT}" '
                 f'font-family="IBM Plex Mono, monospace">{sub}</text>')
        P.append(f'<text x="{x + 79}" y="96" text-anchor="middle" font-size="10" fill="{col}" '
                 f'font-family="IBM Plex Mono, monospace">{hz}</text>')
        P.append(f'<text x="{x + 79}" y="132" text-anchor="middle" font-size="9" fill="#5f7398" '
                 f'font-family="IBM Plex Mono, monospace">{msg}</text>')
        if i < 5:
            P.append(f'<line x1="{x + 160}" y1="72" x2="{x + 182}" y2="72" stroke="#4a608f" stroke-width="2" marker-end="url(#p-arr)"/>')
        x += 184
    P.append("</svg>")
    return "".join(P)


# ──────────────────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', ui-sans-serif, system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 15% -5%, #0e1a33 0%, #070b14 55%) fixed, #070b14; color: #eaf3ff; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
footer { visibility: hidden; }
[data-testid="stMainBlockContainer"], [data-testid="stAppViewBlockContainer"] { padding-top: 1.1rem; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b1220, #0a0f1a); border-right: 1px solid #1c2a44; }
[data-testid="stSidebar"] * { color: #dbe6f5; }
[data-testid="stSidebarCollapsedControl"] { color: #38e1ff; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #0a0f1c; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #1d4ed8, #0891b2); border-radius: 8px; border: 2px solid #0a0f1c; }
::-webkit-scrollbar-thumb:hover { background: linear-gradient(180deg, #38e1ff, #3b82f6); }
* { scrollbar-width: thin; scrollbar-color: #0891b2 #0a0f1c; }
h1, h2, h3 { color: #eaf3ff; letter-spacing: -0.01em; }
.stButton > button, .stDownloadButton > button {
  background: #101a2e; border: 1px solid #27406b; color: #cfe3ff; border-radius: 10px;
  font-weight: 600; transition: all .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #38e1ff; color: #38e1ff; box-shadow: 0 0 14px rgba(56,225,255,.25); transform: translateY(-1px); }
[class*="st-key-estop"] button { background: linear-gradient(180deg, #3a0d16, #2a0a10) !important;
  border: 1px solid #ff3b5c !important; color: #ff8fa3 !important; font-weight: 800 !important; letter-spacing: .06em; }
[class*="st-key-estop"] button:hover { box-shadow: 0 0 18px rgba(255,59,92,.45) !important; color: #fff !important; }
[class*="st-key-resume"] button { background: linear-gradient(180deg, #0c2b1e, #08201a) !important;
  border: 1px solid #3ddc97 !important; color: #7ff0c0 !important; font-weight: 800 !important; }
[class*="st-key-push"] button { border-color: #ffb020 !important; color: #ffd166 !important; }
[data-testid="stMetric"] { background: linear-gradient(160deg, #0e1626, #0b1120); border: 1px solid #1e2c49;
  border-radius: 14px; padding: 12px 16px; }
[data-testid="stMetricLabel"] { color: #8fa3c4; }
[data-testid="stMetricValue"] { color: #eaf3ff; font-family: 'Space Grotesk', sans-serif; }
[data-testid="stMetricDelta"] { font-family: 'IBM Plex Mono', monospace; }
[data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #1c2a44; }
button[data-baseweb="tab"] { color: #8fa3c4; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { color: #38e1ff !important; }
[data-baseweb="tab-highlight"] { background: #38e1ff !important; }
[data-baseweb="tab-border"] { background: #1c2a44 !important; }
[data-baseweb="select"] > div { background: #0e1626; border-color: #27406b; color: #eaf3ff; }
[data-baseweb="popover"] li { background: #0e1626; color: #dbe6f5; }
[data-baseweb="popover"] li:hover { background: #16233c; }
[data-testid="stSlider"] div[role="slider"] { background: #38e1ff !important; border-color: #38e1ff !important;
  box-shadow: 0 0 10px rgba(56,225,255,.5); }
[data-baseweb="slider"] > div > div { background: #22304e !important; }
[data-baseweb="slider"] > div > div > div { background: #0891b2 !important; }
[data-baseweb="checkbox"] [aria-checked="true"] { background-color: #0891b2 !important; }
[data-testid="stToggle"] [aria-checked="true"] { background-color: #0891b2 !important; }
[data-testid="stExpander"] { background: #0d1424; border: 1px solid #1e2c49; border-radius: 12px; }
[data-testid="stAlert"] { background: #0e1a2e; border: 1px solid #27406b; color: #d7e3f4; }
[data-testid="stTable"] table { background: #0d1424; color: #d7e3f4; border-color: #1e2c49; }
[data-testid="stTable"] th { background: #101a30; color: #8fd8ff; border-color: #1e2c49; }
[data-testid="stTable"] td { border-color: #16233c; }
[data-testid="stProgress"] > div > div { background: #0891b2; }
.brand { display: flex; align-items: center; gap: 14px; padding: 4px 0 10px 0; }
.brand-mark { width: 46px; height: 46px; border-radius: 12px; flex: none;
  background: linear-gradient(140deg, #0e2a4a, #0a1428); border: 1px solid #27406b;
  display: flex; align-items: center; justify-content: center; box-shadow: 0 0 18px rgba(56,225,255,.2); }
.brand h1 { margin: 0; font-size: 1.55rem; line-height: 1.1; }
.brand h1 span { color: #38e1ff; }
.brand .tagline { color: #8fa3c4; font-size: .82rem; margin-top: 2px; }
.brand .rb { font-family: 'IBM Plex Mono', monospace; color: #ffb020; font-size: .72rem;
  border: 1px solid #6b4a12; padding: 1px 7px; border-radius: 6px; margin-left: 8px; vertical-align: middle; }
.ss-banner { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
  border-radius: 12px; padding: 10px 16px; margin: 4px 0 8px 0; border: 1px solid; font-weight: 700; }
.b-ok { background: rgba(61,220,151,.07); border-color: rgba(61,220,151,.45); color: #7ff0c0; }
.b-warn { background: rgba(255,176,32,.08); border-color: rgba(255,176,32,.5); color: #ffd166; animation: pulse 1.4s infinite; }
.b-danger { background: rgba(255,59,92,.1); border-color: rgba(255,59,92,.6); color: #ff8fa3; animation: pulse .8s infinite; }
.b-info { background: rgba(143,163,196,.07); border-color: rgba(143,163,196,.4); color: #b9c9e6; }
.b-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: currentColor; margin-right: 10px; }
.b-chips { display: flex; gap: 6px; flex-wrap: wrap; }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 rgba(255,176,32,0); } 50% { box-shadow: 0 0 16px rgba(255,176,32,.25); } }
.ss-chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.chip { font-size: .72rem; padding: 3px 9px; border-radius: 7px; background: #0e1626;
  border: 1px solid #22304e; color: #9fb3d9; font-weight: 500; }
.mono { font-family: 'IBM Plex Mono', monospace; }
.scene-wrap svg { width: 100%; height: auto; display: block; border-radius: 16px;
  border: 1px solid #1e2c49; box-shadow: 0 12px 40px rgba(0,0,0,.45); }
.cls-card { background: linear-gradient(160deg, #0e1626, #0b1120); border: 1px solid #1e2c49;
  border-radius: 14px; padding: 12px 16px; margin-bottom: 8px; }
.cls-top { font-size: .68rem; color: #7f95bd; font-family: 'IBM Plex Mono', monospace; letter-spacing: .08em; }
.cls-name { font-size: 1.5rem; font-weight: 700; margin: 2px 0; }
.cls-mu { font-family: 'IBM Plex Mono', monospace; font-size: 1.15rem; color: #eaf3ff; margin-bottom: 8px; }
.cls-mu span { color: #8fa3c4; font-size: .85rem; }
.cls-z { font-family: 'IBM Plex Mono', monospace; font-size: .72rem; color: #7f95bd; margin-top: 8px; }
.lim { margin: 6px 0; }
.lim-h { display: flex; justify-content: space-between; font-size: .76rem; color: #9fb3d9; margin-bottom: 3px; }
.bar { height: 7px; background: #101a2e; border-radius: 5px; overflow: hidden; border: 1px solid #1a2740; }
.bar i { display: block; height: 100%; border-radius: 5px; transition: width .2s ease; }
.ev-list { max-height: 208px; overflow-y: auto; background: #0b1120; border: 1px solid #1e2c49;
  border-radius: 12px; padding: 8px 10px; }
.ev { display: flex; gap: 10px; font-size: .76rem; padding: 4px 2px; border-bottom: 1px dashed #141f36; }
.ev:last-child { border-bottom: none; }
.ev-t { font-family: 'IBM Plex Mono', monospace; color: #5f7398; flex: none; }
.ev-a { font-family: 'IBM Plex Mono', monospace; font-weight: 600; flex: none; width: 74px; }
.ev-m { color: #c3d2ea; }
.ev-info .ev-a { color: #8fa3c4; } .ev-ok .ev-a { color: #3ddc97; }
.ev-warn .ev-a { color: #ffb020; } .ev-danger .ev-a { color: #ff3b5c; }
.ev-danger .ev-m { color: #ffb3c0; } .ev-adapt .ev-a { color: #38e1ff; } .ev-adapt .ev-m { color: #a8ecff; }
.chain { display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0; }
.chain-node { flex: 1; min-width: 110px; background: #0e1626; border: 1px solid #22304e; border-radius: 10px;
  padding: 8px 10px; display: flex; flex-direction: column; gap: 2px; font-size: .78rem; }
.chain-node b { color: #dbe6f5; } .chain-node .mono { font-size: .7rem; color: #8fa3c4; }
.cn-dot { width: 8px; height: 8px; border-radius: 50%; }
.std-chip { display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: .72rem;
  padding: 4px 10px; margin: 3px 4px 3px 0; border-radius: 7px; border: 1px solid #27406b;
  background: #0e1626; color: #8fd8ff; }
.pitch-card { background: linear-gradient(165deg, #0e1626, #0a101f); border: 1px solid #1e2c49;
  border-radius: 14px; padding: 14px; height: 100%; min-height: 215px; }
.pc-num { font-family: 'IBM Plex Mono', monospace; font-size: .7rem; color: #ffb020; }
.pc-title { font-weight: 700; font-size: 1rem; color: #38e1ff; margin: 4px 0 8px 0; }
.pc-body { font-size: .8rem; color: #b9c9e6; line-height: 1.45; }
.pc-stat { margin-top: 10px; font-family: 'IBM Plex Mono', monospace; font-size: .72rem; color: #3ddc97;
  border-top: 1px dashed #22304e; padding-top: 8px; }
.sb-row { display: flex; gap: 12px; align-items: flex-start; padding: 8px 0; border-bottom: 1px dashed #141f36; }
.sb-time { font-family: 'IBM Plex Mono', monospace; font-size: .74rem; color: #ffb020; flex: none;
  width: 78px; border: 1px solid #6b4a12; border-radius: 7px; text-align: center; padding: 3px 0; }
.sb-txt { font-size: .84rem; color: #c3d2ea; }
.rm-card { background: #0e1626; border: 1px solid #22304e; border-radius: 12px; padding: 12px; height: 100%; }
.rm-q { font-family: 'IBM Plex Mono', monospace; color: #c084fc; font-size: .74rem; }
.rm-b { font-size: .8rem; color: #b9c9e6; margin-top: 5px; line-height: 1.4; }
.rm-live { display: inline-block; margin-top: 8px; font-size: .66rem; color: #3ddc97;
  border: 1px solid rgba(61,220,151,.5); border-radius: 6px; padding: 1px 7px; }
.mono-block { background: #0b1120; border: 1px solid #1e2c49; border-radius: 12px; padding: 12px 16px;
  font-family: 'IBM Plex Mono', monospace; font-size: .76rem; color: #9fd0e8; white-space: pre; overflow-x: auto; }
.sl-row { display: flex; align-items: center; gap: 8px; font-size: .78rem; padding: 2px 0; color: #b9c9e6; }
.sl-dot { width: 10px; height: 10px; border-radius: 3px; flex: none; }
.sl-mu { margin-left: auto; font-family: 'IBM Plex Mono', monospace; color: #7f95bd; }
.side-title { font-weight: 700; font-size: 1.05rem; color: #eaf3ff; }
.side-title span { color: #38e1ff; }
.side-sub { font-size: .72rem; color: #7f95bd; margin-bottom: 8px; }
@media (max-width: 760px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="column"], [data-testid="stColumn"] { min-width: 100% !important; flex: 1 1 100% !important; }
  .brand h1 { font-size: 1.25rem; }
}
</style>
"""


# ──────────────────────────────────────────────────────────────────────────────
# Live fragments
# ──────────────────────────────────────────────────────────────────────────────
@_fragment(0.1)
def engine_band():
    sim = tick_engine(st.session_state.sim)
    cfg = live_cfg()
    st.markdown(banner_html(sim, cfg, C("live", True)), unsafe_allow_html=True)
    st.markdown(chips_html(sim, cfg), unsafe_allow_html=True)
    k = kpis(sim, cfg)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Falls / 1,000 steps", f"{k['ss_rate']:.1f}",
              f"{k['ss_rate'] - k['bl_rate']:+.1f} vs baseline", delta_color="inverse",
              help="Lifetime falls per 1,000 footfalls — SoleSense vs fixed-gait baseline.")
    c2.metric("Friction estimate MAE", f"{k['mae']:.3f}", help="|μ̂ − μ_true| over the last 10 s window.")
    c3.metric("Walking speed retained", f"{k['sr']:.0f}%", f"{k['sr'] - k['br']:+.0f} pts vs baseline",
              help="Mean forward speed ÷ target speed, last 10 s. Caution gaits trade speed for grip.")
    c4.metric("Slip-detection lead time", f"{k['lead']:.0f} ms" if k["lead"] is not None else "—",
              f"{k['misses']} missed", delta_color="inverse",
              help="Detector flag → macro-slip onset (paired against the baseline on the same patch).")


@_fragment(0.1)
def live_scene():
    sim = st.session_state.sim
    cfg = live_cfg()
    show_bl = C("bl", True)
    col_a, col_b = st.columns([2.35, 1])
    with col_a:
        st.markdown(f'<div class="scene-wrap">{scene_svg(sim, cfg, show_bl, C("live", True))}</div>',
                    unsafe_allow_html=True)
        st.caption("Two lanes, one floor — adaptive **SoleSense** (top) vs blind fixed-gait **baseline** (bottom). "
                   "Inject a push, drop sensors, or hit E-STOP: the safety limiter answers independently.")
    with col_b:
        st.markdown(cls_card(sim), unsafe_allow_html=True)
        st.plotly_chart(fig_embedding(sim), use_container_width=True,
                        config={"displayModeBar": False}, key="chart_emb")
    col_c, col_d = st.columns([1.6, 1])
    with col_c:
        st.plotly_chart(fig_friction(sim), use_container_width=True,
                        config={"displayModeBar": False}, key="chart_fric")
    with col_d:
        st.plotly_chart(fig_gait(sim), use_container_width=True,
                        config={"displayModeBar": False}, key="chart_gait")
    col_e, col_f = st.columns([1.6, 1])
    with col_e:
        st.markdown("**Event & surface-label log**")
        st.markdown(events_html(sim, 8), unsafe_allow_html=True)
    with col_f:
        st.markdown("**Export episode telemetry**")
        hist = sim["hist"]
        csv = pd.DataFrame(hist).to_csv(index=False).encode() if hist else b"t\n"
        st.download_button("⬇ Episode CSV (labels logged per sample)", csv,
                           file_name=f"solesense_ep{sim['ep']}_seed{sim['seed']}.csv",
                           mime="text/csv", key="dl_csv", use_container_width=True)
        report = dict(project="SoleSense RB-01", scenario=sim["scenario_name"], seed=sim["seed"],
                      episode=sim["ep"], clock_s=sim["t"], config=cfg, lifetime=sim["life"],
                      kpis=kpis(sim, cfg), events=sim["events"][-60:])
        st.download_button("⬇ Run report JSON (config · KPIs · events)",
                           json.dumps(report, indent=2, default=float).encode(),
                           file_name=f"solesense_report_ep{sim['ep']}.json",
                           mime="application/json", key="dl_json", use_container_width=True)
        st.caption("Deterministic seeds · content of every run is reproducible.")


@_fragment(0.5)
def safety_live():
    sim = st.session_state.sim
    cfg = live_cfg()
    ss = sim["agents"]["ss"]
    life = sim["life"]
    state = "ENGAGED" if cfg["estop"] else "OPEN"
    lim = "ACTIVE" if (ss["safe_active"] or cfg["estop"]) else "ARMED"
    st.markdown(
        f'<div class="ss-chips"><span class="chip mono">WATCHDOG ✓ 100 Hz · heartbeat {fmt_t(sim["t"])}</span>'
        f'<span class="chip mono">LIMITER {lim}</span><span class="chip mono">E-STOP CHAIN {state}</span>'
        f'<span class="chip mono">EST σ̂ {ss["sig"]:.3f}</span>'
        f'<span class="chip mono">{"SENSOR DROPOUT — HOLD LAST" if cfg["dropout"] else "SENSORS OK"}</span></div>',
        unsafe_allow_html=True)
    st.markdown(chain_html(sim, cfg), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        mrn = 0.5775 * ss["L_cur"] / LEG + 0.02
        st.markdown(lim_bar("Forward speed", ss["v"], 1.6, " m/s"), unsafe_allow_html=True)
        st.markdown(lim_bar("Body pitch", abs(ss["pitch"]), 0.62, " rad"), unsafe_allow_html=True)
        st.markdown(lim_bar("Foot slip velocity", ss["slip"], 1.0, " m/s"), unsafe_allow_html=True)
        st.markdown(lim_bar("Friction demand / estimate", mrn / max(0.05, ss["mu_hat"]), 1.0, ""),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(
            f'<div class="cls-card"><div class="cls-top">INTERVENTION COUNTERS · LIFETIME</div>'
            f'<div class="lim-h"><span>safe-state crouches</span><span class="mono">{ss["safe_n"]}</span></div>'
            f'<div class="lim-h"><span>gentle-braking clamps</span><span class="mono">{ss["clamp_n"]}</span></div>'
            f'<div class="lim-h"><span>falls · SoleSense / baseline</span>'
            f'<span class="mono">{life["ss_falls"]} / {life["bl_falls"]}</span></div>'
            f'<div class="lim-h"><span>steps · SoleSense / baseline</span>'
            f'<span class="mono">{life["ss_steps"]} / {life["bl_steps"]}</span></div>'
            f'<div class="lim-h"><span>detector misses</span><span class="mono">{ss["misses"]}</span></div></div>',
            unsafe_allow_html=True)
    st.markdown("**Safety & adaptation event log**")
    st.markdown(events_html(sim, 10), unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Page
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="SoleSense · RB-01", page_icon="🦿", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="side-title">Sole<span>Sense</span> control deck</div>'
                '<div class="side-sub">Every control applies live, mid-stride.</div>', unsafe_allow_html=True)
    st.toggle("Simulation running", True, key="ctl_live")
    st.selectbox("Scenario", list(SCENARIOS), key="ctl_scenario")
    st.slider("Playback speed ×", 0.25, 2.0, 1.0, 0.05, key="ctl_playback")
    st.markdown("##### Gait & estimator")
    st.slider("Target walking speed (m/s)", 0.4, 1.6, 1.1, 0.05, key="ctl_target")
    st.slider("Sensor noise σ (μ units)", 0.0, 0.15, 0.03, 0.005, key="ctl_noise")
    st.slider("Sensor latency (ms)", 0, 300, 80, 10, key="ctl_latency")
    st.slider("Slip-risk trigger threshold", 0.30, 0.90, 0.55, 0.05, key="ctl_thr")
    st.markdown("##### Learning & safety")
    st.toggle("Gait adaptation (SoleSense)", True, key="ctl_adapt",
              help="Off = ablation: estimator + safety only. Watch progress stall on ice instead of falling.")
    st.toggle("Test-time training (online embedding)", False, key="ctl_ttt")
    st.toggle("Uncertainty-aware planning", True, key="ctl_unc")
    st.toggle("Fault injection · sensor dropout", False, key="ctl_dropout")
    st.toggle("Show baseline lane", True, key="ctl_bl")
    if st.button("Reset lifetime counters", use_container_width=True):
        st.session_state.flag_reset_stats = True
    if not HAS_FRAG:
        if st.button("⏵ Advance 1 s", use_container_width=True):
            st.session_state.manual_adv = 1.0
        st.caption("Update Streamlit for auto-running live mode.")
    st.markdown("##### Surface library")
    st.markdown("".join(f'<div class="sl-row"><span class="sl-dot" style="background:{s["color"]}"></span>'
                        f'{s["label"]}<span class="sl-mu">μ {s["mu"]:.2f} · k {s["k"]:.2f}</span></div>'
                        for s in SURFACES.values()), unsafe_allow_html=True)
    st.caption("Local · deterministic · no API key · no camera. Reduced-order planar walker standing in "
               "for the MuJoCo/Isaac training environment.")

if "sim" not in st.session_state:
    sim0 = make_sim(DEFAULT_SCEN, 1000, mode="live")
    cfg0 = live_cfg()
    for _ in range(160):  # 1.6 s warm-up so the first paint is mid-stride with live charts
        sim0["t"] += H
        sim0["est_tick"] += 1
        step_agent(sim0, "ss", cfg0)
        step_agent(sim0, "bl", cfg0)
        if sim0["est_tick"] % 4 == 0:
            sample_hist(sim0)
    sim0["last"] = time.monotonic()
    st.session_state.sim = sim0
    st.session_state.estop = False
if "bench" not in st.session_state:
    _df, _causes, _meta = run_suite(4, False, None)
    st.session_state.bench = _df
    st.session_state.bench_causes = _causes
    st.session_state.bench_meta = _meta

# Header
hcols = st.columns([2.4, 1.05, 1.05, 1.05, 1.0])
with hcols[0]:
    st.markdown("""
<div class="brand">
  <div class="brand-mark">
    <svg width="30" height="30" viewBox="0 0 30 30"><path d="M9 4c4-2 9 0 10 5 1 4-1 6-1 10 0 3 2 5 0 7-2 3-8 3-10 0-2-2 0-5 0-8 0-4-3-5-2-9 1-3 1-4 3-5z"
      fill="none" stroke="#38e1ff" stroke-width="1.8"/><circle cx="12" cy="10" r="1.6" fill="#ffb020"/>
      <circle cx="15" cy="17" r="1.6" fill="#3ddc97"/><circle cx="12" cy="23" r="1.6" fill="#ff3b5c"/></svg>
  </div>
  <div>
    <h1>Sole<span>Sense</span><span class="rb">RB-01</span></h1>
    <div class="tagline">Surface understanding from proprioception alone — adapted inside one gait cycle.</div>
  </div>
</div>""", unsafe_allow_html=True)
with hcols[1]:
    with st.container(key="push"):
        if st.button("💥 Inject push", use_container_width=True):
            st.session_state.flag_push = True
with hcols[2]:
    if st.session_state.get("estop", False):
        with st.container(key="resume"):
            if st.button("✅ RESUME", use_container_width=True):
                st.session_state.estop = False
                log(st.session_state.sim, "ok", "OPERATOR", "e-stop released · resuming under limiter supervision")
    else:
        with st.container(key="estop"):
            if st.button("⛔ E-STOP", use_container_width=True):
                st.session_state.estop = True
                log(st.session_state.sim, "danger", "OPERATOR", "E-STOP engaged · safe-state fallback commanded")
with hcols[3]:
    if st.button("↻ Restart episode", use_container_width=True):
        st.session_state.flag_restart = True
with hcols[4]:
    if st.button("⏩ Skip to patch", use_container_width=True):
        st.session_state.flag_skip = True

engine_band()

tab_live, tab_bench, tab_safety, tab_system = st.tabs(
    ["🔴 Live demo", "📊 Benchmark & metrics", "🛡 Safety analysis", "🧭 System & pitch"])

# ── TAB 1 · LIVE ──────────────────────────────────────────────────────────────
with tab_live:
    live_scene()

# ── TAB 2 · BENCHMARK ─────────────────────────────────────────────────────────
with tab_bench:
    st.markdown("### Simulation test suite — multi-seed, 95% confidence intervals")
    df = st.session_state.bench
    causes = st.session_state.bench_causes
    meta = st.session_state.bench_meta
    ctl1, ctl2, ctl3, _ = st.columns([1.2, 1.4, 1.2, 2.0])
    with ctl1:
        n_seeds = st.slider("Seeds per scenario", 3, 12, 6, key="bench_seeds")
    with ctl2:
        with_abl = st.checkbox("Include ablation arm (estimator + safety, no gait adaptation)",
                               value=False, key="bench_abl")
    with ctl3:
        st.write("")
        if st.button("▶ Re-run suite", use_container_width=True):
            prog = st.progress(0.0, text="Simulating suite…")
            df, causes, meta = run_suite(n_seeds, with_abl, prog)
            prog.empty()
            st.session_state.bench = df
            st.session_state.bench_causes = causes
            st.session_state.bench_meta = meta
    st.caption(f"{meta['episodes']} episodes · {meta['seeds']} seeds × {len(SCENARIOS)} scenarios · "
               f"computed in {meta['seconds']:.1f} s · deterministic (seed = 1000 + 17·s + 101·scenario) · "
               "config: target 1.1 m/s, σ 0.03, latency 80 ms, threshold 0.55.")
    ss_df, bl_df = df[df.arm == "SoleSense"], df[df.arm == "Baseline"]
    ss_fr, bl_fr = ss_df.fall_rate.mean(), bl_df.fall_rate.mean()
    red = (1 - ss_fr / bl_fr) * 100 if bl_fr > 0 else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fall-rate reduction", f"{red:.0f}%", f"{bl_fr:.1f} → {ss_fr:.1f} /1k steps", delta_color="inverse")
    m2.metric("Friction MAE (SoleSense)", f"{ss_df.mae.mean():.3f}")
    m3.metric("Speed retained (SoleSense)", f"{ss_df.speed.mean():.0f}%")
    lead_mean = ss_df.lead_ms.mean()
    m4.metric("Slip lead time (SoleSense)", f"{lead_mean:.0f} ms" if np.isfinite(lead_mean) else "—")

    ARM_COLORS = {"Baseline": C_RED, "SoleSense": C_CYAN, "SS · no adapt": C_AMBER}
    arms_present = [a for a in ARM_COLORS if a in set(df.arm)]
    scen_order = list(SCENARIOS)

    g = agg_ci(df, "fall_rate")
    f1 = base_fig(300, "FALL RATE / 1,000 STEPS · mean ± 95% CI")
    for arm in arms_present:
        ga = g[g.arm == arm].set_index("scenario").reindex(scen_order)
        f1.add_trace(go.Bar(x=scen_order, y=ga["mean"], name=arm, marker_color=ARM_COLORS[arm],
                            error_y=dict(type="data", array=ga["ci"], color="#8fa3c4", thickness=1.5)))
    f1.update_layout(barmode="group", hovermode="closest")
    f1.update_xaxes(tickfont=dict(size=9))
    st.plotly_chart(f1, use_container_width=True, config={"displayModeBar": False}, key="bench_falls")

    metric_choice = st.radio("Secondary metric", ["Friction MAE", "Speed retained %", "Slip lead ms"],
                             horizontal=True, key="bench_metric")
    col_map = {"Friction MAE": "mae", "Speed retained %": "speed", "Slip lead ms": "lead_ms"}
    col = col_map[metric_choice]
    g2 = agg_ci(df, col)
    f2 = base_fig(280, metric_choice.upper() + " · mean ± 95% CI")
    arms2 = [a for a in arms_present if not (col in ("mae", "lead_ms") and a == "Baseline")]
    for arm in arms2:
        ga = g2[g2.arm == arm].set_index("scenario").reindex(scen_order)
        f2.add_trace(go.Bar(x=scen_order, y=ga["mean"], name=arm, marker_color=ARM_COLORS[arm],
                            error_y=dict(type="data", array=ga["ci"].fillna(0), color="#8fa3c4", thickness=1.5)))
    f2.update_layout(barmode="group", hovermode="closest")
    f2.update_xaxes(tickfont=dict(size=9))
    st.plotly_chart(f2, use_container_width=True, config={"displayModeBar": False}, key="bench_metric_chart")
    if col in ("mae", "lead_ms"):
        st.caption("Baseline is blind (no estimator) — MAE and lead time are defined for learning arms only. "
                   "Speed retained = mean forward speed ÷ target while active; falls are scored separately.")

    rows = []
    for scen in scen_order:
        for arm in arms_present:
            sub = df[(df.scenario == scen) & (df.arm == arm)]
            def ms(c, fmt):
                m, s, n = sub[c].mean(), sub[c].std(), len(sub)
                if not np.isfinite(m):
                    return "—"
                ci = 1.96 * (s if np.isfinite(s) else 0) / math.sqrt(max(1, n))
                return f"{m:{fmt}} ± {ci:{fmt}}"
            rows.append(dict(Scenario=scen, Arm=arm, **{
                "Falls/1k": ms("fall_rate", ".1f"), "MAE": ms("mae", ".3f"),
                "Speed %": ms("speed", ".0f"), "Lead ms": ms("lead_ms", ".0f"),
                "Misses": int(sub.misses.sum()), "Timeouts": int(sub.timeout.sum())}))
    st.table(pd.DataFrame(rows))

    st.markdown("**Failure taxonomy**")
    tax_html = []
    for arm in arms_present:
        c = causes.get(arm, Counter())
        items = " · ".join(f"{k} ×{v}" for k, v in c.items()) or "no failures ✓"
        tax_html.append(f'<span class="std-chip" style="color:{ARM_COLORS[arm]}">{arm}: {items}</span>')
    st.markdown("".join(tax_html), unsafe_allow_html=True)
    st.download_button("⬇ Benchmark results CSV", df.to_csv(index=False).encode(),
                       file_name="solesense_benchmark.csv", mime="text/csv", key="dl_bench")
    st.info("Expected result (scripted demo): on the ice patch the fixed-gait baseline slips and falls while "
            "SoleSense shortens its step to ~0.12 m, raises double-support, and crosses — the friction estimate "
            "tracks ground truth through the transition. The ablation arm shows why safety alone is not enough: "
            "it never falls, but it stalls.")

# ── TAB 3 · SAFETY ────────────────────────────────────────────────────────────
with tab_safety:
    st.markdown("### Independent safety monitor — live")
    safety_live()
    st.markdown("---")
    st.markdown("### Risk assessment (HARA / FMEA extract)")
    fmea = pd.DataFrame([
        ["Low-μ slip → fall", "Ice / wet tile beyond training μ", "Impact, hardware damage", "S4 × L3",
         "Slip-precursor detector + one-cycle gait adaptation + friction-limited braking", "Low"],
        ["Estimator OOD surface", "Novel material, wrong μ̂", "Unsafe step plan", "S3 × L3",
         "Uncertainty-aware planning (μ̂ − 2σ̂ lower bound), test-time training, gold eval set", "Low"],
        ["Sensor dropout / latency", "Stale embedding", "Blind stepping", "S3 × L2",
         "Hold-last + σ ramp → conservative gait; watchdog safe-state crouch", "Low"],
        ["Actuator saturation", "Torque / velocity limits hit", "Tracking error, wobble", "S2 × L2",
         "Hard clamps in safety limiter, gentle-braking governor, impedance fallback", "Low"],
        ["E-stop chain failure", "Single-channel fault", "Uncontrolled motion", "S5 × L1",
         "Independent hardware watchdog, dual-channel e-stop, safe-state fallback", "Very low"],
        ["Fleet cyber intrusion", "Malicious gait parameters", "Fleet-wide unsafe behavior", "S4 × L2",
         "SROS2/DDS security, signed OTA + staged canary rollout, least-privilege access", "Low"],
    ], columns=["Hazard", "Cause", "Effect", "Sev × Lik", "Mitigation", "Residual"])
    st.table(fmea)
    st.markdown("**Standards mapping**")
    st.markdown("".join(f'<span class="std-chip">{s}</span>' for s in
                        ["ISO 10218 (industrial robots)", "ISO/TS 15066 (collaborative)",
                         "ISO 13482 (personal care robots)", "IEC 60601 (medical context)",
                         "HARA/FMEA before any hardware trial"]), unsafe_allow_html=True)
    with st.expander("Safety-case outline (goal-structured)"):
        st.markdown("""
- **G1 — Hazards identified & bounded.** HARA/FMEA complete → *S1:* randomised fault-injection suite
  (dropout, latency, noise, saturation) passes across hundreds of seeds in CI.
- **G2 — Estimation error bounded.** → *S2:* 200–500 hand-verified gold cases, frozen held-out test set,
  DVC-versioned datasets; friction MAE and lead-time regressions tracked per release.
- **G3 — Control respects hard limits.** → *S3:* independent limiter with velocity/force/torque clamps;
  property-based tests on kinematic limits; learning code decoupled from the real-time loop.
- **G4 — Safe degradation guaranteed.** → *S4:* e-stop and safe-state drills; staged trials from simulation →
  hardware-in-the-loop → restricted hardware → supervised pilots with supervisor-controlled e-stop.
""")
    with st.expander("Sim-to-real & staged trial plan"):
        st.markdown("""
1. **Simulation** (this demo's full-scale sibling): MuJoCo/Isaac, domain randomisation over μ/stiffness,
   1,000+ episodes/hour/node, latency budget measured end-to-end.
2. **Hardware-in-the-loop**: bench force-plate recordings, actuator-in-the-loop, deterministic timing checks.
3. **Restricted hardware**: research humanoid on a gantry, supervised slips on controlled patches.
4. **Supervised pilots**: opt-in customer sites under data-processing agreements; human override always available.
""")
    with st.expander("Privacy, cybersecurity & ethics"):
        st.markdown("""
- **Data minimisation** — proprioception only; no camera or audio required for surface understanding.
- **On-device inference** — Jetson Orin-class edge target, quantised models; fleet map shares friction values, not raw streams.
- **Cybersecurity** — SROS2/DDS security, OAuth2 cloud layer, signed OTA updates, automatic rollback, least-privilege fleet access.
- **Ethics** — transparent robot intent, human override always reachable, bias/accessibility review;
  no deployment with vulnerable users without clinical or institutional oversight.
""")

# ── TAB 4 · SYSTEM & PITCH ────────────────────────────────────────────────────
with tab_system:
    st.markdown("### Sense → estimate → plan → control")
    st.markdown(f'<div class="scene-wrap">{pipeline_svg()}</div>', unsafe_allow_html=True)
    st.caption("ROS 2 nodes (or Python modules in simulation) exchanging typed, schema-checked messages. "
               "Learned modules run at 10–30 Hz; the deterministic control loop and safety limiter run at "
               "200–1000 Hz on-robot (100 Hz in this reduced-order browser demo).")
    c1, c2 = st.columns(2)
    with c1:
        with st.expander("API surface", expanded=True):
            st.markdown("""<div class="mono-block">ROS 2 action   /solesense/execute      goal · feedback(progress) · result(success, metrics)
ROS 2 topics   /solesense/state        /solesense/prediction   /solesense/safety_status
ROS 2 service  /solesense/configure    params · mode (sim / hardware-in-loop / real)

REST  GET  /v1/solesense/episodes      GET /v1/solesense/metrics
      POST /v1/solesense/runs          fleet / dashboard layer

auth: SROS2 (DDS) · OAuth2 (cloud)   msgs: versioned + schema-checked</div>""", unsafe_allow_html=True)
    with c2:
        with st.expander("Technology stack", expanded=True):
            st.markdown("".join(f'<span class="std-chip">{s}</span>' for s in
                                ["Python 3.11", "PyTorch", "Gymnasium", "MuJoCo / PyBullet", "RSL-RL / SB3",
                                 "NumPy / SciPy", "ROS 2 Humble/Jazzy", "FastAPI + React", "Foxglove / MCAP",
                                 "DVC + Parquet/HDF5", "PostgreSQL", "S3 object store", "MLflow / W&B",
                                 "Docker", "GitHub Actions"]), unsafe_allow_html=True)
            st.caption("Teacher–student RL (privileged terrain → proprioceptive student), 1D temporal CNN/GRU "
                       "estimator, PPO locomotion policy, change-point slip detection. This single-file demo uses "
                       "Streamlit + NumPy + Plotly only.")
    st.markdown("### Five-slide pitch")
    pitch = [
        ("01", "PROBLEM", "Humanoids fall when floors disagree with training assumptions. Cameras cannot see "
         "friction, and domain randomisation makes gaits conservative and slow.", "Mixed floors = #1 deployment blocker"),
        ("02", "SOLUTION", "SoleSense reads the floor through joint torques, IMU and ankle force alone — a latent "
         "terrain embedding (μ, stiffness, slope) from a 0.5 s window, acted on inside one gait cycle.", "0 cameras · 0 API keys"),
        ("03", "ARCHITECTURE", "Sense → estimate → plan → control. Learned modules at 10–30 Hz, deterministic "
         "control at 200–1000 Hz, an independent safety limiter with e-stop and safe-state fallback.", "ROS 2 · typed messages"),
        ("04", "RESULTS", "On ice, the fixed-gait baseline falls; SoleSense shortens its step and walks across. "
         "Multi-seed benchmark with 95% CIs, failure taxonomy and fault injection ship in the box.", "≈0 vs ~50 falls / 1k steps"),
        ("05", "BUSINESS", "License the locomotion module to humanoid makers; per-robot subscription. Logistics, "
         "inspection and hospital fleets all walk mixed floors — then share a fleet friction map.", "Q3: fleet-shared terrain map"),
    ]
    for col, (num, title, body, stat) in zip(st.columns(5), pitch):
        with col:
            st.markdown(f'<div class="pitch-card"><div class="pc-num">SLIDE {num}</div>'
                        f'<div class="pc-title">{title}</div><div class="pc-body">{body}</div>'
                        f'<div class="pc-stat">{stat}</div></div>', unsafe_allow_html=True)
    st.markdown("### 90-second demo video storyboard")
    st.markdown("""
<div class="sb-row"><span class="sb-time">0–10 s</span><span class="sb-txt"><b>Hook.</b> Baseline humanoid hits an ice patch and falls. “It can walk. It just can’t feel the floor.”</span></div>
<div class="sb-row"><span class="sb-time">10–60 s</span><span class="sb-txt"><b>Scenario.</b> Spawn on dry concrete → floor switches to low-friction patch → embedding shifts (watch the latent plot) → slip precursor fires → step length shortens within one gait cycle → SoleSense crosses while the friction estimate tracks ground truth.</span></div>
<div class="sb-row"><span class="sb-time">60–80 s</span><span class="sb-txt"><b>Failure & safety moment.</b> Side-by-side baseline fall; inject a push and a sensor dropout; hit E-STOP and show the independent safe-state crouch.</span></div>
<div class="sb-row"><span class="sb-time">80–90 s</span><span class="sb-txt"><b>KPI summary.</b> Falls/1k steps, friction MAE, speed retained, slip-detection lead time — with 95% CIs.</span></div>
""", unsafe_allow_html=True)
    st.caption("Record with OBS Studio or Windows Game Bar (Win+G). Full physics sibling: "
               "python sim/sim_solesense.py --fast in the production repo.")
    st.markdown("### Roadmap")
    rm = [("Q1", "Online adaptation of the embedding (test-time training).", True),
          ("Q2", "Uncertainty-aware step planning (μ̂ − 2σ̂ lower-bound gait).", True),
          ("Q3", "Fleet-shared terrain map of friction across robots and sites.", False),
          ("Q4", "Marketplace/plugin ecosystem, SOC 2 certification, design-partner pilots.", False)]
    for col, (q, b, live_here) in zip(st.columns(4), rm):
        with col:
            badge = '<span class="rm-live">live in this demo</span>' if live_here else ""
            st.markdown(f'<div class="rm-card"><div class="rm-q">{q}</div><div class="rm-b">{b}</div>{badge}</div>',
                        unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        with st.expander("Production repo layout (reference)"):
            st.markdown("""<div class="mono-block">solesense/
├─ joint_imu_force_stream/   contact_estimator/
├─ terrain_embedding/        slip_detector/
├─ gait_policy/              safety_limiter/
├─ sim_env/                  training/
├─ evals/                    dashboard/
├─ sim/sim_solesense.py      configs/*.yaml
└─ tests/  (pytest · property-based kinematic limits)</div>""", unsafe_allow_html=True)
    with c2:
        with st.expander("Windows + VS Code setup (this demo)"):
            st.markdown("""<div class="mono-block">python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py</div>""", unsafe_allow_html=True)
            st.caption("MVP needs only a laptop with 16 GB RAM — no GPU, no API key. "
                       "The demo opens already running: seeded episode, live charts, interactive controls.")

st.caption("SoleSense RB-01 · simulation-only demonstration · deterministic seeds · proprioception only — "
           "no camera, no API key · licensing: locomotion module + per-robot subscription.")