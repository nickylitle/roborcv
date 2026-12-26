"""Whose weapon is each tone: one fit over every stored fight at once.

Each fight's weapon tones are labelled A and B. Which robot owns each is fitted jointly across all
fights, because a robot fights many opponents and its weapon sounds about the same in all of them.

Model:
  - each robot either has a weapon tone (h_r = 1) or not; the prior comes from its wiki archetype
    (lifters, flippers, grabbers, wedges, flamethrowers almost never have one);
  - a robot's tone is one log frequency mu_r. At each event it moves by N(0, tau) (battery, gearing,
    repairs) and within an event its tones scatter by sig_w. It is heard at mu, 2 mu or mu / 2;
  - each fight tone is robot A's, robot B's or background (drive whine, arena, artefacts). Background
    tones follow the distribution of all fight tones, so a match at a common frequency counts for less
    than one at a rare frequency. The background rate depends on how long the tone was on;
  - a fight's two tones are rarely one robot's (prior weight rho);
  - a `roborcv rpm` result is a soft prior on mu_r, mixed with a broad one, so the robot's own fights
    can overrule it.
sig_w, tau, rho, the background rates and the fold shares are all fitted.

Collapsed Gibbs sampling: mu_r is integrated on a grid, so each tone's owner is drawn given all the
other tones of both candidate robots in all their fights. A swap move trades a fight's two owners in
one step. Owner probabilities are the share of samples, pooled over chains. The same seed gives the
same answer. Validation (shuffled pairings, synthetic fights, hold-outs): roborcv_data/stats/
discover_tone_owners.py and its report."""
from __future__ import annotations

import collections
import datetime as dt
import glob
import json
import os
import re

import numpy as np

NO_TONE = {"lifter", "flipper", "grabber", "wedge", "flame"}
SPIN = {"vertical", "horizontal", "full_body", "meltybrain", "spinner"}
LOG2 = np.log(2.0)
OFF = np.array([0.0, LOG2, -LOG2])          # tone heard at mu, 2 mu, mu / 2
STEP = LOG2 / 256                           # grid step divides the octave exactly
GRID = np.arange(np.log(20.0), np.log(1600.0), STEP)
DUR_EDGES = (10.0, 30.0)                    # background rate per seconds-on bin: <10, 10-30, >=30 s
SIG_W = np.array([0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.085])
TAUS = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1])
RHOS = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
PIBS = np.arange(0.05, 0.96, 0.05)
SQ2PI = np.sqrt(2 * np.pi)


def clean(name) -> str:
    """A robot name reduced to lower-case letters and digits, to compare spellings."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# ---------------------------------------------------------------- inputs
def load_fights(con):
    """fights {fight_id: dict(a, b, an, bn, wc)} (a, b: clean names) and tones [dict(fight, label, hz, sec)]."""
    fights = {r[0]: dict(a=r[1], b=r[2], an=r[3], bn=r[4], wc=r[5]) for r in con.execute(
        "SELECT fight_id, slot0_clean, slot1_clean, slot0, slot1, weight_class FROM fights")}
    tones = [dict(fight=f, label=lab, hz=hz, sec=sec or 0.0) for f, lab, hz, sec in con.execute(
        "SELECT fight_id, label, plateau_hz, seconds_on FROM weapons ORDER BY fight_id, label")
        if hz and hz > 0 and f in fights]
    return fights, tones


def load_rpm(rpm_dir) -> dict:
    """{clean robot: dict(hz, lo, hi, sure, per_fight)} from rpm_<Robot>.json files anywhere under rpm_dir."""
    out = {}
    for p in sorted(glob.glob(os.path.join(str(rpm_dir), "**", "rpm_*.json"), recursive=True)):
        try:
            a = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        w = a.get("weapon") or {}
        if w.get("hz"):
            out[clean(a.get("robot") or "")] = dict(
                hz=w["hz"], lo=w.get("hz_lo") or w["hz"], hi=w.get("hz_hi") or w["hz"],
                sure="uncertain" not in str(a.get("attribution", "")),
                per_fight={k.split(" v ")[0]: v / 60 for k, v in (w.get("per_fight") or {}).items()})
    return out


def h_prior(fam_kind) -> float:
    """Prior probability that a robot has a weapon tone, from its (family, kind) archetype."""
    if fam_kind is None:
        return 0.85                      # most NHRL robots are spinners
    f, k = fam_kind
    if f in NO_TONE or (f == "hammer" and k != "hammersaw"):
        return 0.05
    if f in SPIN or f == "hammer":
        return 0.97
    if f == "modular":
        return 0.8
    return 0.85


def tone_density(y, bw=0.08):
    """Density of all fight tones on the grid (per unit log frequency), with a 10% flat floor."""
    d = np.exp(-0.5 * ((GRID[:, None] - y[None, :]) / bw) ** 2).sum(1)
    d /= d.sum() * STEP
    flat = ((GRID > np.log(40)) & (GRID < np.log(1000))).astype(float)
    flat /= flat.sum() * STEP
    return 0.9 * d + 0.1 * flat


def mu_prior(broad_log, r):
    """Log prior of a robot's tone on the grid: broad, or pulled towards its rpm result if it has one."""
    if r is None:
        return broad_log
    s = max(np.log(r["hi"] / r["lo"]) / 3.29, 0.02)
    c = np.log(r["hz"])
    near = sum(w * np.exp(-0.5 * ((GRID - c - o) / s) ** 2) for w, o in zip((0.8, 0.1, 0.1), OFF))
    near /= near.sum() * STEP
    wt = 0.6 if r["sure"] else 0.3
    return np.log(wt * near + (1 - wt) * np.exp(broad_log) + 1e-300)


def build(fights, tones, fam, rpm, pairs=None, y=None):
    """Arrays for the sampler. fam: {clean robot: (family, kind)}; rpm: from load_rpm (either may be
    empty). pairs: optional {fight: (robot a, robot b)} replacing the real pairings; y: optional log
    frequencies replacing the real tones (both for validation)."""
    robots = sorted({x for f in fights.values() for x in (f["a"], f["b"])})
    ri = {r: i for i, r in enumerate(robots)}
    y = np.log([t["hz"] for t in tones]) if y is None else np.asarray(y, float)
    fid = [t["fight"] for t in tones]
    pr = pairs or {f: (v["a"], v["b"]) for f, v in fights.items()}
    A = np.array([ri[pr[f][0]] for f in fid], int); B = np.array([ri[pr[f][1]] for f in fid], int)
    dur = np.digitize([t["sec"] for t in tones], DUR_EDGES)
    g = tone_density(y)
    broad = np.log(g)
    hp = np.array([h_prior(fam.get(r)) for r in robots])
    lp = np.array([mu_prior(broad, rpm.get(r)) for r in robots])
    lp -= np.log(np.exp(lp).sum(1, keepdims=True) * STEP)
    ev = sorted({f.split("/")[0] for f in fid})
    E = np.array([ev.index(f.split("/")[0]) for f in fid], int)
    per_fight = collections.defaultdict(list)
    for i, f in enumerate(fid):
        per_fight[f].append(i)
    if any(len(v) > 2 for v in per_fight.values()):
        raise ValueError("the owner prior assumes at most two weapon tones per fight")
    mate = np.full(len(y), -1)                       # the other tone of the same fight
    for v in per_fight.values():
        if len(v) == 2:
            mate[v[0]], mate[v[1]] = v[1], v[0]
    return dict(robots=robots, y=y, A=A, B=B, E=E, mate=mate, dur=dur, logg_y=np.interp(y, GRID, broad), g=g,
                hp=hp, lp=lp)


# ---------------------------------------------------------------- sampler
def group_terms(n, S, Q, sw, tau):
    """A (robot, event) group of n tones with sum S and sum of squares Q: variance of its mean about mu,
    and the part of its log likelihood that does not depend on mu."""
    V = tau ** 2 + sw ** 2 / n
    W = np.maximum(Q - S * S / n, 0.0)
    C = -(n - 1) / 2 * np.log(2 * np.pi) - (n - 1) * np.log(sw) - 0.5 * np.log(n) - 0.5 * W / sw ** 2
    return V, C


class Sampler:
    def __init__(self, D, seed):
        self.D = D
        self.rng = np.random.default_rng(seed)
        n, R = len(D["y"]), len(D["robots"])
        self.n, self.R = n, R
        self.h = (self.rng.random(R) < D["hp"]).astype(int)
        self.z = np.full(n, -1); self.k = np.zeros(n, int)          # owner (-1: background), fold
        self.sw, self.tau, self.rho = 0.02, 0.04, 0.3
        self.pib = np.full(3, 0.4); self.wf = np.array([0.8, 0.1, 0.1])
        self.st = [dict() for _ in range(R)]       # robot -> {event: [n, S, Q]} of its owned tones
        self.cache = {}
        self.by_robot = collections.defaultdict(list)
        for i in range(n):
            self.by_robot[D["A"][i]].append(i); self.by_robot[D["B"][i]].append(i)

    # -- a robot's tone: posterior on the grid, and the density of one more tone
    def add(self, i, sign):
        """Count tone i towards its owner's tones (sign +1) or take it out again (-1)."""
        r, e = self.z[i], self.D["E"][i]
        x = self.D["y"][i] - OFF[self.k[i]]
        g = self.st[r].setdefault(e, [0, 0.0, 0.0])
        g[0] += sign; g[1] += sign * x; g[2] += sign * x * x
        if g[0] == 0:
            del self.st[r][e]
        self.cache.pop(r, None)

    def q(self, r):
        """Robot r's own tone given the tones it owns now: probability of each GRID point."""
        if r not in self.cache:
            lg = self.D["lp"][r].copy()
            for n_, S, Q in self.st[r].values():
                V, _ = group_terms(n_, S, Q, self.sw, self.tau)
                lg += -0.5 * (S / n_ - GRID) ** 2 / V - 0.5 * np.log(V)
            p = np.exp(lg - lg.max())
            self.cache[r] = p / p.sum()
        return self.cache[r]

    def pred(self, r, e, x):
        """Density of a new tone x (log Hz, already folded) from robot r at event e, given its other tones."""
        m, Sm, _ = self.st[r].get(e, (0, 0.0, 0.0))
        v = 1.0 / (1.0 / self.tau ** 2 + m / self.sw ** 2)
        mp = v * (GRID / self.tau ** 2 + Sm / self.sw ** 2)
        s2 = v + self.sw ** 2
        return float(self.q(r) @ np.exp(-0.5 * (x - mp) ** 2 / s2)) / np.sqrt(s2) / SQ2PI

    # -- prior of the owners
    def lp0(self, i, c, zmate=None):
        """Log prior of tone i's owner c (-1: background); zmate: the other tone's owner if not the current one."""
        nc = self.h[self.D["A"][i]] + self.h[self.D["B"][i]]
        d = self.D["dur"][i]
        if c < 0:
            return np.log(self.pib[d]) if nc else 0.0
        if not self.h[c]:
            return -np.inf
        j = self.D["mate"][i]
        same = j >= 0 and (self.z[j] if zmate is None else zmate) == c
        return np.log((1 - self.pib[d]) / nc) + (np.log(self.rho) if same else 0.0)

    def total_lprior(self, pib, rho):
        """Log prior of all owners at once, for background rates pib (one per duration bin) and
        same-robot weight rho."""
        D, z = self.D, self.z
        nc = self.h[D["A"]] + self.h[D["B"]]
        pb = pib[D["dur"]]
        on = nc > 0
        s = np.where(z < 0, np.log(pb), np.log((1 - pb) / np.maximum(nc, 1)))[on].sum()
        m = D["mate"]
        a = np.where((m > np.arange(self.n)) & on)[0]
        b = m[a]
        same = (z[a] >= 0) & (z[a] == z[b])
        return s + same.sum() * np.log(rho) - np.log(1 - (1 - rho) * (1 - pb[a]) * (1 - pb[b]) / nc[a]).sum()

    # -- moves
    def tone(self, i):
        """Draw a new owner and fold for tone i, given every other tone."""
        D = self.D
        if self.z[i] >= 0:
            self.add(i, -1)
        opts, lw = [(-1, 0)], [self.lp0(i, -1) + D["logg_y"][i]]
        for c in (D["A"][i], D["B"][i]):
            if self.h[c]:
                base = self.lp0(i, c)
                for kk in range(3):
                    opts.append((c, kk))
                    lw.append(base + np.log(self.wf[kk] * self.pred(c, D["E"][i], D["y"][i] - OFF[kk]) + 1e-300))
        lw = np.array(lw); p = np.exp(lw - lw.max()); p /= p.sum()
        self.z[i], self.k[i] = opts[self.rng.choice(len(opts), p=p)]
        if self.z[i] >= 0:
            self.add(i, +1)

    def lmarg(self, i, c):
        """Log likelihood of tone i if robot c made it, summed over folds (c < 0: background)."""
        if c < 0:
            return self.D["logg_y"][i]
        e, y = self.D["E"][i], self.D["y"][i]
        return np.log(sum(self.wf[kk] * self.pred(c, e, y - OFF[kk]) for kk in range(3)) + 1e-300)

    def swap(self, i):
        """Exchange the owners of a fight's two tones (Metropolis): two robots trade tones in one step."""
        j = self.D["mate"][i]
        if j < 0 or self.z[i] == self.z[j]:
            return
        zi, zj = self.z[i], self.z[j]
        for t in (i, j):
            if self.z[t] >= 0:
                self.add(t, -1)
        old = self.lp0(i, zi, zj) + self.lp0(j, zj, zi) + self.lmarg(i, zi) + self.lmarg(j, zj)
        new = self.lp0(i, zj, zi) + self.lp0(j, zi, zj) + self.lmarg(i, zj) + self.lmarg(j, zi)
        if np.log(self.rng.random()) < new - old:
            self.z[i], self.z[j] = zj, zi
        for t in (i, j):                               # fold given the owner, then back in
            if self.z[t] >= 0:
                c, e, y = self.z[t], self.D["E"][t], self.D["y"][t]
                w = np.array([self.wf[kk] * self.pred(c, e, y - OFF[kk]) for kk in range(3)]) + 1e-300
                self.k[t] = self.rng.choice(3, p=w / w.sum())
        for t in (i, j):
            if self.z[t] >= 0:
                self.add(t, +1)

    def has_tone(self):
        """h_r: on if the robot owns any tone, otherwise from how its fights' tones are shared out."""
        D, h = self.D, self.h
        owned = np.zeros(self.R, bool); owned[self.z[self.z >= 0]] = True
        for r in self.rng.permutation(self.R):
            if owned[r]:
                h[r] = 1; continue
            fights = {}
            for i in self.by_robot[r]:
                fights.setdefault(min(i, D["mate"][i]) if D["mate"][i] >= 0 else i, []).append(i)
            ll = np.zeros(2)
            for hv in (0, 1):
                s = np.log(D["hp"][r] if hv else 1 - D["hp"][r])
                for ts in fights.values():
                    i = ts[0]; j = D["mate"][i]
                    o = D["B"][i] if D["A"][i] == r else D["A"][i]
                    nc = hv + h[o]
                    tl = [i] + ([j] if j >= 0 else [])
                    if nc == 0:
                        s += 0.0 if all(self.z[t] < 0 for t in tl) else -np.inf
                        continue
                    for t in tl:
                        pb = self.pib[D["dur"][t]]
                        s += np.log(pb) if self.z[t] < 0 else np.log((1 - pb) / nc)
                    if j >= 0:
                        pa, pb_ = self.pib[D["dur"][i]], self.pib[D["dur"][j]]
                        s += np.log(self.rho) if self.z[i] >= 0 and self.z[i] == self.z[j] else 0.0
                        s -= np.log(1 - (1 - self.rho) * (1 - pa) * (1 - pb_) / nc)
                ll[hv] = s
            if np.isfinite(ll).any():
                h[r] = int(self.rng.random() < 1 / (1 + np.exp(np.clip(ll[0] - ll[1], -700, 700))))
            self.cache.pop(r, None)

    def scatter(self):
        """sig_w and tau from the marginal likelihood of every robot's owned tones (grid)."""
        rows = [(r, *g) for r in range(self.R) for g in self.st[r].values()]
        if not rows:
            return
        rows.sort(key=lambda x: x[0])
        r_, n_, S_, Q_ = (np.array(c) for c in zip(*rows))
        starts = np.r_[0, np.where(np.diff(r_))[0] + 1]
        G, lpr = GRID[::2], self.D["lp"][r_[starts]][:, ::2]          # half the grid is plenty here
        lm = []
        for sw in SIG_W:
            for tau in TAUS:
                V, C = group_terms(n_, S_, Q_, sw, tau)
                M = -0.5 * (S_[:, None] / n_[:, None] - G[None, :]) ** 2 / V[:, None] - 0.5 * np.log(2 * np.pi * V[:, None])
                Lr = np.add.reduceat(M, starts, axis=0) + lpr
                m = Lr.max(1, keepdims=True)
                lm.append(float((m[:, 0] + np.log(np.exp(Lr - m).sum(1) * 2 * STEP)).sum() + C.sum()))
        lm = np.array(lm); p = np.exp(lm - lm.max()); p /= p.sum()
        c = self.rng.choice(len(p), p=p)
        self.sw, self.tau = SIG_W[c // len(TAUS)], TAUS[c % len(TAUS)]
        self.cache.clear()

    def rates(self):
        """Background rate per duration bin, rho, fold shares."""
        for d in range(3):
            lw = []
            for v in PIBS:
                pb = self.pib.copy(); pb[d] = v
                lw.append(self.total_lprior(pb, self.rho))
            lw = np.array(lw); p = np.exp(lw - lw.max()); p /= p.sum()
            self.pib[d] = PIBS[self.rng.choice(len(PIBS), p=p)]
        lw = np.array([self.total_lprior(self.pib, r) for r in RHOS]); p = np.exp(lw - lw.max()); p /= p.sum()
        self.rho = RHOS[self.rng.choice(len(RHOS), p=p)]
        own = self.z >= 0
        self.wf = self.rng.dirichlet(np.array([8.0, 1.0, 1.0]) + np.bincount(self.k[own], minlength=3))


def fit(D, sweeps=800, burn=None, seed=0):
    """One chain. Returns P (tones x robots + 1, last column background), fold shares, P(has a tone),
    samples of each robot's tone mu (log Hz) and of the fitted spreads and rates."""
    burn = sweeps // 4 if burn is None else burn
    s = Sampler(D, seed)
    n, R = s.n, s.R
    cnt = np.zeros((n, R + 1)); fold_cnt = np.zeros((n, 3))
    mu_s = collections.defaultdict(list); h_s = np.zeros(R); hyp = []
    for sweep in range(sweeps):
        for i in s.rng.permutation(n):
            s.tone(i)
        for i in s.rng.permutation(n):
            if D["mate"][i] > i:
                s.swap(i)
        s.has_tone()
        if sweep % 5 == 0:                             # the spreads move slowly: refresh them every 5 sweeps
            s.scatter()
        s.rates()
        if sweep >= burn:
            cnt[np.arange(n), np.where(s.z >= 0, s.z, R)] += 1
            fold_cnt[np.arange(n), s.k] += (s.z >= 0)
            h_s += s.h
            for r in np.where(s.h)[0]:
                mu_s[r].append(GRID[s.rng.choice(len(GRID), p=s.q(r))])
            hyp.append((s.sw, s.tau, s.rho, *s.pib, *s.wf))
    ns = max(sweeps - burn, 1)
    hyp = np.array(hyp).reshape(-1, 9)
    return dict(P=cnt / ns, fold=fold_cnt / np.maximum(cnt[:, :R].sum(1, keepdims=True), 1), h=h_s / ns,
                mu={r: np.array(v) for r, v in mu_s.items()}, sw=hyp[:, 0], tau=hyp[:, 1], rho=hyp[:, 2],
                pib=hyp[:, 3:6], wf=hyp[:, 6:9])


def fit_chains(D, sweeps=800, chains=2, seed=0, burn=None, log=None):
    """Chains run one after the other (one process), seeds seed, seed + 1, ...; results pooled."""
    rs = []
    for c in range(chains):
        rs.append(fit(D, sweeps, burn, seed + c))
        if log:
            log(f"chain {c + 1} of {chains} done")
    keys = set().union(*[r["mu"] for r in rs])
    out = dict(P=np.mean([r["P"] for r in rs], 0), fold=np.mean([r["fold"] for r in rs], 0),
               h=np.mean([r["h"] for r in rs], 0),
               mu={k: np.concatenate([r["mu"].get(k, np.array([])) for r in rs]) for k in keys},
               **{k: np.concatenate([r[k] for r in rs]) for k in ("sw", "tau", "rho", "pib", "wf")})
    Pc = np.array([r["P"] for r in rs])
    out["chain_spread"] = (Pc.max(0) - Pc.min(0)).max(1) if len(rs) > 1 else np.zeros(len(D["y"]))
    return out


def owners(D, res, pmin=0.9):
    """Per tone: (owner at p > pmin counting background as an option, or None; owner at p > pmin given
    the tone is a weapon and more likely a weapon than not, or None; best robot's p; background p)."""
    P = res["P"]; R = len(D["robots"])
    out = []
    for i in range(len(D["y"])):
        j = int(np.argmax(P[i, :R]))
        pc = P[i, j] / max(1 - P[i, R], 1e-9)
        out.append((D["robots"][j] if P[i, j] > pmin else None,
                    D["robots"][j] if pc > pmin and P[i, R] < 0.5 else None, P[i, j], P[i, R]))
    return out


# ---------------------------------------------------------------- database
def save(con, fights, tones, D, res) -> int:
    """Replace the weapon_owners table with this fit: one row per tone and robot in its fight."""
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    R = len(D["robots"]); ri = {r: i for i, r in enumerate(D["robots"])}
    rows = []
    for i, t in enumerate(tones):
        f = fights[t["fight"]]
        for r in (f["a"], f["b"]):
            rows.append((t["fight"], t["label"], r, round(float(res["P"][i, ri[r]]), 4),
                         round(float(res["P"][i, R]), 4), now))
    con.execute("DELETE FROM weapon_owners")
    con.executemany("INSERT INTO weapon_owners VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


def run(con, rpm_dir=None, archetype_of=None, sweeps=800, chains=2, seed=0, log=print) -> dict:
    """The whole job: load every stored fight, fit, write weapon_owners. archetype_of(display name) ->
    (family, kind) or None. Returns the fit, the arrays and a few counts."""
    fights, tones = load_fights(con)
    if not tones:
        con.execute("DELETE FROM weapon_owners"); con.commit()
        log("no weapon tones stored: nothing to fit")
        return dict(n_tones=0)
    rpm = load_rpm(rpm_dir) if rpm_dir and os.path.isdir(str(rpm_dir)) else {}
    fam = {}
    if archetype_of:
        for f in fights.values():
            for r, name in ((f["a"], f["an"]), (f["b"], f["bn"])):
                if r not in fam:
                    fam[r] = archetype_of(name)
    D = build(fights, tones, {r: v for r, v in fam.items() if v}, rpm)
    log(f"{len(fights)} fights, {len(tones)} tones, {len(D['robots'])} robots, {len(rpm)} rpm results; "
        f"{chains} chain(s) of {sweeps} sweeps")
    res = fit_chains(D, sweeps, chains, seed, log=log)
    n = save(con, fights, tones, D, res)
    ow = owners(D, res)
    return dict(res=res, D=D, fights=fights, tones=tones, rows=n, n_tones=len(tones),
                owned=sum(1 for o in ow if o[0]), owned_given_weapon=sum(1 for o in ow if o[1]))
