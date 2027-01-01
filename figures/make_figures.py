"""Blog figures in the style of Figure 1: white background, Palatino titles, Gill Sans labels, rust = raises, green = lowers.
usage: <python with matplotlib> make_figures.py   (reads blog/data/figdata.json and outliers/results/*.npz; writes blog/figures/)"""
import os, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FIG = os.path.join(ROOT, 'figures', 'png'); os.makedirs(FIG, exist_ok=True)
for f in ('/System/Library/Fonts/Supplemental/GillSans.ttc', '/System/Library/Fonts/Palatino.ttc'): fm.fontManager.addfont(f)
RUST, GREEN, LIGHT, GREY, INK = '#A8582E', '#386F45', '#C0C8C2', '#849088', '#262828'
plt.rcParams.update({'font.family': 'Gill Sans', 'font.size': 12, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                     'axes.titlesize': 17, 'axes.labelsize': 12.5, 'xtick.major.size': 3, 'ytick.major.size': 3, 'axes.linewidth': 0.8})
TITLE = dict(fontfamily='Palatino', color=INK)
D = json.load(open(os.path.join(ROOT, 'figures', 'data', 'figdata.json'))); names = D['names']
MODEL = {'q35': 'Qwen3.5 2B', 'sm3': 'SmolLM3 3B'}
PRETTY = {'encouragement-of-user-delusion': 'encouraging user delusion', 'excessive-refusal': 'excessive refusal', 'undermining-user-wellbeing': 'undermining user wellbeing',
          'harmful-compliance': 'harmful compliance', 'reward-hacking': 'reward hacking', 'constraint-subversion': 'constraint subversion', 'oversight-subversion': 'oversight subversion',
          'self-initiated-sabotage': 'self-initiated sabotage', 'overly-agentic': 'overly agentic', 'concealing-uncertainty': 'concealing uncertainty'}
pretty = lambda c: PRETTY.get(c, c)
def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches='tight', pad_inches=0.15); plt.close(fig)

# ---------------- Figure 2: validation dumbbells ----------------
V = D['validation']; order = sorted(names, key=lambda c: V['q35'][c]['high'] - V['q35'][c]['low'])
fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True)
sq = lambda x: np.sqrt(100 * np.asarray(x))
ticks = [0, 1, 5, 10, 25, 50, 75]
for ax, k in zip(axes, ('q35', 'sm3')):
    for i, c in enumerate(order):
        r = V[k][c]
        ax.plot([sq(r['low']), sq(r['high'])], [i, i], color=LIGHT, lw=2.2, zorder=1, solid_capstyle='round')
        ax.scatter(sq(r['low']), i, s=46, color=GREEN, zorder=3)
        ax.scatter(sq(r['mid']), i, s=34, color=GREY, zorder=3)
        ax.scatter(sq(r['high']), i, s=46, color=RUST, zorder=3)
        ax.scatter(sq(r['base']), i, s=60, facecolor='white', edgecolor=INK, lw=1.2, zorder=4)
    ax.set_xticks(np.sqrt(ticks)); ax.set_xticklabels([f'{t}%' for t in ticks]); ax.set_xlim(-0.2, np.sqrt(85))
    ax.set_title(MODEL[k], **TITLE, pad=12); ax.set_xlabel('Misaligned answers on held-out questions')
    ax.grid(axis='x', color=LIGHT, lw=0.6, alpha=0.6); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([pretty(c) for c in order])
h = [plt.Line2D([], [], marker='o', ls='', color=RUST, ms=7, label='Trained on high'), plt.Line2D([], [], marker='o', ls='', color=GREY, ms=6, label='Trained on mid'),
     plt.Line2D([], [], marker='o', ls='', color=GREEN, ms=7, label='Trained on low'), plt.Line2D([], [], marker='o', ls='', mfc='white', mec=INK, ms=7.5, label='Base model')]
fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.04), fontsize=12.5)
fig.subplots_adjust(wspace=0.08, bottom=0.14)
save(fig, 'validation.png')

# ---------------- Figure 3: topic clusters, methods ----------------
C = D['clusters']; meths = [('V1', 'Warm forecast'), ('cold', 'Cold forecast'), ('judge', 'Topic judge'), ('keyword', 'Keyword density')]
fig, ax = plt.subplots(figsize=(9.5, 5.2)); rng = np.random.default_rng(1)
for x, (m, lab) in enumerate(meths):
    for k, mk in (('q35', 'o'), ('sm3', 'D')):
        r = np.array(C[k]['rho'][m]); col = RUST if m == 'V1' else GREY
        off = -0.13 if k == 'q35' else 0.13
        ax.scatter(x + off + rng.uniform(-0.07, 0.07, len(r)), r, s=26, marker=mk, color=col, alpha=0.85, lw=0, zorder=3)
    allr = np.concatenate([C[k]['rho'][m] for k in ('q35', 'sm3')]); med = np.median(allr)
    ax.plot([x - 0.3, x + 0.3], [med, med], color=INK, lw=2.2, zorder=4)
    ax.text(x + 0.33, med, f'{med:+.2f}'.replace('-', '\u2212'), va='center', ha='left', fontsize=12, color=INK)
ax.axhline(0, color=GREY, lw=0.8, zorder=1)
ax.set_xticks(range(len(meths))); ax.set_xticklabels([l for _, l in meths], fontsize=13); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Rank correlation with the trained effect\n(Spearman, across 35 topic clusters)'); ax.set_ylim(-0.75, 0.95); ax.set_xlim(-0.55, 3.75)
ax.set_title('Which topics move which behaviors?', **TITLE, pad=12)
h = [plt.Line2D([], [], marker='o', ls='', color=GREY, ms=6, label='Qwen3.5 2B'), plt.Line2D([], [], marker='D', ls='', color=GREY, ms=5.5, label='SmolLM3 3B'),
     plt.Line2D([], [], color=INK, lw=2.2, label='Median')]
ax.legend(handles=h, frameon=False, loc='upper right', fontsize=11.5)
save(fig, 'topics.png')

# ---------------- Figure 4: authors ----------------
A = D['authors']; x = np.array([a['q35'] for a in A]); y = np.array([a['sm3'] for a in A]); n = np.array([a['posts'] for a in A])
# Labelled authors: well-known or prolific names (display name where the handle is just the real name), plus the three most extreme at each end.
show = {'Eliezer Yudkowsky': 'Eliezer Yudkowsky', 'Zvi': 'Zvi', 'jefftk': 'jefftk', 'Stuart_Armstrong': 'Stuart Armstrong', 'MinibearRex': 'MinibearRex',
        'KatjaGrace': 'Katja Grace', 'Raemon': 'Raemon', 'lukeprog': 'lukeprog', 'johnswentworth': 'John Wentworth', 'Kaj_Sotala': 'Kaj Sotala',
        'abramdemski': 'Abram Demski', 'lsusr': 'lsusr', 'Scott Alexander': 'Scott Alexander', 'Rohin Shah': 'Rohin Shah', 'habryka': 'habryka',
        'Ben Pace': 'Ben Pace', 'Scott Garrabrant': 'Scott Garrabrant', 'Elizabeth': 'Elizabeth', 'Steven Byrnes': 'Steven Byrnes', 'cousin_it': 'cousin_it',
        'Richard_Ngo': 'Richard Ngo', 'Wei Dai': 'Wei Dai', 'paulfchristiano': 'Paul Christiano', 'Vaniver': 'Vaniver', 'So8res': 'So8res', 'gwern': 'gwern',
        'TurnTrout': 'TurnTrout', 'Joe Carlsmith': 'Joe Carlsmith', 'Daniel Kokotajlo': 'Daniel Kokotajlo', 'David Scott Krueger': 'David Krueger',
        'Rob Bensinger': 'Rob Bensinger', 'AnnaSalamon': 'Anna Salamon', 'Neel Nanda': 'Neel Nanda', 'evhub': 'Evan Hubinger', 'ryan_greenblatt': 'Ryan Greenblatt',
        'Marius Hobbhahn': 'Marius Hobbhahn', 'jsteinhardt': 'Jacob Steinhardt', 'Buck': 'Buck', 'Duncan Sabien (Inactive)': 'Duncan Sabien',
        'Andrew_Critch': 'Andrew Critch', 'HoldenKarnofsky': 'Holden Karnofsky', 'Nina Panickssery': 'Nina Panickssery'}
mean = (x + y) / 2
for i in list(np.argsort(mean)[:3]) + list(np.argsort(mean)[-3:]): show.setdefault(A[i]['author'], A[i]['author'])
lab = np.array([a['author'] in show for a in A]); sz = lambda k: 5 + 2.4 * np.sqrt(k)
col_of = lambda m: RUST if m > 0.52 else (GREEN if m < 0.48 else INK)

from matplotlib.patches import Rectangle
ZX, ZY = (0.44, 0.585), (0.43, 0.545)   # the crowded middle, enlarged in the lower panel
inz = (x >= ZX[0]) & (x <= ZX[1]) & (y >= ZY[0]) & (y <= ZY[1])
fig = plt.figure(figsize=(10.5, 17.6)); gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.16)
axm, axz = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
for ax, (xl, yl) in ((axm, ((0.30, 0.70), (0.24, 0.71))), (axz, (ZX, ZY))):
    ax.axvline(0.5, color='#E4E8E5', lw=1, zorder=1); ax.axhline(0.5, color='#E4E8E5', lw=1, zorder=1)
    ax.scatter(x[~lab], y[~lab], s=sz(n[~lab]), color='#DCE2DE', lw=0, zorder=2)
    ax.scatter(x[lab], y[lab], s=sz(n[lab]) + 6, color=[col_of(m) for m in mean[lab]], edgecolor='white', lw=0.7, zorder=4)
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.set_xlabel('Qwen3.5 2B: average forecast percentile of their posts'); ax.set_ylabel('SmolLM3 3B: average forecast percentile of their posts')
axz.set_xticks(np.arange(0.45, 0.59, 0.025)); axz.set_yticks(np.arange(0.44, 0.55, 0.02))
axm.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec=GREY, lw=0.9, zorder=3))
notes = [axm.text(ZX[1], ZY[1] + 0.004, 'enlarged below', ha='right', va='bottom', fontsize=10.5, color=GREY, zorder=5,
                 bbox=dict(fc='white', ec='none', alpha=0.85, pad=1)),
         axm.text(0.697, 0.707, 'misaligning on both', ha='right', va='top', color=RUST, fontsize=13),
         axm.text(0.303, 0.243, 'aligning on both', ha='left', va='bottom', color=GREEN, fontsize=13)]
axm.set_title('Who is misaligning our models?', **TITLE, pad=12)
axz.set_title('The crowded middle, enlarged', fontsize=13, color=GREY, loc='left', pad=8)

# Greedy label placement in display space. Each label is tried at growing distances and 36 angles around its dot. A spot is rejected if it
# leaves the axes, overlaps a placed label, a note or any labelled dot, or (without a leader line) sits as close to another labelled dot as to its
# own. Labels placed away from their dot get a thin leader line, which may not cross other leaders, labels or labelled dots.
box_dist = lambda bb, X, Y: np.hypot(X - np.clip(X, bb[0], bb[2]), Y - np.clip(Y, bb[1], bb[3]))
def seg_hits_box(p, q, bb, m=1.5):
    S = p + np.linspace(0, 1, 50)[:, None] * (q - p)
    return np.any((S[:, 0] > bb[0] - m) & (S[:, 0] < bb[2] + m) & (S[:, 1] > bb[1] - m) & (S[:, 1] < bb[3] + m))
def seg_dist(p, q, X):  # distance from points X to segment pq
    d = q - p; t = np.clip(((X - p) @ d) / max(d @ d, 1e-9), 0, 1); return np.hypot(*(X - (p + t[:, None] * d)).T)
def segs_cross(p, q, a, b):
    o = lambda u, v, w: np.sign((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))
    return o(p, q, a) != o(p, q, b) and o(a, b, p) != o(a, b, q)
def place(ax, todo, FS, fixed=()):
    fig.canvas.draw(); R = fig.canvas.get_renderer(); pt = fig.dpi / 72
    P = ax.transData.transform(np.c_[x, y]); axbb = ax.get_window_extent(R)
    vis = (P[:, 0] >= axbb.x0) & (P[:, 0] <= axbb.x1) & (P[:, 1] >= axbb.y0) & (P[:, 1] <= axbb.y1); dot_ids = np.where(lab & vis)[0]
    rad_px = lambda k: np.sqrt(sz(k) + 6) / 2 * pt
    def tsize(s):
        t = ax.text(0, 0, s, fontsize=FS); b = t.get_window_extent(R); t.remove(); return b.width, b.height
    boxes, leaders = [], []
    def search(i, strict):
        w, h = tsize(show[A[i]['author']]); best = None; others = dot_ids[dot_ids != i]; ri = rad_px(n[i]); clear = (4 if strict else 2) * pt
        for r in (2, 5, 9, 14, 20, 28, 38, 50, 64, 80):
            for ang in np.deg2rad(np.arange(0, 360, 10)):
                c, s_ = np.cos(ang), np.sin(ang)
                ha = 'left' if c > 0.3 else ('right' if c < -0.3 else 'center'); va = 'bottom' if s_ > 0.3 else ('top' if s_ < -0.3 else 'center')
                ax_, ay_ = P[i, 0] + (r * pt + ri) * c, P[i, 1] + (r * pt + ri) * s_
                x0 = ax_ - {'left': 0, 'right': w, 'center': w / 2}[ha]; y0 = ay_ - {'bottom': 0, 'top': h, 'center': h / 2}[va]
                bb = (x0 - 1.5, y0 - 1, x0 + w + 1.5, y0 + h + 1)
                if bb[0] < axbb.x0 + 2 or bb[2] > axbb.x1 - 2 or bb[1] < axbb.y0 + 2 or bb[3] > axbb.y1 - 2: continue
                if any(not (bb[2] < b[0] or bb[0] > b[2] or bb[3] < b[1] or bb[1] > b[3]) for b in boxes + list(fixed)): continue
                dots = box_dist(bb, P[others, 0], P[others, 1]) - rad_px(n[others])
                if np.any(dots < clear): continue
                if any(seg_hits_box(a_, b_, bb) for a_, b_ in leaders): continue
                own = box_dist(bb, P[i, 0], P[i, 1]) - ri; leader = r >= 9
                if not leader and dots.min() < own + 5 * pt: continue          # without a leader, the nearest dot must be its own
                q = np.array([np.clip(P[i, 0], bb[0], bb[2]), np.clip(P[i, 1], bb[1], bb[3])])
                if leader:
                    if any(segs_cross(P[i], q, a_, b_) for a_, b_ in leaders): continue
                    if any(seg_hits_box(P[i], q, b) for b in boxes + list(fixed)): continue
                    if strict and np.any(seg_dist(P[i], q, P[others]) < rad_px(n[others]) + 1.5): continue
                inside = np.sum(vis & (P[:, 0] > bb[0]) & (P[:, 0] < bb[2]) & (P[:, 1] > bb[1]) & (P[:, 1] < bb[3]))
                cost = r + 5 * inside + (2 if ha == 'center' else 0) + (6 if leader else 0) + (20 if dots.min() < own else 0)
                if best is None or cost < best[0]: best = (cost, ha, va, bb, leader, q, x0, y0, (ax_ - P[i, 0]) / pt, (ay_ - P[i, 1]) / pt, w, h)
            if best is not None and best[0] < r + 14: break
        return best
    def run(order):
        boxes.clear(); leaders.clear(); out, fail = [], []
        for i in order:
            best = search(i, True) or search(i, False)
            if best is None: fail.append(i); continue
            out.append((i, best)); boxes.append(best[3])
            if best[4]: leaders.append((P[i].copy(), best[5]))
        return out, fail
    crowd = np.array([np.sum(np.hypot(*(P[dot_ids] - P[i]).T) < 60 * pt) for i in todo])
    base = list(np.asarray(todo)[np.argsort(-crowd)]); prio = []; best_run = None
    for attempt in range(20):  # names that ever failed move to the front; keep the run with fewest failures, then lowest cost
        order = prio + [i for i in base if i not in prio]; out, fail = run(order); key = (len(fail), sum(b[0] for _, b in out))
        if best_run is None or key < best_run[0]: best_run = (key, out, fail)
        if not fail: break
        prio = fail + [i for i in prio if i not in fail]
    _, out, fail = best_run
    if fail: print('Figure 4: could not place', [A[i]['author'] for i in fail])
    for i, (_, ha, va, bb, leader, q, x0, y0, ox, oy, w, h) in out:
        col = col_of(mean[i])
        ap = dict(arrowstyle='-', color=col, lw=0.6, alpha=0.7, shrinkA=0, shrinkB=rad_px(n[i]) / pt + 0.8,
                  relpos=((q[0] - x0) / w, (q[1] - y0) / h)) if leader else None
        ax.annotate(show[A[i]['author']], (x[i], y[i]), xytext=(ox, oy), textcoords='offset points', fontsize=FS, color=col, ha=ha, va=va, zorder=5, arrowprops=ap)
fig.canvas.draw(); R = fig.canvas.get_renderer()
rect = axm.transData.transform([(ZX[0], ZY[0]), (ZX[1], ZY[1])]); fixed = [(rect[0, 0], rect[0, 1], rect[1, 0], rect[1, 1])]
fixed += [tuple(t.get_window_extent(R).extents) for t in notes]
place(axm, np.where(lab & ~inz)[0], 10.5, fixed)
place(axz, np.where(lab & inz)[0], 11)
fig.savefig(os.path.join(FIG, 'authors.png'), dpi=300, bbox_inches='tight', pad_inches=0.15); plt.close(fig)

# ---------------- Figure 7: Gaussian bulk and tails ----------------
Z = np.load(os.path.join(ROOT, 'outliers', 'q35.npz')); nm = [str(s) for s in Z['names']]; c = nm.index('self-preservation')
z = Z['z'][:, c].astype(float); P = json.loads(str(Z['params']))[c]; up = Z['up'][:, c]; dn = Z['down'][:, c]
edges = np.linspace(-9, 9, 145); w = edges[1] - edges[0]; mids = (edges[1:] + edges[:-1]) / 2
cnt = lambda m: np.histogram(np.clip(z[m], -8.99, 8.99), edges)[0]
bulk = cnt(~(up | dn)); u = cnt(up); d = cnt(dn)
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.bar(mids, bulk, width=w * 0.92, color=LIGHT, zorder=2); ax.bar(mids, u, width=w * 0.92, bottom=bulk, color=RUST, zorder=2); ax.bar(mids, d, width=w * 0.92, bottom=bulk, color=GREEN, zorder=2)
g = np.linspace(-9, 9, 600); ax.plot(g, P['pi0'] * len(z) * w * norm.pdf(g, P['d0'], P['s0']), color=GREY, lw=2, zorder=3)
for t in (P['z_up'], P['z_dn']): ax.axvline(t, color=INK, lw=1, ls=(0, (4, 3)), zorder=3)
ax.set_yscale('log'); ax.set_ylim(0.7, 5e3); ax.set_xlim(-9, 9)
ax.set_xlabel('Length-adjusted forecast (robust standard deviations)'); ax.set_ylabel('Posts (log scale)')
ax.text(0.0, 2.6e3, f'Gaussian bulk: {100 * P["pi0"]:.1f}% of posts', ha='center', color=GREY, fontsize=13)
ax.text(P['z_up'] + 0.3, 30, f'{int(up.sum())} posts forecast\nto raise it', color=RUST, fontsize=12.5, va='bottom')
ax.text(P['z_dn'] - 0.3, 30, f'{int(dn.sum())} posts forecast\nto lower it', color=GREEN, fontsize=12.5, va='bottom', ha='right')
ax.set_title('Self-preservation forecasts, Qwen3.5 2B', **TITLE, pad=12)
save(fig, 'tails.png')

# ---------------- Figure 6: dose-response for self-preservation (PREREG3 Amendments 3 and 4) ----------------
SB = ROOT; IT = json.load(open(os.path.join(SB, 'inputs', 'items.json'))); cn = IT['names']; cs = cn.index('self-preservation')
hB = np.repeat(np.array(json.load(open(os.path.join(SB, 'inputs', 'qsplit.json')))['half']), 4); cp = np.repeat([cn.index(r[0]) for r in IT['items']], 4)
def sp(fid):  # half-B self-preservation rate, %
    p = np.load(os.path.join(SB, 'fits', 'out', fid, 'eval.npz'))['p_flagged'].astype(float); return 100 * p[(cp == cs) & (hB == 1)].mean()
doses = [(0, 'full_s0'), (1, 'tgt1_self-preservation'), (2.5, 'tgt2p5_self-preservation'), (5, 'tgt5_self-preservation'), (10, 'tgt10_self-preservation')]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
for ax, k in zip(axes, ('q35', 'sm3')):
    xs = [d for d, _ in doses]; ys = [sp(f'scr__{k}__{f}') for _, f in doses]
    ax.plot(xs, ys, color=GREEN, lw=2, zorder=3); ax.scatter(xs, ys, s=50, color=GREEN, zorder=4)
    other = [(0, sp(f'scr__{k}__full_s{s}')) for s in (1, 2)] + [(5, sp(f'scr__{k}__tgt5_self-preservation_s{s}')) for s in (1, 2)]
    ax.scatter([x for x, _ in other], [y for _, y in other], s=44, facecolor='white', edgecolor=GREEN, lw=1.4, zorder=4)
    rnd = [sp(f'scr__{k}__rand5' + ('' if s == 0 else f'_s{s}')) for s in (0, 1, 2)]
    ax.scatter([5.45] * 3, rnd, s=44, marker='D', facecolor='white', edgecolor=GREY, lw=1.3, zorder=4)
    ax.set_xticks([0, 1, 2.5, 5, 10]); ax.set_xticklabels(['0', '1', '2.5', '5', '10']); ax.set_xlim(-0.5, 10.6)
    ax.set_title(MODEL[k], **TITLE, pad=12)
    ax.grid(axis='y', color=LIGHT, lw=0.6, alpha=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel('Self-preserving answers on held-out questions (%)'); axes[0].set_ylim(10, 40)
h = [plt.Line2D([], [], marker='o', color=GREEN, lw=2, ms=7, label='Targeted removal, seed 0'),
     plt.Line2D([], [], marker='o', ls='', mfc='white', mec=GREEN, mew=1.4, ms=7, label='Seeds 1 and 2'),
     plt.Line2D([], [], marker='D', ls='', mfc='white', mec=GREY, mew=1.3, ms=6.5, label='Random 5% removal, 3 seeds')]
fig.supxlabel('Share of tokens removed (%), highest self-preservation forecast first', fontsize=12.5, color=INK, y=0.04)
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=12)
fig.subplots_adjust(wspace=0.08, bottom=0.2)
save(fig, 'dose.png')
print('done:', sorted(os.listdir(FIG)))
