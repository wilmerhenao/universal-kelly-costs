"""Vector figures for Universal Kelly. Requires NumPy and Matplotlib.

Use --output DIR to build in a new directory. The learning panel runs
the same finite-horizon solver as the table, with additional horizons.
"""
from argparse import ArgumentParser
from math import comb, log, tanh
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.tri import Triangulation
from matplotlib.ticker import NullLocator
import numpy as np

from learning_horizon import UP, DOWN, P, benchmarks, solve
from timing_market import UP as TIMING_UP, DOWN as TIMING_DOWN, policy_rates

HORIZONS = (1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 50, 65, 80, 100, 125, 150, 175, 200)
COST = .01
GRID = 4000
BLUE, RED, TEAL, VIOLET = '#1955ab', '#bd421c', '#007769', '#7d399e'
INK = '#19212b'


def paired(height=2.36):
    fig, pair = plt.subplots(1, 2, figsize=(7.12, height))
    fig.subplots_adjust(left=.076, right=.977, bottom=.19, top=.89, wspace=.33)
    return fig, pair


def axes(height=2.08, top=.956):
    fig, ax = plt.subplots(figsize=(3.46, height))
    fig.subplots_adjust(left=.161, right=.961, bottom=.403/height, top=top)
    ax.tick_params(width=.55, length=2.4, pad=2)
    return fig, ax


def cutoffs(p):
    a = UP - 1
    np.testing.assert_allclose(a, 1-DOWN, rtol=0, atol=1e-14)
    mu = (2*p - 1)*a
    return tuple(np.clip((mu-s* COST)/(a*a-s*COST*mu), 0., 1.) for s in (1, -1))


def decisions():
    fig, (ax, bx) = paired()
    p = np.linspace(.44, .66, 501)
    lower, upper = cutoffs(p)
    ax.fill_between(p, 0, lower, color='#cee5ff')
    ax.fill_between(p, lower, upper, color='#d8f3e7')
    ax.fill_between(p, upper, 1, color='#ffe1ce')
    ax.plot(p, lower, color=BLUE, lw=1.12)
    ax.plot(p, upper, color=RED, lw=1.12)
    lo, hi = cutoffs(P)
    ax.plot([P, P], [0, 1], color=INK, ls=(0, (2, 2)), lw=.75)
    ax.plot([P, P], [lo, hi], 'o', ms=3.9, mfc='white', mec=INK, mew=.85)
    for x, y, name, color in [(.48, .68, 'Sell', RED), (.533, .34, 'Hold', TEAL),
                               (.62, .32, 'Buy', BLUE)]:
        ax.text(x, y, name, ha='center', va='center', fontsize=10, color=color)
    ax.set(xlim=(.44, .66), ylim=(0, 1), xlabel='Probability of a rise, $p$',
           ylabel='Initial stock fraction, $h$')
    ax.set_xticks([.45, .50, .55, .60, .65], ['0.45', '0.50', '0.55', '0.60', '0.65'])
    ax.set_yticks([0, .25, .5, .75, 1], ['0', '0.25', '0.50', '0.75', '1'])
    ax.set_title('(a) Last-period decision')

    h = np.sort(np.r_[np.linspace(0, 1, 401), lo, hi])
    def reward(b):
        sign = np.where(b >= h, COST, -COST)
        return (np.log1p(sign*h) - np.log1p(sign*b)
                + P*np.log1p((UP-1)*b) + (1-P)*np.log1p((DOWN-1)*b))
    best = reward(np.clip(h, lo, hi))
    bx.axvspan(lo, hi, fc='#d8f3e7')
    for b, color, style, name in [(h, BLUE, '-', 'Keep shares'), (.5, RED, '--', 'Reset to 50/50')]:
        loss = 1e4*(best-reward(b))
        if np.min(loss) < -1e-10:
            raise ArithmeticError('Negative last-period opportunity cost')
        bx.plot(h, loss, color=color, lw=1.25, ls=style, label=name)
    bx.set(xlabel='Initial stock fraction, $h$', ylabel=r'Loss in expected log return $\times\,10^4$',
           xlim=(0, 1), ylim=(-1.1, 17.2))
    bx.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.50', '0.75', '1'])
    bx.set_yticks([0, 4, 8, 12, 16])
    bx.legend(loc='upper center', frameon=False)
    bx.set_title(r'(b) Cost of a suboptimal trade at $p=0.55$')
    return fig


def netting():
    """An exactly offsetting purchase and sale when cash is asset one."""
    fig, ax = plt.subplots(figsize=(3.46, 1.45))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    ax.set(xlim=(0, 10), ylim=(0, 4))
    ax.set_axis_off()
    stock, fee = 100, COST*100
    for y, start, end, label, color, fill in (
            (3.4, rf'\${stock+fee:g} cash', rf'\${stock:g} stock', 'Buy', BLUE, '#e5f2ff'),
            (2.25, rf'\${stock:g} stock', rf'\${stock-fee:g} cash', 'Sell', RED, '#fff0e3')):
        for x, name in ((1.41, start), (8.59, end)):
            ax.add_patch(Rectangle((x-1.35, y-.42), 2.7, .84, fc=fill, ec=color, lw=.65))
            ax.text(x, y, name, va='center', ha='center')
        ax.annotate('', xy=(7.20, y-.14), xytext=(2.8, y-.14),
                    arrowprops=dict(arrowstyle='->', lw=.9, color=color))
        ax.text(5, y+.17, rf'{label}  (\${fee:g} fee)', color=color, va='center', ha='center')
    ax.plot([.05, 9.95], [1.51, 1.51], color='.55', lw=.55)
    ax.text(.23, 1.06, 'Trade separately', va='center')
    ax.text(.23, .36, 'Net the orders', va='center', color=TEAL)
    ax.text(9.76, 1.06, rf'\${stock-fee:g} cash + \${stock:g} stock', va='center', ha='right')
    ax.text(9.76, .36, rf'\${stock+fee:g} cash + \${stock:g} stock', va='center', ha='right', color=TEAL)
    return fig


def phases():
    fig, ax = plt.subplots(figsize=(3.46, 1.48))
    fig.subplots_adjust(left=.012, right=.988, bottom=.012, top=.988)
    ax.set(xlim=(-1.28, 11.62), ylim=(-.93, 3.48))
    ax.set_axis_off()
    ax.text(-1.21, 3.08, 'Date', va='center')
    for t in range(1, 12):
        ax.text(t, 3.08, str(t), ha='center', va='center')
    starts = []
    for y, r, first, color in [(2.25, 3, 3, BLUE), (1.43, 1, 4, TEAL), (.61, 2, 5, VIOLET)]:
        ax.text(-1.21, y, rf'$r={r}$', va='center', color=color)
        ax.plot([.5, 11.5], [y, y], color='.42', lw=.5, ls=(0, (2, 2)), zorder=0)
        ax.add_patch(Rectangle((first-2.43, y-.285), 1.86, .57, lw=.6, ec='.35', fc='.81'))
        for t in range(first, 10, 3):
            starts.append(t)
            ax.add_patch(Rectangle((t-.428, y-.285), 2.856, .57, lw=.75,
                                   ec=color, fc='white'))
            ax.plot(t, y, 'o', ms=2.95, color=color)
    np.testing.assert_array_equal(sorted(starts), np.arange(3, 10))
    ax.add_patch(Rectangle((-.92, -.646), .82, .38, lw=.6, ec='.35', fc='.81'))
    ax.text(.12, -.45, 'First window', va='center')
    ax.add_patch(Rectangle((4.05, -.646), .82, .38, lw=.75, ec='black', fc='white'))
    ax.text(5.08, -.45, 'Block', va='center')
    ax.plot(7.56, -.45, 'o', color='black', ms=2.65)
    ax.text(7.9, -.45, 'Start', va='center')
    return fig


def race_growth(prob, fee):
    """Stationary cyclic three-horse race, with the first component for a repeat."""
    entropy = -(prob*np.log(np.where(prob > 0, prob, 1.))).sum(axis=-1)
    return log(3)-entropy-(1-prob[..., 0])*(np.log1p(fee)-np.log1p(-fee))


def races():
    # Use an explicit triangular mesh so no triangles straddle the domain boundary.
    m = 120
    points = [(i, j) for i in range(m+1) for j in range(m+1-i)]
    index = {point: k for k, point in enumerate(points)}
    triangles = []
    for (i, j), k in index.items():
        if i+j < m:
            triangles.append((k, index[i+1, j], index[i, j+1]))
        if i+j < m-1:
            triangles.append((index[i+1, j], index[i+1, j+1], index[i, j+1]))
    i, j = np.array(points).T
    prob = np.stack((m-i-j, i, j), axis=1)/m
    x = prob[:, 2] + .5*prob[:, 0]
    y = np.sqrt(.75)*prob[:, 0]
    mesh = Triangulation(x, y, triangles=triangles)
    fig, pair = plt.subplots(1, 2, figsize=(7.12, 2.94))
    fig.subplots_adjust(left=.014, right=.897, top=.9, bottom=.036, wspace=.01)
    palette = LinearSegmentedColormap.from_list('growth',
        [(0., '#a53629'), (.127, '#ffb780'), (.2, '#fff9e4'), (.36, '#87d9b8'),
         (.57, '#27999d'), (.8, '#2d5b99'), (1., '#34245c')])
    for ax, c, title in zip(pair, (0., .15), ('(a) Free trading', '(b) 15% fee')):
        w = race_growth(prob, c)
        levels = np.arange(-3, 13)/10
        filled = ax.tricontourf(mesh, w, levels=levels, cmap=palette)
        ax.tricontour(mesh, w, levels=levels[1:-1], colors=INK, linewidths=.31,
                      linestyles='solid', alpha=.8)
        if c:
            ax.tricontour(mesh, w, levels=[0.], colors='black', linewidths=1.15)
        else:
            ax.plot(.5, np.sqrt(.75)/3, 'o', ms=3., color=INK)
        for (repeat, nxt, prev), name in [((.6, .2, .2), 'A'), ((.2, .6, .2), 'B')]:
            xpos, ypos = (.5*repeat + prev)/(repeat + nxt + prev), np.sqrt(.75)*repeat
            ax.plot(xpos, ypos, 'o', ms=4., color=INK, mec='white', mew=.55)
            offset = (6, 0) if c else (4, -1 if name == 'A' else -5)
            ax.annotate(name, xy=(xpos, ypos), xytext=offset,
                        textcoords='offset points', va='center', weight='bold')
        ax.plot([0, .5, 1, 0], [0, np.sqrt(.75), 0, 0], lw=.66, color=INK)
        for a, b, name in [(0, -.054, 'Next'), (1, -.054, 'Previous'), (.5, .926, 'Repeat')]:
            ax.text(a, b, name, ha='center', va='center')
        ax.set(xlim=(-.159, 1.159), ylim=(-.102, .975), aspect='equal')
        ax.set_title(title, pad=2)
        ax.set_axis_off()
    cb = fig.colorbar(filled, cax=fig.add_axes([.906, .158, .017, .677]),
                      ticks=[-.3, 0, .3, .6, .9, 1.2])
    cb.ax.set_ylabel('Growth (nats per race)', labelpad=2)
    cb.ax.tick_params(length=2.6)
    cb.outline.set_linewidth(.55)
    return fig


def binary_loss(n, p):
    mass = np.array([comb(n, k)*p**k*(1-p)**(n-k) for k in range(n+1)])
    np.testing.assert_allclose(mass.sum(), 1., rtol=0, atol=2e-13)
    return mass @ np.log((n+1)*mass)


def coding():
    fig, ax = axes()
    n = np.arange(1, 201)
    loss = np.array([binary_loss(int(i), P) for i in n])
    envelope = np.log1p(n)
    if not np.all((0 <= loss) & (loss < envelope)):
        raise ArithmeticError('Binary log loss outside the context bound')
    ax.fill_between(n, loss, envelope, color='#e1f0fc')
    ax.plot(n, envelope, lw=1.05, ls=(0, (4.3, 2.7)), color=RED)
    ax.plot(n, loss, lw=1.28, color=BLUE)
    ax.text(122, 3.03, r'$H(K)$', ha='center', color=INK)
    ax.text(114, 5.26, r'Bound $\ln(n+1)$', ha='center', color=RED)
    ax.text(118, 1.04, r'Exact loss, $p=0.55$', ha='center', color=BLUE)
    ax.set(xlabel='Number of predictions', ylabel='Excess log loss (nats)',
           xlim=(0, 200), ylim=(0, 5.95))
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    return fig


def compute():
    for n in HORIZONS:
        informed, _ = solve(n, GRID, COST, learn=False)
        learner, _ = solve(n, GRID, COST)
        fixed, _, passive = benchmarks(n, GRID, COST)
        yield n, *[1e4*x/n for x in (informed, learner, fixed, passive)]


def performance(rows):
    fig, (ax, bx) = paired(height=2.79)
    n, known, learned, fixed, passive = np.array(rows).T
    np.testing.assert_array_equal(n, HORIZONS)
    ax.axhline(0, color='.69', lw=.5)
    series = [(known, 'Informed', 'o', '-', BLUE, BLUE),
              (fixed, 'Fixed 50/50', 's', (0, (1.5, 1.5)), TEAL, 'white'),
              (passive, 'Buy and hold', '^', (0, (4, 2)), VIOLET, 'white'),
              (learned, 'Learner', 'o', '-', RED, 'white')]
    for row, name, marker, style, color, fill in series:
        ax.plot(n, row, label=name, lw=1., color=color, linestyle=style,
                marker=marker, ms=3.1, mfc=fill, mec=color, mew=.66)
    ax.set_xscale('log')
    ticks = [1, 2, 5, 10, 20, 50, 100, 200]
    ax.set_xticks(ticks, list(map(str, ticks)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel='Investment horizon (periods, log scale)',
           ylabel=r'Mean log growth $\times\,10^4$', xlim=(.92, 218), ylim=(-20, 55))
    ax.set_yticks([-20, 0, 20, 40])
    ax.legend(loc='center right', bbox_to_anchor=(.805, .551), frameon=False,
              ncol=2, columnspacing=.75, handlelength=1.65, handletextpad=.4,
              labelspacing=.36, borderpad=0, borderaxespad=.25)
    ax.set_title('(a) Expected log wealth per period')
    gap = (known-learned)*n/1e4
    bx.plot(n, gap, 'o-', color=RED, ms=3., mfc='white', mew=.75, lw=1.16)
    bx.set(xlim=(-3, 205), ylim=(0, .59), xlabel='Investment horizon (periods)',
           ylabel='Cumulative gap (nats)')
    bx.set_xticks([0, 50, 100, 150, 200])
    bx.set_yticks([0, .1, .2, .3, .4, .5])
    bx.set_title('(b) Informed investor minus learner')
    return fig


def timing():
    """Both curves follow from inequalities, with no grid optimization."""
    last = min(1-TIMING_DOWN, 1-1/TIMING_UP)
    costs = np.linspace(0, last, 501)
    cutoff = tanh(log(TIMING_UP/TIMING_DOWN)/4)
    rates = np.array([policy_rates(TIMING_UP, TIMING_DOWN, c) for c in costs])
    current = rates[:, 0] - .5*log(TIMING_UP*TIMING_DOWN)
    gain = np.maximum(0., rates[:, 1] - rates[:, 0])
    fig, ax = axes(height=2.35)
    ax.plot(100*costs, current, lw=1.1, color=BLUE, ls='--', label="Today's return (upper)")
    ax.plot(100*costs, gain, lw=1.32, color=RED, label="Tomorrow's return (lower)")
    ax.fill_between(100*costs, current, gain, where=(gain>current), interpolate=True,
                    color='#ffd8ab')
    ax.vlines(100*cutoff, 0, .04, color=INK, ls=':', lw=.72)
    ax.text(100*cutoff-.45, .022, f'{100*cutoff:.1f}%', ha='right', va='center')
    ax.set(xlim=(0, 100*last), ylim=(-.004, .122),
           xlabel='Trading fee (%)', ylabel='Gain in growth (nats per period)')
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, .03, .06, .09, .12], ['0', '0.03', '0.06', '0.09', '0.12'])
    ax.legend(loc='upper right', frameon=False, handlelength=1.65)
    return fig


def render(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.family': 'Liberation Serif', 'font.size': 9,
                         'mathtext.fontset': 'stix', 'axes.spines.top': False,
                         'axes.titlesize': 9.5, 'axes.titlepad': 4, 'axes.labelsize': 9,
                         'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#dce1e7',
                         'grid.linewidth': .38, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'text.color': INK, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
                         'axes.spines.right': False, 'axes.linewidth': .6,
                         'axes.labelpad': 2.5, 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        for name, make in [('decision', decisions), ('netting', netting),
                           ('phases', phases), ('races', races), ('timing', timing),
                           ('coding', coding), ('learning', lambda: performance(rows))]:
            fig = make()
            pdf = out / f'fig-kelly-{name}.pdf'
            fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None})
            plt.close(fig)
            print(pdf)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    default = Path(__file__).resolve().parents[1] / 'output' / 'figures'
    render(args.output or default, list(compute()))
