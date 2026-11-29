"""Measurement R2, Figure 1, version 3: polish pass on v2 (two data streams), component by component.

Changes from v2:
- composition: UK blocks top left (the fold loop ends on them), external blocks in a short tube bottom left; the
  two streams split at a plain junction instead of a clock-like glyph; stream key beside the UK input;
- calibration: six named pipeline chips (CF1 and EPA fixed, grey; OLS, Ridge, RF, HGB fitted, orange);
- features: a labelled feature-builder trapezoid and lettered I/E/P/A squares;
- conformity check: calibrated-vs-reference scatter inside a green acceptance wedge, four checks;
- the conformity HGB is the hero bowtie; the frozen copy in the bottom band is the same bowtie with an ice badge,
  fed by the same chips and features;
- evaluation arrows carry small badges (ROC curve, products, queue).
Usage: python build_fig1_v3.py <out.svg>
"""
import json
import math
import sys
from pathlib import Path

import figkit as K
from figkit import *  # noqa: F401,F403

HERE = Path(__file__).resolve().parent
THUMBS = json.loads((HERE.parent / 'source_data/thumbnails.json').read_text(encoding='utf-8'))
K.set_meta('ConformityGate: two data streams, frozen scoring and review',
           'Measurement Figure 1 (v3). Top: UK development; each UK block splits into a sensor stream and a reference '
           'stream; six calibration pipelines (two fixed, four fitted on training groups) give candidate products whose '
           'features exclude the assessment reference; the reference gives conformity labels; the two streams meet only '
           'in the conformity histogram-gradient-boosting model, rotated over five outer folds. Bottom: frozen UK fits '
           'score Indian (exploratory) and U.S. candidates while the reference is locked; the top score per block '
           'nominates one product; nominated products form a review queue; the reference is opened after scoring to '
           'evaluate candidate ranking, product yield and review precision; three uses of the queue.')

SENSOR, REFER = C[3], O[2]
LOOP_Y = 5.0
TB = (12.0, 118.0)
BB = (128.0, 278.0)
BLUE = (66.0, 344.0)
PINK = (66.0, 344.0)
RIGHT = (350.0, 468.0)
TUBE = (2.0, 60.0)
BLUE_FILL, BLUE_EDGE = '#E5EEFA', '#7C9DD6'
PINK_FILL, PINK_EDGE = '#FDEEED', '#D0585B'
PEACH_FILL, PEACH_EDGE = '#FCEBD9', '#E2A674'
FAT_BLUE = '#7394D1'
FITTED_FILL = grad('#FFF1E4', O[1])
FIXED_FILL = grad('#F7F6F4', N[1])
FROZEN_FILL = grad('#F4FAFE', '#D3E9F5')
FEATURES = [('I', N[3], 'identity', WHITE), ('E', G[2], 'context', WHITE), ('P', C[2], 'predictions', WHITE),
            ('A', O[1], 'prior audit', INK)]
PIPES = [('CF1', 'fixed'), ('EPA', 'fixed'), ('OLS', 'fit'), ('Ridge', 'fit'), ('RF', 'fit'), ('HGB', 'fit')]


# ------------------------------------------------------------------ glyphs
def junction(x, y):
    circle(x, y, 1.9, INK)


def stream_key(x, y, color, label, lim):
    arrow([(x, y), (x + 11.0, y)], color, 1.1, 2.6)
    text(label, x + 14.0, y + 2.3, 6.5, INK, 'start', 'cr', limit=lim)


def pipeline_module(x0, y0, frozen=False):
    """Six named calibration pipelines, two columns by three rows."""
    w, h, cw, chh, gx, gy = 48.0, 32.0, 20.6, 8.2, 2.0, 1.9
    module(x0, y0, x0 + w, y0 + h, FROZEN_FILL if frozen else grad(WHITE, '#F3F6FB'), r=2.8,
           bg=PINK_FILL if frozen else BLUE_FILL)
    for k, (name, kind) in enumerate(PIPES):
        col, row = k % 2, k // 2
        cx0 = x0 + 2.4 + col * (cw + gx)
        cy0 = y0 + 2.6 + row * (chh + gy)
        fill = FROZEN_FILL if frozen else (FIXED_FILL if kind == 'fixed' else FITTED_FILL)
        edge = '#7FB6D6' if frozen else (N[3] if kind == 'fixed' else O[3])
        rect(cx0, cy0, cw, chh, fill, edge, r=1.6, sw=0.7)
        text(name, cx0 + cw / 2, cy0 + chh / 2 + 2.25, 6.5, INK, 'middle', 'cr')
    return x0 + w, y0 + h


def card_deck(x, y, w, h, tops, n=3, step=2.2):
    for k in reversed(range(n)):
        ox, oy = x + k * step, y - k * step
        rect(ox + 0.6, oy + 0.9, w, h, mix(BLUE_FILL, 0.12, SHADE), 'none', r=2.2)
        rect(ox, oy, w, h, grad(WHITE, '#F2F7FC'), INK, r=2.2, sw=0.8)
        rect(ox + 1.4, oy + 1.4, w - 2.8, 1.8, tops[k], 'none', r=0.8)
    pts = [0.62, 0.3, 0.5, 0.2, 0.46, 0.28, 0.58, 0.38]
    line([(x + 2.2 + i * (w - 4.4) / (len(pts) - 1), y + 4.4 + v * (h - 6.6)) for i, v in enumerate(pts)], SENSOR, 0.75)


def feature_builder(x0, x1, cy, h0, h1, frozen=False):
    poly([(x0, cy - h0 / 2), (x1, cy - h1 / 2), (x1, cy + h1 / 2), (x0, cy + h0 / 2)],
         FROZEN_FILL if frozen else grad(C[0], mix(C[1], 0.35)), INK, 1.0)
    text('features', x0 + 7.4, cy, 6.5, INK, 'middle', 'cr', rotate=-90)


def feature_stack(x, cy, size=7.0, gap=1.1, w=9.0):
    total = 4 * size + 3 * gap
    for k, (letter, color, _, ink) in enumerate(FEATURES):
        y = cy - total / 2 + k * (size + gap)
        rect(x, y, w, size, color, INK, r=1.2, sw=0.6)
        text(letter, x + w / 2, y + size / 2 + 2.3, 6.5, ink, 'middle', 'cr')
    return cy - total / 2, cy + total / 2


def acceptance_check(x0, y0, x1, y1):
    """Calibrated vs reference daily means inside the acceptance wedge, then the four limits."""
    module(x0, y0, x1, y1, grad(WHITE, '#FBEFE4'), r=2.6, bg=BLUE_FILL)
    px0, py1, pw, ph = x0 + 4.2, y1 - 3.6, 24.0, y1 - y0 - 7.4
    ox, oy = px0, py1
    poly([(ox, oy), (ox + pw, oy - pw * 0.62), (ox + pw, oy - ph), (ox + ph / 1.32, oy - ph)], mix(G[0], 0.2), 'none')
    line([(ox, oy), (ox + pw, oy - pw * 0.62)], G[2], 0.45)
    line([(ox, oy), (ox + ph / 1.32, oy - ph)], G[2], 0.45)
    line([(ox, oy - ph), (ox, oy), (ox + pw, oy)], INK, 0.55)
    line([(ox + 1.0, oy - 1.4), (ox + pw - 1.0, oy - ph + 2.0)], O[3], 0.75)
    for u, v in ((0.16, 0.2), (0.28, 0.33), (0.4, 0.38), (0.52, 0.55), (0.64, 0.6), (0.76, 0.76), (0.88, 0.83)):
        circle(ox + u * pw, oy - v * ph, 0.85, SENSOR)
    gx = px0 + pw + 6.4
    for i in range(2):
        for j in range(2):
            check_badge(gx + j * 8.0, y0 + 7.6 + i * 9.2, 2.6)


def bowtie_model(x0, x1, y0, y1, pinch, frozen=False):
    xm = (x0 + x1) / 2
    d = (f'M {x0:.2f},{y0:.2f} Q {xm:.2f},{y0 + pinch:.2f} {x1:.2f},{y0:.2f} L {x1:.2f},{y1:.2f} '
         f'Q {xm:.2f},{y1 - pinch:.2f} {x0:.2f},{y1:.2f} Z')
    path(d.replace(f'M {x0:.2f},{y0:.2f}', f'M {x0 + 1.4:.2f},{y0 + 2.0:.2f}', 1), mix(PINK_FILL if frozen else BLUE_FILL, 0.1, SHADE))
    stops = ['#E3F4FB', '#C6E7F5', '#A7D8EE'] if not frozen else ['#EEF6FB', '#D8ECF6', '#C2E0F0']
    path(d, gradn(stops, True), INK, 1.15)
    path(f'M {x0 + 2.2:.2f},{y0 + 3.0:.2f} Q {xm:.2f},{y0 + pinch + 1.6:.2f} {x1 - 2.2:.2f},{y0 + 3.0:.2f}', 'none', WHITE, 0.9)


def crown(cx, cy, s=1.0):
    pts = [(cx - 3.8 * s, cy + 2.6 * s), (cx - 3.8 * s, cy - 1.8 * s), (cx - 1.9 * s, cy + 0.1 * s), (cx, cy - 3.0 * s),
           (cx + 1.9 * s, cy + 0.1 * s), (cx + 3.8 * s, cy - 1.8 * s), (cx + 3.8 * s, cy + 2.6 * s)]
    poly(pts, grad('#FFE58F', '#F2B33D'), INK, 0.6)
    for px, py in pts[1:6:2]:
        circle(px, py, 0.75 * s, '#FFF3C4', INK, 0.4)


def badge_frame(cx, cy, r=5.4):
    rect(cx - r + 0.5, cy - r + 0.8, 2 * r, 2 * r, mix(PINK_FILL, 0.12, SHADE), 'none', r=2.0)
    rect(cx - r, cy - r, 2 * r, 2 * r, WHITE, INK, r=2.0, sw=0.7)


def roc_badge(cx, cy):
    badge_frame(cx, cy)
    x0, y0, s = cx - 3.6, cy + 3.6, 7.2
    line([(x0, y0 - s), (x0, y0), (x0 + s, y0)], INK, 0.45)
    line([(x0, y0), (x0 + s, y0 - s)], N[2], 0.4)
    path(f'M {x0:.2f},{y0:.2f} C {x0 + 0.4:.2f},{y0 - 5.6:.2f} {x0 + 2.0:.2f},{y0 - 6.8:.2f} {x0 + s:.2f},{y0 - s:.2f}',
         'none', C[3], 0.8)


def yield_badge(cx, cy):
    badge_frame(cx, cy)
    for k, fill in enumerate((O[2], O[2], WHITE)):
        rect(cx - 3.8 + k * 2.7, cy - 1.4 - (k % 2) * 0.0, 2.2, 4.8, fill, INK, r=0.5, sw=0.4)
    line([(cx - 4.0, cy + 3.9), (cx + 4.0, cy + 3.9)], INK, 0.45)


def queue_badge(cx, cy):
    badge_frame(cx, cy)
    for k, length in enumerate((6.0, 4.6, 3.2)):
        rect(cx - 3.6, cy - 3.4 + k * 2.6, length, 1.6, C[2] if k == 0 else C[1], 'none', r=0.5)
    circle(cx + 2.0, cy + 1.2, 1.7, 'none', INK, 0.55)
    line([(cx + 3.2, cy + 2.4), (cx + 4.2, cy + 3.4)], INK, 0.7)


with group('background'):
    rect(0, 0, W, H, WHITE)

# ================================================================== top left: UK blocks (input)
S_Y, R_Y = 46.0, 100.0
with group('uk_input'):
    text('UK blocks', 30.0, 23.2, 6.5, INK, 'middle', 'cr')
    database(54.0, 21.0, 0.92)
    folder_frame(6.0, 31.0, 52.0, 30.0, G[3], tab=13.0, th=2.6, sw=1.25, fill=mix(G[3], 0.9))
    mini_trace(9.6, 38.4, 44.8, 19.4, THUMBS['UK'], SENSOR)
    text('UK · 11 groups', 32.0, 69.6, 6.5, G[3], 'middle', 'cr')
    stream_key(10.0, 86.0, SENSOR, 'sensor', (2.0, 62.0))
    stream_key(10.0, 98.0, REFER, 'reference', (2.0, 62.0))

# ================================================================== top band: UK development
with group('development_region'):
    region(*BLUE, *TB, BLUE_FILL, BLUE_EDGE)
    tb = text('UK Development under Group Isolation', 212.0, 25.4, 8.4, INK, 'middle', 'cr', limit=BLUE)
    fold_icon(tb[0] - 9.6, 22.4, 1.0)
with group('uk_split'):
    line([(58.4, S_Y), (72.0, S_Y)], INK, 1.1)
    junction(72.0, S_Y)
    arrow([(72.0, S_Y), (77.6, S_Y)], SENSOR, 1.1, 2.8)
    arrow([(72.0, S_Y), (72.0, R_Y), (151.6, R_Y)], REFER, 1.1, 3.0)
with group('calibration'):
    PX0 = 78.0
    px1, py1 = pipeline_module(PX0, 30.0)
    flame(px1 - 1.4, 30.6, 0.78)
    FITX = 102.0
    circle(FITX, R_Y, 1.3, REFER)
    arrow([(FITX, R_Y), (FITX, py1 + 0.4)], REFER, 1.1, 3.0)
    text('fit', FITX + 3.6, 82.0, 6.5, O[3], 'start', 'cr')
with group('candidates_and_features'):
    arrow([(px1 + 0.4, S_Y), (131.6, S_Y)], SENSOR, 1.1, 2.6)
    card_deck(132.0, S_Y - 7.0, 22.0, 14.0, [C[2], G[2], N[3]])
    arrow([(158.8, S_Y), (166.6, S_Y)], SENSOR, 1.1, 2.6)
    feature_builder(167.0, 183.0, S_Y, 36.0, 26.0)
    feature_stack(187.0, S_Y)
    arrow([(196.4, S_Y), (235.6, S_Y)], SENSOR, 1.1, 3.0)
    mtex('X_{pb}', 216.0, S_Y - 4.4, 7.4, C[4], 'middle')
    text('no assessment', 207.0, 68.6, 6.5, C[4], 'middle', 'cr')
    text('reference', 207.0, 76.4, 6.5, C[4], 'middle', 'cr')
with group('labels'):
    arrow([(143.0, S_Y + 7.4), (143.0, 92.0), (151.6, 92.0)], SENSOR, 1.1, 2.6)
    acceptance_check(152.0, 84.0, 200.0, 108.0)
    text('slope · intercept · R² · RMSE', 176.0, 115.0, 6.5, O[4], 'middle', 'cr', limit=BLUE)
    line([(200.4, 96.0), (203.4, 96.0)], REFER, 1.1)
    rect(204.0, 88.0, 27.0, 16.0, grad(WHITE, '#FEF4EA'), PEACH_EDGE, r=8.0, sw=1.0)
    token(211.4, 96.0, 5.6, O[2], '1', 7.0)
    token(223.6, 96.0, 5.6, WHITE, '0', 7.0)
    mtex('y_{pb}', 217.5, 85.0, 7.4, O[4], 'middle')
    arrow([(231.4, 96.0), (235.6, 96.0)], REFER, 1.1, 2.4)
with group('score_model'):
    BW0, BW1, BY0, BY1, BP = 236.0, 292.0, 34.0, 108.0, 12.0
    bowtie_model(BW0, BW1, BY0, BY1, BP)
    ground(264.0, 58.0 + 11.2 * 0.86 + 0.6, 9.0, 1.5, '#C6E7F5')
    robot(264.0, 58.0, C[2], 0.86)
    text('Conformity', 264.0, 84.4, 6.5, INK, 'middle', 'cr')
    text('HGB', 264.0, 92.8, 6.5, INK, 'middle', 'cr')
    flame(BW0 + 3.6, BY0 - 0.2, 0.8)
    arrow([(BW1, 69.0), (306.6, 69.0)])
    mtex('s_{pb}', 299.4, 64.6, 7.6, INK, 'middle')
    clipboard(314.6, 69.6, 1.0)
    text('held-out', 314.6, 86.4, 6.5, MUTED, 'middle', 'cr', limit=BLUE)
    text('UK scores', 314.6, 94.4, 6.5, MUTED, 'middle', 'cr', limit=BLUE)
with group('fold_loop'):
    label = '5 outer folds: held-out groups excluded from every fit'
    lx, lw = 170.0, width(label, 6.5) / 2 + 2.6
    line([(314.6, 62.6), (314.6, LOOP_Y), (lx + lw, LOOP_Y)], B[3], 1.0, dash='2.8 1.8')
    line([(lx - lw, LOOP_Y), (7.4, LOOP_Y), (7.4, 25.6)], B[3], 1.0, dash='2.8 1.8')
    head(7.4, 29.4, math.pi / 2, B[3], 2.8)
    text(label, lx, LOOP_Y + 2.3, 6.5, B[4], 'middle', 'cr')

# ================================================================== legend
with group('legend'):
    rect(RIGHT[0], TB[0], RIGHT[1] - RIGHT[0], TB[1] - TB[0], WHITE, '#6E6E6E', r=5.0, sw=1.0, dash='2.8 1.8')
    mtex('B', 357.6, 25.6, 7.6, INK, 'middle')
    x = 363.8
    for value in ('0', '1', '3', '7'):
        w = width(value, 6.5) + 6.0
        chip(x + w / 2, 23.1, value, '#FFE58F', INK, INK, sw=0.9)
        x += w + 2.4
    text('prior-audit days', x + 1.2, 25.4, 6.5, INK, 'start', 'cr', limit=RIGHT)

    def fsq(letter, color, ink):
        return lambda x, y: (rect(x - 3.6, y - 3.6, 7.2, 7.2, color, INK, r=1.2, sw=0.6),
                             text(letter, x, y + 2.3, 6.5, ink, 'middle', 'cr'))
    col1 = [(lambda x, y: ice(x, y, 6.2), 'Frozen'), (lambda x, y: flame(x, y + 0.4, 0.85), 'Fitted'),
            (lambda x, y: lock(x, y + 0.4, 1.0), 'Hidden ref.'),
            (fsq('I', N[3], WHITE), 'identity'), (fsq('P', C[2], WHITE), 'predictions')]
    col2 = [(lambda x, y: circle(x, y, 3.0, O[2], INK, 0.8), 'Conforms'),
            (lambda x, y: circle(x, y, 3.0, WHITE, INK, 0.8), 'Fails'),
            (lambda x, y: rect(x - 3.6, y - 2.6, 7.2, 5.2, FIXED_FILL, N[3], r=1.0, sw=0.6), 'Fixed'),
            (fsq('E', G[2], WHITE), 'context'), (fsq('A', O[1], INK), 'prior audit')]
    for (x_icon, x_text, lim), col in (((359.6, 366.4, (350.0, 409.0)), col1), ((413.0, 419.4, (409.0, 466.0)), col2)):
        for k, (icon, label) in enumerate(col):
            y = 41.0 + 15.0 * k
            icon(x_icon, y - 2.3)
            text(label, x_text, y, 6.5, INK, 'start', 'cr', limit=lim)

# ================================================================== bottom left: external blocks
with group('external_tube'):
    ground(31.0, BB[1] + 0.9, 26.0, 1.6, WHITE)
    tube(*TUBE, BB[0], BB[1])
    text('External', 31.0, BB[0] + 15.4, 7.4, INK, 'middle', 'cr', limit=TUBE)
    for name, color, y0, caption, sub in (('India', P[3], 152.0, 'India · 3 sites', 'exploratory'),
                                          ('U.S.', B[3], 210.0, 'U.S. · 40 IDs', None)):
        x0, w, h = 7.5, 47.0, 28.0
        folder_frame(x0, y0, w, h, color, tab=12.0, th=2.4, sw=1.2, fill=mix(color, 0.9), bg='#FBFAFC')
        mini_trace(x0 + 3.4, y0 + 7.0, w - 6.8, h - 10.4, THUMBS[name], SENSOR)
        text(caption, 31.0, y0 + h + 7.2, 6.5, color, 'middle', 'cr', limit=TUBE)
        if sub:
            text(sub, 31.0, y0 + h + 15.2, 6.5, MUTED, 'middle', 'cr', limit=TUBE)

# ================================================================== bottom band: frozen scoring and review
S2_Y = 170.0
with group('scoring_region'):
    region(*PINK, *BB, PINK_FILL, PINK_EDGE)
    tp = text('Frozen Scoring and Review', 285.0, BB[0] + 13.4, 8.4, INK, 'middle', 'cr', limit=PINK)
    list_icon(tp[0] - 8.6, BB[0] + 10.4, 0.95)
BOT = (164.0, 206.0, 148.0, 194.0, 8.0)
BX = (BOT[0] + BOT[1]) / 2
with group('freeze_down'):
    fat_arrow([(264.0, BY1 - BP / 2 + 0.6), (264.0, 122.0), (BX, 122.0), (BX, BOT[2] + BOT[4] / 2 - 0.4)], 6.0, FAT_BLUE)
    ice(273.6, 112.4, 5.4)
    text('freeze', 279.0, 115.0, 6.5, B[4], 'start', 'cr', limit=BLUE)
    text('frozen UK fits', BX - 6.0, 141.4, 6.5, B[4], 'end', 'cr', limit=PINK)
with group('target_split'):
    for y in (166.0, 224.0):
        line([(TUBE[1], y), (70.0, y)], INK, 0.95)
    line([(70.0, 166.0), (70.0, 224.0)], INK, 0.95)
    line([(70.0, 195.0), (80.0, 195.0)], INK, 1.1)
    junction(80.0, 195.0)
    arrow([(80.0, 195.0), (80.0, S2_Y), (89.6, S2_Y)], SENSOR, 1.1, 2.8)
    line([(80.0, 195.0), (80.0, 254.0), (86.6, 254.0)], REFER, 1.1)
    head(89.6, 254.0, 0.0, REFER, 3.0)
    circle(80.0, 226.0, 5.0, PINK_FILL)
    lock(80.0, 226.4, 1.05)
with group('frozen_chain'):
    fx1, _ = pipeline_module(90.0, S2_Y - 16.0, frozen=True)
    ice(91.4, S2_Y - 16.6, 5.4)
    arrow([(fx1 + 0.4, S2_Y), (145.6, S2_Y)], SENSOR, 1.0, 2.4)
    feature_stack(146.0, S2_Y, size=6.6, gap=1.0, w=9.0)
    arrow([(155.4, S2_Y), (BOT[0] - 0.4, S2_Y)], SENSOR, 1.0, 2.4)
    bowtie_model(BOT[0], BOT[1], BOT[2], BOT[3], BOT[4], frozen=True)
    ground(BX, 170.0 + 11.2 * 0.66 + 0.5, 7.0, 1.2, '#D8ECF6')
    robot(BX, 170.0, C[2], 0.66)
    ice(BOT[1] - 2.0, BOT[2] + 1.4, 5.0)
DY = 6.0                                   # score and queue group sits a little below the region title
SCORES = [('1', 160.0 + DY, 13.0), ('2', 170.0 + DY, 22.0), ('6', 186.0 + DY, 9.0)]
BAR0 = 221.0
with group('candidate_scores'):
    for p, y, length in SCORES:
        mtex(f's_{{{p}b}}', 209.0, y + 2.4, 7.0, INK, 'start')
        rect(BAR0, y - 2.4, length, 4.8, C[2] if p == '2' else C[1], INK, r=1.0, sw=0.6)
    for k in range(3):
        circle(BAR0 + 3.4, 175.8 + DY + 2.4 * k, 0.65, INK)
    crown(BAR0 + 22.0 + 5.0, 169.6 + DY, 0.88)
    text('Nominate max', 233.0, 150.4 + DY, 6.5, INK, 'middle', 'cr')
    text('1 per block', 229.0, 200.0 + DY, 6.5, MUTED, 'middle', 'cr')
    arrow([(BAR0 + 22.0 + 9.2, 170.0 + DY), (261.6, 170.0 + DY)], INK, 0.95, 2.8)
QX0, QX1 = 262.0, 304.0
with group('review_queue'):
    text('Review Queue', (QX0 + QX1) / 2, 148.4 + DY, 7.4, INK, 'middle', 'cr')
    text('order by', (QX0 + QX1) / 2 - 3.6, 158.2 + DY, 6.5, MUTED, 'middle', 'cr')
    mtex('s', (QX0 + QX1) / 2 + 13.6, 158.2 + DY, 7.2, MUTED, 'start')
    for k, length in enumerate((30.0, 26.0, 21.0, 16.0, 12.0, 8.0)):
        y = 162.0 + DY + 7.4 * k
        top = k < 2
        rect(QX0 + 0.5, y + 0.7, QX1 - QX0, 5.6, mix(PINK_FILL, 0.1, SHADE), 'none', r=1.4)
        rect(QX0, y, QX1 - QX0, 5.6, C[0] if top else WHITE, INK, r=1.4, sw=0.6)
        circle(QX0 + 3.2, y + 2.8, 1.1, N[3])
        rect(QX0 + 6.4, y + 1.4, length, 2.8, C[2] if top else C[1], 'none', r=0.8)
    line([(QX1 + 2.0, 162.0 + DY), (QX1 + 4.0, 162.0 + DY), (QX1 + 4.0, 175.0 + DY), (QX1 + 2.0, 175.0 + DY)], C[3], 0.9)
    line([(QX1 + 4.4, 168.5 + DY), (356.6, 168.5 + DY)], INK, 0.95)
    text('review', 328.0, 164.6 + DY, 6.5, INK, 'middle', 'cr')
    mtex('q = 5–30%', 326.4, 179.2 + DY, 6.8, INK, 'middle')
with group('evaluation'):
    E0, E1, EY0, EY1 = 90.0, 340.0, 240.0, 270.0
    module(E0, EY0, E1, EY1, grad('#FEF4EA', '#F9E0C9'), r=3.0, bg=PINK_FILL)
    cuts = (160.0, 222.0, 268.0)
    for x in cuts:
        line([(x, EY0 + 3.0), (x, EY1 - 3.0)], O[3], 0.55)
    lock(97.6, 255.6, 1.1)
    text('Evaluation', 104.4, 252.4, 6.5, INK, 'start', 'cr', limit=(E0, cuts[0]))
    _, xe = mtex('r_b', 104.4, 262.0, 7.0, O[3], 'start')
    text('after scoring', xe + 1.6, 262.0, 6.5, MUTED, 'start', 'cr', limit=(E0, cuts[0]))
    comps = [((cuts[0] + cuts[1]) / 2, ('Candidate ranking', 'AUROC · top-q')),
             ((cuts[1] + cuts[2]) / 2, ('Product yield', 'vs fixed EPA')),
             ((cuts[2] + E1) / 2, ('Review precision', 'vs fixed EPA:', 'unranked, ordered'))]
    bounds = [(cuts[0], cuts[1]), (cuts[1], cuts[2]), (cuts[2], E1)]
    for (cx, lines_), lim in zip(comps, bounds):
        y = 252.8 if len(lines_) == 2 else 249.0
        for k, s in enumerate(lines_):
            text(s, cx, y + 8.6 * k, 6.5, INK if k == 0 else MUTED, 'middle', 'cr', limit=lim)
    for x, y_start, badge in ((208.6, 198.0, roc_badge), (BAR0 + 22.0 + 7.2, 173.6 + DY, yield_badge),
                              ((QX0 + QX1) / 2, 206.8 + DY, queue_badge)):
        arrow([(x, y_start), (x, EY0 - 0.4)], INK, 0.85, 2.6)
        badge(x, 225.6)

# ================================================================== right: uses of the queue
with group('uses'):
    region(*RIGHT, *BB, PEACH_FILL, PEACH_EDGE, r=6.0)
    tu = text('Uses of the Queue', (RIGHT[0] + RIGHT[1]) / 2 + 5.0, BB[0] + 13.4, 8.4, INK, 'middle', 'cr', limit=RIGHT)
    clipboard(tu[0] - 7.6, BB[0] + 9.4, 0.98)
    BUS = 356.6
    CARDS = [(150.0, G[3]), (191.0, N[4]), (232.0, B[3])]
    line([(BUS, min(CARDS[0][0] + 12.0, 168.5 + DY)), (BUS, CARDS[2][0] + 12.0)], INK, 0.95)
    FX0, FX1, FH = 364.0, 463.0, 24.0
    for y0, color in CARDS:
        arrow([(BUS, y0 + 12.0), (FX0 - 0.4, y0 + 12.0)], INK, 0.9, 2.8)
        folder_frame(FX0, y0, FX1 - FX0, FH, color, tab=12.0, th=2.4, fill=mix(color, 0.9), bg=PEACH_FILL)
    y0 = CARDS[0][0]
    rect(368.6, y0 + 8.4, 24.0, 4.2, SENSOR, INK, r=1.2, sw=0.55)
    rect(368.6, y0 + 14.4, 24.0, 4.2, REFER, INK, r=1.2, sw=0.55)
    check_badge(396.2, y0 + 13.6, 3.3)
    text('same-period ref.', 402.6, y0 + 12.2, 6.5, INK, 'start', 'cr', limit=(FX0, FX1))
    _, x_end = mtex(r'\geq 23', 402.6, y0 + 20.4, 6.6, MUTED, 'start', limit=(FX0, FX1))
    text('paired days', x_end + 1.8, y0 + 20.4, 6.5, MUTED, 'start', 'cr', limit=(FX0, FX1))
    text('Verify the historical label', (FX0 + FX1) / 2, y0 + FH + 7.4, 6.5, G[4], 'middle', 'cr', limit=RIGHT)
    y0 = CARDS[1][0]
    rect(368.6, y0 + 9.6, 13.0, 4.2, SENSOR, INK, r=1.2, sw=0.55)
    person(386.6, y0 + 14.4, 1.0, shirt=N[3])
    magnifier(395.4, y0 + 14.6, 0.66)
    text('no same-period', 402.6, y0 + 12.2, 6.5, INK, 'start', 'cr', limit=(FX0, FX1))
    text('reference', 402.6, y0 + 20.4, 6.5, MUTED, 'start', 'cr', limit=(FX0, FX1))
    text('Expert flag; label unverified', (FX0 + FX1) / 2, y0 + FH + 7.4, 6.5, N[4], 'middle', 'cr', limit=RIGHT)
    y0 = CARDS[2][0]
    rect(368.0, y0 + 13.0, 11.0, 4.2, SENSOR, INK, r=1.2, sw=0.55)
    arrow([(380.6, y0 + 15.1), (386.6, y0 + 15.1)], INK, 0.7, 2.2)
    rect(388.0, y0 + 13.0, 9.0, 4.2, REFER, INK, r=1.2, sw=0.55)
    calendar(392.6, y0 + 8.6, 0.72)
    text('later', 402.6, y0 + 12.2, 6.5, INK, 'start', 'cr', limit=(FX0, FX1))
    text('co-location', 402.6, y0 + 20.4, 6.5, MUTED, 'start', 'cr', limit=(FX0, FX1))
    text('Informs future use only', (FX0 + FX1) / 2, y0 + FH + 7.4, 6.5, B[4], 'middle', 'cr', limit=RIGHT)
    text('(prospective, not tested)', (FX0 + FX1) / 2, y0 + FH + 15.4, 6.5, MUTED, 'middle', 'cr', limit=RIGHT)

# ------------------------------------------------------------------ checks and output
overlaps = []
for i, a in enumerate(K.TEXTS):
    for b in K.TEXTS[i + 1:]:
        if a['gid'] is not None and a['gid'] == b['gid']:
            continue
        A_, B_ = a['box'], b['box']
        if min(A_[2], B_[2]) - max(A_[0], B_[0]) > 0.25 and min(A_[3], B_[3]) - max(A_[1], B_[1]) > 0.25:
            overlaps.append((a['text'], b['text']))
if overlaps:
    raise ValueError(f'Text overlaps: {overlaps}')
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'v3/fig1_mechanism.svg'
out.parent.mkdir(parents=True, exist_ok=True)
K.ET.ElementTree(K.ROOT).write(out, encoding='utf-8', xml_declaration=True)
out.with_suffix('.texts.json').write_text(json.dumps(K.TEXTS, indent=1, ensure_ascii=False), encoding='utf-8')
print(f'Wrote {out.name}: {len(K.TEXTS)} text objects, min {min(t["size_pt"] for t in K.TEXTS)} pt, no text overlaps')
