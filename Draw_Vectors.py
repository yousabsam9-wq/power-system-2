import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.lines import Line2D
from Data_Str import *

BG = "#0a0d14"
PANEL = "#0f1421"
GRID_C = "#1a2236"
SPINE_C = "#1e2d4a"
C_VR = "#00c8ff"
C_IR = "#ff4d6d"
C_AVR = "#ffa726"
C_BIR = "#ce93d8"
C_VS = "#69f0ae"
C_RECV = "#00e5ff"
C_SEND = "#ffab40"
C_AXIS = "#546e7a"

_TBG = dict(boxstyle="round,pad=0.22", fc="#0b0f1a", lw=0.9, alpha=0.92)
_LGND = dict(facecolor=BG, edgecolor=SPINE_C, labelcolor="white", framealpha=0.92)


def _tbg(ec="none"):
    return {**_TBG, "ec": ec}


def _dark_axes(ax, title="", tc="#e0e8ff"):
    ax.set_facecolor(PANEL)
    ax.figure.patch.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(SPINE_C)
        sp.set_linewidth(0.7)
    ax.tick_params(colors="#5a7090", labelsize=7.5)
    ax.xaxis.label.set_color("#7a9ac0")
    ax.yaxis.label.set_color("#7a9ac0")
    if title:
        ax.set_title(title, color=tc, fontsize=12, fontweight="bold", pad=8)


class _Reg:
    def __init__(self, ax):
        self._ax = ax
        self._boxes = []

    def _viewport(self):
        xl, yl = self._ax.get_xlim(), self._ax.get_ylim()
        return xl[1] - xl[0], yl[1] - yl[0], xl, yl

    def put(self, x, y, text, color, fontsize=10, ec="none", zorder=15):
        sx, sy, xl, yl = self._viewport()
        hw, hh = sx * 0.048, sy * 0.040
        cx, cy = float(x), float(y)
        dirs = [a * np.pi / 4 for a in range(8)]

        def collides(tx, ty):
            return any(
                abs(tx - bx) < (hw + bw) and abs(ty - by) < (hh + bh)
                for bx, by, bw, bh in self._boxes
            )

        for r in [0.0, 0.7, 1.2, 1.8, 2.5]:
            for a in dirs:
                tx = max(xl[0] + hw, min(xl[1] - hw, cx + sx * 0.055 * r * np.cos(a)))
                ty = max(yl[0] + hh, min(yl[1] - hh, cy + sy * 0.045 * r * np.sin(a)))
                if not collides(tx, ty):
                    cx, cy = tx, ty
                    break
            else:
                continue
            break

        self._boxes.append((cx, cy, hw, hh))
        return self._ax.text(
            cx,
            cy,
            text,
            color=color,
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=zorder,
            bbox=_tbg(ec),
        )


def _arr(ax, s, e, color, lw=2.5, ls="-", zo=8):
    ax.annotate(
        "",
        xy=(e.real, e.imag),
        xytext=(s.real, s.imag),
        zorder=zo,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            linestyle=ls,
            lw=lw,
            mutation_scale=16,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def _arc(ax, origin, radius, a0, a1, label, color, reg, fs=9):
    if a0 > a1:
        a0, a1 = a1, a0
    ax.add_patch(
        Arc(
            (origin.real, origin.imag),
            radius * 2,
            radius * 2,
            theta1=a0,
            theta2=a1,
            color=color,
            lw=1.4,
            zorder=9,
        )
    )
    if label:
        mid = np.radians((a0 + a1) / 2)
        reg.put(
            origin.real + radius * 1.55 * np.cos(mid),
            origin.imag + radius * 1.55 * np.sin(mid),
            label,
            color=color,
            fontsize=fs,
            ec=color,
        )


def _label_along(reg, s, e, text, color, fs=9, off_scale=0.06):
    mid = (s + e) / 2
    perp = 1j * (e - s) / (abs(e - s) + 1e-12)
    reg.put(
        mid.real + perp.real * abs(e - s) * off_scale,
        mid.imag + perp.imag * abs(e - s) * off_scale,
        text,
        color=color,
        fontsize=fs,
        ec=color,
    )


def _pq_axes(ax, lim, combined=False):
    kw = dict(arrowstyle="->", color=C_AXIS, lw=1.3)
    ax.annotate("", xy=(lim * 1.06, 0), xytext=(-lim * 0.48, 0), arrowprops=kw)
    ax.annotate("", xy=(0, lim * 1.06), xytext=(0, -lim * 1.06), arrowprops=kw)
    ax.text(
        lim * 1.02,
        lim * 0.035,
        "P [MW]",
        color=C_AXIS,
        fontsize=8,
        fontweight="bold",
        bbox=_tbg(),
    )
    q_labels = (
        [
            (lim * 0.025, lim * 0.98, "Q lead [MVAr]", C_RECV),
            (lim * 0.025, -lim * 0.98, "Q lag [MVAr]", C_SEND),
        ]
        if combined
        else [(lim * 0.025, lim * 0.98, "Q [MVAr]", C_AXIS)]
    )
    for x, y, txt, col in q_labels:
        ax.text(x, y, txt, color=col, fontsize=8, fontweight="bold", bbox=_tbg())
    ax.text(
        0,
        0,
        "O",
        color="white",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=14,
        bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec=SPINE_C, lw=0.6),
    )


def _pw_ticks(ax, lim):
    raw = lim / 5
    mag = 10 ** np.floor(np.log10(max(raw, 1)))
    step = mag * min([1, 2, 2.5, 5, 10], key=lambda s: abs(s - raw / mag))
    props = dict(
        color="#3d5060",
        fontsize=6.5,
        zorder=5,
        bbox=dict(fc=PANEL, ec="none", alpha=0.7, pad=1),
    )
    for lims, ha, va, xy in [
        (ax.get_xlim(), "center", "top", lambda v: (v, 0)),
        (ax.get_ylim(), "right", "center", lambda v: (0, v)),
    ]:
        for v in np.arange(np.ceil(lims[0] / step) * step, lims[1] + step * 0.1, step):
            if abs(v) < step * 0.1:
                continue
            ax.text(*xy(v), f"{v/1e6:.0f}", ha=ha, va=va, **props)


_GEOM_CFG = {
    "recv": dict(ref_attr="A", v_attr="vr", angle_fn=lambda b, a: np.pi - (b - a)),
    "send": dict(ref_attr="D", v_attr="vs", angle_fn=lambda b, a: -(b - a)),
}


def _geom(tl, vr_mag, vs_mag, end):
    cfg = _GEOM_CFG[end]
    ref = getattr(tl, cfg["ref_attr"])
    v_ref = vr_mag if end == "recv" else vs_mag
    mag_n = (abs(ref) / abs(tl.B)) * v_ref**2
    angle_n = cfg["angle_fn"](np.angle(tl.B), np.angle(ref))
    return mag_n * np.exp(1j * angle_n), (vr_mag * vs_mag) / abs(tl.B), mag_n, angle_n


def _draw_end(ax, cfg, reg):
    color, n, K, radius, mag_n, angle_n = (
        cfg["color"],
        cfg["n"],
        cfg["K"],
        cfg["radius"],
        cfg["mag_n"],
        cfg["angle_n"],
    )
    th = np.linspace(0, 2 * np.pi, 500)
    ax.plot(
        n.real + radius * np.cos(th),
        n.imag + radius * np.sin(th),
        color=color,
        lw=2.0,
        ls="--",
        label=cfg["circle_lbl"],
        zorder=4,
    )

    ax.plot(n.real, n.imag, "o", color=color, ms=7, zorder=10)
    reg.put(
        n.real,
        n.imag + (abs(n) * 0.06 + radius * 0.03) * cfg["n_frac"],
        cfg["n_lbl"],
        color=color,
        fontsize=11,
        ec=color,
    )

    _arr(ax, n, 0j, color, lw=1.8)
    _label_along(reg, n, 0j, cfg["nO_lbl"], color, fs=9)

    _arr(ax, 0j, K, color, lw=2.2)
    _label_along(reg, 0j, K, cfg["S_lbl"], color, fs=10)

    _arr(ax, n, K, color, lw=1.6, ls="dotted")
    _label_along(reg, n, K, r"$\frac{V_rV_s}{|B|}$", color, fs=9)

    ax.plot(K.real, K.imag, "o", color=color, ms=8, zorder=11, mec="white", mew=0.8)
    reg.put(
        K.real + radius * 0.04,
        K.imag + cfg["K_y_off"] * radius,
        cfg["K_lbl"],
        color=color,
        fontsize=11,
        ec=color,
    )

    ax.plot([K.real, K.real], [0, K.imag], color=color, ls=":", lw=1.0, alpha=0.7)
    ax.plot([0, K.real], [K.imag, K.imag], color=color, ls=":", lw=1.0, alpha=0.7)
    reg.put(K.real, -radius * 0.07, cfg["P_lbl"], color=color, fontsize=9, ec=color)
    reg.put(-radius * 0.13, K.imag, cfg["Q_lbl"], color=color, fontsize=9, ec=color)

    pm = n.real + radius
    ax.plot([pm, pm], [0, n.imag], color=color, ls="--", lw=0.9, alpha=0.5)
    reg.put(
        pm + radius * 0.04,
        -radius * 0.07,
        cfg["Pm_lbl"],
        color=color,
        fontsize=9,
        ec=color,
    )

    _arc(
        ax,
        0j,
        mag_n * 0.22,
        np.degrees(angle_n),
        cfg["arc_a1"],
        cfg["arc_lbl"],
        color,
        reg,
    )


def _make_cfg(tl, vr_mag, vs_mag, K, end):
    n, radius, mag_n, angle_n = _geom(tl, vr_mag, vs_mag, end)
    recv = end == "recv"
    return (
        dict(
            color=C_RECV if recv else C_SEND,
            n=n,
            K=K,
            radius=radius,
            mag_n=mag_n,
            angle_n=angle_n,
            n_lbl="n" if recv else "n'",
            K_lbl="K" if recv else "k",
            S_lbl=r"$S_r$" if recv else r"$S_s$",
            n_frac=+1 if recv else -1,
            K_y_off=-0.05 if recv else +0.05,
            nO_lbl=r"$\frac{A}{B}V_r^2$" if recv else r"$\frac{D}{B}V_s^2$",
            P_lbl="$P_r$" if recv else "$P_s$",
            Q_lbl="$Q_r$" if recv else "$Q_s$",
            Pm_lbl="$P_{mr}$" if recv else "$P_{ms}$",
            arc_lbl=r"$\beta\!-\!\alpha$" if recv else r"$\beta\!-\!\delta$",
            arc_a1=180 if recv else 0,
            circle_lbl="Receiving circle" if recv else "Sending circle",
        ),
        n,
        radius,
    )


def plot_phasor_diagram(ax, tl, vr_state, vs_state):
    Vr, Ir, Vs = vr_state.V, vr_state.I, vs_state.V
    A_Vr = tl.A * Vr
    Ir_v = Ir * (abs(Vr) / (abs(Ir) * 2.2) if abs(Ir) > 1e-9 else 1.0)
    lim = max(abs(Vs), abs(Vr), abs(Ir_v)) * 1.38

    _dark_axes(ax, "Phasor Diagram", tc=C_VS)
    ax.set_xlim(-lim * 0.35, lim * 1.15)
    ax.set_ylim(-lim * 0.52, lim * 0.75)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_C, ls="--", lw=0.6, alpha=0.8, zorder=0)
    ax.axhline(0, color=SPINE_C, lw=0.7, zorder=1)
    ax.axvline(0, color=SPINE_C, lw=0.7, zorder=1)

    reg = _Reg(ax)
    for s, e, col, lbl in [
        (0j, Vr, C_VR, "$V_r$"),
        (0j, Ir_v, C_IR, "$I_r$"),
        (0j, A_Vr, C_AVR, "$AV_r$"),
        (A_Vr, Vs, C_BIR, "$BI_r$"),
        (0j, Vs, C_VS, "$V_s$"),
    ]:
        _arr(ax, s, e, col)
        _label_along(reg, s, e, lbl, col, fs=10, off_scale=0.10)

    _arc(
        ax,
        0j,
        abs(Vr) * 0.28,
        np.degrees(np.angle(Vr)),
        np.degrees(np.angle(Vs)),
        r"$\delta$",
        C_VS,
        reg,
    )
    _arc(
        ax,
        0j,
        abs(Vr) * 0.17,
        np.degrees(np.angle(Vr)),
        np.degrees(np.angle(Ir)),
        r"$\phi_r$",
        C_IR,
        reg,
    )

    sv = max(round(abs(Vr) / 4, -3), 1e3)
    for get, set_, setlbl, lbl in [
        (ax.get_xlim, ax.set_xticks, ax.set_xticklabels, "Real (kV)"),
        (ax.get_ylim, ax.set_yticks, ax.set_yticklabels, "Imag (kV)"),
    ]:
        tks = np.arange(get()[0], get()[1] + sv, sv)
        set_(tks)
        setlbl([f"{v/1e3:.0f}" for v in tks], fontsize=7, color="#5a7090")
    ax.set_xlabel("Real (kV)", fontsize=8)
    ax.set_ylabel("Imag (kV)", fontsize=8)

    ax.legend(
        handles=[
            Line2D([0], [0], color=c, lw=2, label=l)
            for c, l in [
                (C_VR, "$V_r$ – Receiving voltage"),
                (C_VS, "$V_s$ – Sending voltage"),
                (C_IR, "$I_r$ – Current (scaled)"),
                (C_AVR, "$AV_r$ component"),
                (C_BIR, "$BI_r$ component"),
            ]
        ],
        loc="lower right",
        fontsize=7.5,
        **_LGND,
    )


def _plot_single_circle(ax, tl, vr_state, vs_state, end, title, tc, xlims, ylims):
    vr_mag, vs_mag = abs(vr_state.V), abs(vs_state.V)
    K = vr_state.S if end == "recv" else vs_state.S
    cfg, n, radius = _make_cfg(tl, vr_mag, vs_mag, K, end)
    lim = max(abs(n), abs(K)) + radius * 0.75
    _dark_axes(ax, title, tc=tc)
    ax.set_xlim(*(l * lim for l in xlims))
    ax.set_ylim(*(l * lim for l in ylims))
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_C, ls="--", lw=0.6, alpha=0.8)
    reg = _Reg(ax)
    _draw_end(ax, cfg, reg)
    _pq_axes(ax, lim)
    _pw_ticks(ax, lim)


def plot_receiving_power_circle(ax, tl, vr_state, vs_state):
    _plot_single_circle(
        ax,
        tl,
        vr_state,
        vs_state,
        "recv",
        "Receiving-End Power Circle",
        C_RECV,
        (-0.88, 1.28),
        (-0.45, 1.30),
    )


def plot_sending_power_circle(ax, tl, vr_state, vs_state):
    _plot_single_circle(
        ax,
        tl,
        vr_state,
        vs_state,
        "send",
        "Sending-End Power Circle",
        C_SEND,
        (-0.32, 1.32),
        (-1.30, 0.32),
    )


def plot_combined_circle_diagram(ax, tl, vr_state, vs_state):
    vr_mag, vs_mag = abs(vr_state.V), abs(vs_state.V)
    cfg_r, n_r, radius = _make_cfg(tl, vr_mag, vs_mag, vr_state.S, "recv")
    cfg_s, n_s, _ = _make_cfg(tl, vr_mag, vs_mag, vs_state.S, "send")
    lim = max(abs(n_r), abs(n_s), abs(vr_state.S), abs(vs_state.S)) + radius * 0.80

    _dark_axes(ax, "Combined Power Circle Diagram", tc="#e0e8ff")
    ax.set_xlim(-lim * 0.65, lim * 1.20)
    ax.set_ylim(-lim * 1.20, lim * 1.20)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_C, ls="--", lw=0.6, alpha=0.8)
    reg = _Reg(ax)
    _draw_end(ax, cfg_r, reg)
    _draw_end(ax, cfg_s, reg)
    _pq_axes(ax, lim, combined=True)
    _pw_ticks(ax, lim)

    ax.legend(
        handles=[
            Line2D([0], [0], color=C_RECV, lw=2, ls="--", label="Receiving-end circle"),
            Line2D([0], [0], color=C_SEND, lw=2, ls="--", label="Sending-end circle"),
            Line2D(
                [0],
                [0],
                color=C_RECV,
                lw=0,
                marker="o",
                ms=7,
                mfc=C_RECV,
                mec="white",
                mew=0.6,
                label="K – Recv. operating pt.",
            ),
            Line2D(
                [0],
                [0],
                color=C_SEND,
                lw=0,
                marker="o",
                ms=7,
                mfc=C_SEND,
                mec="white",
                mew=0.6,
                label="k – Send. operating pt.",
            ),
        ],
        loc="upper right",
        fontsize=8,
        **_LGND,
    )


class PowerCircleVisualizer:
    def __init__(self, tl):
        self.tl = tl

    def plot_phasor_diagram(self, ax, vr, vs):
        plot_phasor_diagram(ax, self.tl, vr, vs)

    def plot_receiving_power_circle(self, ax, vr, vs, title=True):
        plot_receiving_power_circle(ax, self.tl, vr, vs)

    def plot_sending_power_circle(self, ax, vr, vs, title=True):
        plot_sending_power_circle(ax, self.tl, vr, vs)

    def plot_combined_circle_diagram(self, ax, vr, vs):
        plot_combined_circle_diagram(ax, self.tl, vr, vs)
