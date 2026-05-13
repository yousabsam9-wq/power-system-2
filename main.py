import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from Data_Str import *
from Draw_Vectors import PowerCircleVisualizer

st.set_page_config(
    page_title="TL Analysis Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

mpl.rcParams.update(
    {
        "figure.facecolor": "#0a0d14",
        "axes.facecolor": "#0f1421",
        "font.family": "monospace",
    }
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&display=swap');
:root{--bg:#0a0d14;--panel:#0f1421;--panel2:#141926;--border:#1e2d4a;
      --accent:#00c8ff;--accent2:#7b5ef8;--warn:#f5a623;--ok:#2dce89;
      --danger:#f54b4b;--txt:#c8d8f0;--txt-dim:#5a7090;--glow:0 0 18px rgba(0,200,255,0.25);}
html,body,.stApp{background:var(--bg)!important;color:var(--txt);font-family:'Rajdhani',sans-serif;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:1rem 2rem 2rem;max-width:1600px;}
.tl-banner{background:linear-gradient(135deg,#0a1628 0%,#0d1f3c 50%,#0a1628 100%);
  border:1px solid var(--border);border-bottom:2px solid var(--accent);
  border-radius:8px 8px 0 0;padding:1.2rem 2rem;display:flex;align-items:center;gap:1rem;box-shadow:var(--glow);}
.tl-banner .logo{font-size:2rem;}
.tl-banner h1{margin:0;font-size:1.7rem;font-weight:700;letter-spacing:3px;text-transform:uppercase;
  color:var(--accent);text-shadow:0 0 20px rgba(0,200,255,0.5);}
.tl-banner .sub{font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:var(--txt-dim);
  letter-spacing:2px;text-transform:uppercase;margin-top:2px;}
.sec-header{font-family:'Share Tech Mono',monospace;font-size:0.65rem;letter-spacing:3px;
  text-transform:uppercase;color:var(--txt-dim);border-bottom:1px solid var(--border);
  padding-bottom:0.4rem;margin:1.2rem 0 0.8rem;}
.sec-header span{color:var(--accent);margin-right:6px;}
.stNumberInput>div>div>input,.stTextInput>div>div>input{
  background:#0c1220!important;border:1px solid var(--border)!important;border-radius:4px!important;
  color:var(--accent)!important;font-family:'Share Tech Mono',monospace!important;
  font-size:0.85rem!important;padding:6px 10px!important;}
.stNumberInput>div>div>input:focus,.stTextInput>div>div>input:focus{
  border-color:var(--accent)!important;box-shadow:0 0 8px rgba(0,200,255,0.3)!important;outline:none!important;}
.stSelectbox>div>div,.stMultiSelect>div>div{
  background:#0c1220!important;border:1px solid var(--border)!important;
  border-radius:4px!important;color:var(--txt)!important;}
.stRadio>div{gap:0.5rem;}
.stRadio label{background:var(--panel2);border:1px solid var(--border);border-radius:4px;
  padding:4px 14px;font-size:0.8rem;cursor:pointer;transition:all .2s;}
.stRadio label:hover{border-color:var(--accent);}
.stButton>button{background:linear-gradient(135deg,#0055aa 0%,#0077cc 100%)!important;
  color:#fff!important;border:1px solid var(--accent)!important;border-radius:5px!important;
  font-family:'Share Tech Mono',monospace!important;font-size:0.9rem!important;
  letter-spacing:2px!important;text-transform:uppercase!important;padding:10px 30px!important;
  box-shadow:0 0 14px rgba(0,100,200,0.4)!important;width:100%!important;}
.stButton>button:hover{background:linear-gradient(135deg,#006bcc 0%,#00a0ff 100%)!important;
  box-shadow:0 0 24px rgba(0,160,255,0.6)!important;}
.kpi-card{background:var(--panel2);border:1px solid var(--border);border-top:2px solid;
  border-radius:6px;padding:1rem 1.2rem;position:relative;overflow:hidden;}
.kpi-card::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,var(--c,var(--accent)),transparent);}
.kpi-card.c-blue{border-top-color:var(--accent);--c:var(--accent);}
.kpi-card.c-green{border-top-color:var(--ok);--c:var(--ok);}
.kpi-card.c-violet{border-top-color:var(--accent2);--c:var(--accent2);}
.kpi-card.c-orange{border-top-color:var(--warn);--c:var(--warn);}
.kpi-label{font-family:'Share Tech Mono',monospace;font-size:0.6rem;letter-spacing:2px;
  text-transform:uppercase;color:var(--txt-dim);margin-bottom:0.4rem;}
.kpi-value{font-size:1.6rem;font-weight:700;color:var(--c,var(--accent));line-height:1;
  text-shadow:0 0 12px var(--c,var(--accent));}
.kpi-unit{font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:var(--txt-dim);margin-top:3px;}
.state-card{background:var(--panel2);border:1px solid var(--border);border-radius:6px;
  padding:1.2rem;font-family:'Share Tech Mono',monospace;font-size:0.78rem;line-height:1.9;}
.state-card .card-title{font-family:'Rajdhani',sans-serif;font-size:0.9rem;font-weight:600;
  letter-spacing:2px;text-transform:uppercase;color:var(--accent);margin-bottom:0.8rem;
  border-bottom:1px solid var(--border);padding-bottom:0.4rem;}
.state-card .row{display:flex;justify-content:space-between;}
.state-card .key{color:var(--txt-dim);}
.state-card .val{color:var(--txt);font-weight:600;}
.state-card .val.accent{color:var(--accent);}
.state-card .val.ok{color:var(--ok);}
.state-card .val.warn{color:var(--warn);}
.cx-hint{font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:var(--txt-dim);
  margin-top:2px;margin-bottom:6px;padding:3px 8px;border-left:2px solid var(--border);
  border-radius:0 3px 3px 0;background:rgba(0,0,0,0.2);}
.cx-hint.ok{border-left-color:var(--ok);color:var(--ok);}
.cx-hint.err{border-left-color:var(--danger);color:var(--danger);}
.cx-hint.info{border-left-color:var(--accent);color:#7ab8d0;}
.plot-wrap{background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:0.5rem;}
hr{border-color:var(--border)!important;margin:1rem 0!important;}
label,.stSelectbox label,.stNumberInput label,.stMultiSelect label{
  color:var(--txt-dim)!important;font-size:0.75rem!important;letter-spacing:1px!important;
  text-transform:uppercase!important;font-family:'Share Tech Mono',monospace!important;}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """<div class="tl-banner">
  <div class="logo">&#x26A1;</div>
  <div><h1>Transmission Line Analyzer</h1>
  <div class="sub">Power Systems Engineering Dashboard &nbsp;|&nbsp; ABCD Parameters &amp; Power Circle Analysis</div>
  </div></div>""",
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)


def _hint(text, cls="info"):
    st.markdown(f'<div class="cx-hint {cls}">{text}</div>', unsafe_allow_html=True)


def _sec(n, title):
    st.markdown(
        f'<div class="sec-header"><span>{n:02d}</span>{title}</div>',
        unsafe_allow_html=True,
    )


def _sub(text):
    st.markdown(
        f"<div style='margin-top:8px;font-size:0.8rem;color:#7a9ac0'>{text}</div>",
        unsafe_allow_html=True,
    )


def _parse(text):
    t = text.strip().replace(" ", "").replace("i", "j")
    try:
        return complex(t)
    except:
        return None


def _is_cx(s):
    return "j" in s.lower() or "i" in s.lower()


def cx_field(label, key, default="1.0", hint=None, force_angle_zero=False):
    if hint:
        _hint(hint)
    raw = st.text_input(
        label,
        value=default,
        key=f"{key}_raw",
        placeholder="e.g.  220000  or  156000+89000j",
    )
    v = _parse(raw)

    if v is None:
        _hint(f'✗ Cannot parse "{raw[:30]}" — use  3+4j  or  3', "err")
        return None, None

    if _is_cx(raw):
        mag, ang = abs(v), np.degrees(np.angle(v))
        _hint(
            f"✓ {v.real:.5g}{v.imag:+.5g}j &nbsp;→&nbsp; |·|={mag:.5g}, ∠={ang:.3f}°",
            "ok",
        )
        return mag, ang

    mag = v.real

    if force_angle_zero:
        _hint(f"✓ magnitude {mag:.5g} V &nbsp;(reference angle = 0°)", "ok")
        return mag, 0.0

    if st.selectbox(
        f"Angle for  {label}",
        ["None  (let the solver decide)", "Enter angle (°)"],
        key=f"{key}_ac",
    ).startswith("None"):
        _hint(f"✓ magnitude {mag:.5g} &nbsp;— angle not constrained", "ok")
        return mag, None

    ang = st.number_input(f"∠ {label} (°)", value=0.0, format="%.4f", key=f"{key}_ang")
    _hint(
        f"✓ {mag:.5g} ∠ {ang:.3f}° → {(mag * np.exp(1j*np.radians(ang))).real:.5g}{(mag * np.exp(1j*np.radians(ang))).imag:+.5g}j",
        "ok",
    )
    return mag, ang


def _set_param(d, prefix, mag, ang):
    if mag is None:
        return
    d[f"{prefix}_mag"] = mag
    if ang is not None:
        d[f"{prefix}_ang"] = ang


col_tl, col_load = st.columns([1, 1], gap="large")

with col_tl:
    _sec(1, "TRANSMISSION LINE PARAMETERS")
    param_choice = st.selectbox(
        "Input Method", ["Physical Properties", "ABCD Parameters"]
    )
    tl_inputs = {}

    if param_choice == "Physical Properties":
        c1, c2 = st.columns(2)
        with c1:
            tl_inputs["length"] = st.number_input(
                "Length (km)", min_value=0.01, value=100.0, format="%.2f"
            )
        with c2:
            tl_inputs["f"] = st.number_input(
                "Frequency (Hz)", min_value=1.0, value=50.0, format="%.1f"
            )

        known = st.multiselect(
            "Known Physical Properties",
            [
                "Resistance (r) per km",
                "Inductive Reactance (xl) per km",
                "Inductance (l) per km",
                "Capacitance (c) per km",
                "Impedance (z) per km",
                "Admittance (y) per km",
                "Characteristic Impedance (Zc)",
                "Propagation Constant (theta)",
            ],
        )
        scalar_cfg = {
            "Resistance (r) per km": ("r", "%.5f", 0.05),
            "Inductive Reactance (xl) per km": ("xl", "%.5f", 0.4),
            "Inductance (l) per km": ("l", "%.3e", 1e-3),
            "Capacitance (c) per km": ("c", "%.3e", 1e-8),
        }
        complex_cfg = {
            "Impedance (z) per km": "z",
            "Admittance (y) per km": "y",
            "Characteristic Impedance (Zc)": "zc",
            "Propagation Constant (theta)": "theta",
        }
        for param, (key, fmt, val) in scalar_cfg.items():
            if param in known:
                tl_inputs[key] = st.number_input(param, format=fmt, value=val)
        for param, key in complex_cfg.items():
            if param in known:
                _sub(param)
                mag, ang = cx_field(param, key=f"tl_{key}", default="1.0")
                if mag is not None:
                    if ang is None:
                        tl_inputs[key] = mag
                    else:
                        tl_inputs[key] = mag * np.exp(1j * np.radians(ang))

    else:
        _hint(
            "Type <b>1+2j</b> for direct complex, or just <b>0.98</b> to set angle separately."
        )
        tl_inputs["unit"] = "deg"
        for param, def_mag in {"A": 0.98, "B": 60.0, "C": 0.001, "D": 0.98}.items():
            _sub(f"Parameter {param}")
            mag, ang = cx_field(
                f"{param}  (magnitude or complex)",
                key=f"abcd_{param}",
                default=str(def_mag),
            )
            _set_param(tl_inputs, f"{param.lower()}", mag, ang)

with col_load:
    _sec(2, "RECEIVING END (LOAD) PARAMETERS")
    phase_choice = st.radio(
        "System Type", ["Single Phase", "Three Phase"], index=1, horizontal=True
    )
    psi = {"unit": "deg", "is_3phase": phase_choice == "Three Phase"}
    if psi["is_3phase"]:
        _hint("3-Phase: enter L-L voltage and total 3-phase power.")

    known_ps = st.multiselect(
        "Known Load Parameters",
        [
            "Voltage",
            "Current",
            "Active Power (P)",
            "Reactive Power (Q)",
            "Apparent Power (S)",
            "Power Factor",
        ],
        default=["Voltage", "Active Power (P)", "Power Factor"],
    )

    if "Voltage" in known_ps:
        _sub("Voltage")
        _set_param(
            psi,
            "v",
            *cx_field(
                "Voltage (V)", key="ps_v", default="220000", force_angle_zero=True
            ),
        )

    if "Current" in known_ps:
        _sub("Current")
        _set_param(psi, "i", *cx_field("Current (A)", key="ps_i", default="100"))

    if "Active Power (P)" in known_ps:
        psi["p"] = st.number_input(
            "Active Power P (W)", min_value=0.0, value=200e6, format="%.4e"
        )
    if "Reactive Power (Q)" in known_ps:
        psi["q"] = st.number_input("Reactive Power Q (VAR)", value=100e6, format="%.4e")
    if "Apparent Power (S)" in known_ps:
        psi["s_mag"] = st.number_input(
            "Apparent Power S (VA)", min_value=0.0, value=250e6, format="%.4e"
        )

    if "Power Factor" in known_ps:
        pf1, pf2 = st.columns(2)
        with pf1:
            psi["pf"] = st.number_input(
                "Power Factor", min_value=0.0, max_value=1.0, value=0.8, format="%.4f"
            )
        with pf2:
            psi["state"] = st.selectbox("PF Type", ["lag", "lead", "unity"])

st.markdown("<br>", unsafe_allow_html=True)
with st.columns([1, 2, 1])[1]:
    run = st.button("&#x26A1;  CALCULATE & VISUALIZE", use_container_width=True)


def _ph_row(lbl, c):
    return (
        f'<div class="row"><span class="key">{lbl}</span>'
        f'<span class="val accent">{abs(c):.4g} &#x2220; {np.degrees(np.angle(c)):.2f}&#xb0;</span></div>'
    )


def _sc_row(lbl, v, unit="", cls="val"):
    return (
        f'<div class="row"><span class="key">{lbl}</span>'
        f'<span class="{cls}">{v:.4g} {unit}</span></div>'
    )


def _state_card(title, rows_html):
    st.markdown(
        f'<div class="state-card"><div class="card-title">{title}</div>{rows_html}</div>',
        unsafe_allow_html=True,
    )


def _render_plot(viz_fn, figsize, *args):
    fig, ax = plt.subplots(figsize=figsize, dpi=110)
    viz_fn(ax, *args)
    fig.tight_layout(pad=1.2)
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    st.pyplot(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    plt.close(fig)


if run:
    try:
        tl = TLParameters(**tl_inputs)
        is_3phase = phase_choice == "Three Phase"
        system = PowerSystem(tl, psi, is_3phase)

        snd_state = system.get_power_state("sending", is_3phase_output=True)
        rcv_state = system.get_power_state("receiving", is_3phase_output=True)

        _sec(3, "KEY PERFORMANCE INDICATORS")
        k1, k2, k3, k4 = st.columns(4)
        for col, lbl, val, unit, cls in [
            (k1, "EFFICIENCY", f"{system.efficiency:.2f}", "%", "c-green"),
            (
                k2,
                "VOLTAGE REGULATION",
                f"{system.voltage_regulation:.2f}",
                "%",
                "c-orange",
            ),
            (
                k3,
                f"SENDING-END |S| ({snd_state['label']})",
                f"{abs(snd_state['S'])/1e6:.3f}",
                "MVA",
                "c-blue",
            ),
            (
                k4,
                f"RECEIVING-END |S| ({rcv_state['label']})",
                f"{abs(rcv_state['S'])/1e6:.3f}",
                "MVA",
                "c-violet",
            ),
        ]:
            with col:
                st.markdown(
                    f'<div class="kpi-card {cls}"><div class="kpi-label">{lbl}</div>'
                    f'<div class="kpi-value">{val}</div><div class="kpi-unit">{unit}</div></div>',
                    unsafe_allow_html=True,
                )
        st.markdown("<br>", unsafe_allow_html=True)

        _sec(4, "POWER STATE READOUT")
        sc1, sc2, sc3 = st.columns(3)

        def _ps_rows(ps, pfx):
            return (
                _ph_row(f"V_{pfx}", ps["V"])
                + _ph_row(f"I_{pfx}", ps["I"])
                + _ph_row(f"S_{pfx}", ps["S"])
                + _sc_row(f"P_{pfx}", ps["P"] / 1e6, "MW")
                + _sc_row(f"Q_{pfx}", ps["Q"] / 1e6, "MVAr")
                + _sc_row(f"PF_{pfx}", ps["pf"], f"[{ps['state']}]", "val ok")
                + f'<div class="row"><span class="key">mode</span><span class="val" style="font-size:0.65rem;color:var(--txt-dim)">{ps["label"]}</span></div>'
            )

        with sc1:
            _state_card("&#x2B06; Sending End", _ps_rows(snd_state, "s"))
        with sc2:
            _state_card("&#x2B07; Receiving End", _ps_rows(rcv_state, "r"))
        with sc3:
            unit_map = {"B": "&#x03A9; ", "C": "S "}
            snd_p, rcv_p = snd_state["P"], rcv_state["P"]
            snd_q, rcv_q = snd_state["Q"], rcv_state["Q"]
            _state_card(
                "&#x7E; Line Parameters",
                "".join(
                    _sc_row(
                        f"|{p}|",
                        abs(getattr(tl, p)),
                        f"{unit_map.get(p,'')}&#x2220;{np.degrees(np.angle(getattr(tl, p))):.2f}&#xb0;",
                    )
                    for p in "ABCD"
                )
                + _sc_row("P loss", (snd_p - rcv_p) / 1e6, "MW", "val warn")
                + _sc_row("Q loss", (snd_q - rcv_q) / 1e6, "MVAr", "val warn"),
            )

        st.markdown("<br>", unsafe_allow_html=True)

        _sec(5, "VECTOR & POWER CIRCLE DIAGRAMS")
        _hint(
            "&#x1F4A1; Hover any diagram &#x2192; toolbar (top-right) &#x2192; <b>pan</b> &amp; <b>zoom</b>. Home resets view."
        )

        viz = PowerCircleVisualizer(tl)
        _render_plot(viz.plot_phasor_diagram, (14, 7), system.rcv, system.snd)
        st.markdown("<br>", unsafe_allow_html=True)
        _render_plot(viz.plot_combined_circle_diagram, (14, 14), system.rcv, system.snd)

        with st.expander("&#x1F50D;  INDIVIDUAL POWER CIRCLES"):
            _render_plot(
                viz.plot_receiving_power_circle, (14, 10), system.rcv, system.snd
            )
            st.markdown("<br>", unsafe_allow_html=True)
            _render_plot(
                viz.plot_sending_power_circle, (14, 10), system.rcv, system.snd
            )

    except (ValueError, TypeError) as e:
        st.error(f"**Calculation Error** &#x2014; {e}")
    except Exception as e:
        st.error(f"**Unexpected Error** &#x2014; {e}")
        import traceback

        with st.expander("Stack trace"):
            st.code(traceback.format_exc())
