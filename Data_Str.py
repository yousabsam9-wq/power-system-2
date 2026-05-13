import numpy as np


class TLParameters:
    def __init__(self, **kwargs):
        kwargs = {k.lower(): v for k, v in kwargs.items()}
        self.A = self.B = self.C = self.D = None

        if "a" in kwargs or "a_mag" in kwargs:
            all_mags = all(f"{p}_mag" in kwargs for p in "abcd")
            any_mags = any(f"{p}_mag" in kwargs for p in "abcd")
            all_vals = all(p in kwargs for p in "abcd")
            any_vals = any(p in kwargs for p in "abcd")

            if all_mags:
                to_rad = np.radians if kwargs.get("unit", "rad") == "deg" else float
                angles = [to_rad(kwargs.get(f"{p}_ang", 0.0)) for p in "abcd"]
                mags = [kwargs[f"{p}_mag"] for p in "abcd"]
                self.A, self.B, self.C, self.D = (
                    m * np.exp(1j * a) for m, a in zip(mags, angles)
                )
            elif any_mags:
                raise ValueError(
                    "All magnitude parameters (a_mag, b_mag, c_mag, d_mag) must be provided together."
                )

            if all_vals:
                self.A, self.B, self.C, self.D = (complex(kwargs[p]) for p in "abcd")
            elif any_vals:
                raise ValueError(
                    "All parameters (a, b, c, d) must be provided together."
                )

        else:
            for key in ["l", "xl", "c", "r", "length"]:
                if key in kwargs and kwargs[key] <= 0:
                    raise ValueError(f"Parameter '{key}' must be positive.")

            if "length" not in kwargs and any(
                k in kwargs for k in ["l", "xl", "r", "y", "z"]
            ):
                raise ValueError("The 'length' parameter is required.")

            if "length" in kwargs:
                self.length = kwargs["length"]
                self.f = kwargs.get("f", 50.0)
                self.omega = kwargs.get("omega", 2 * np.pi * self.f)
                self.l = kwargs.get("l", 0.0)
                self.xl = kwargs.get("xl", self.omega * self.l)
                self.c = kwargs.get("c", 0.0)
                self.r = kwargs.get("r", 0.0)

                self.Y = kwargs.get("y", self.omega * self.c) * self.length
                if isinstance(self.Y, (int, float)):
                    self.Y *= 1j
                self.Z = kwargs.get("z", complex(self.r, self.xl)) * self.length

                if self.Z == 0 and self.Y == 0:
                    raise ValueError("Z and Y cannot both be zero.")

                self.Zc = kwargs.get("zc", np.sqrt(self.Z / self.Y))
                self.theta = kwargs.get("theta", np.sqrt(self.Z * self.Y))

                if "zc" in kwargs and "theta" not in kwargs:
                    if self.Z != 0 and self.Y == 0:
                        self.theta = np.sqrt(self.Z**2 / self.Zc**2)
                    elif self.Y != 0 and self.Z == 0:
                        self.theta = np.sqrt(self.Y**2 * self.Zc**2)
                    else:
                        raise ValueError(
                            "Cannot determine theta from Zc when both Z and Y are non-zero."
                        )

                if "theta" in kwargs and "zc" not in kwargs:
                    if self.Z != 0 and self.Y == 0:
                        self.Zc = np.sqrt(self.Z**2 / self.theta**2)
                    elif self.Y != 0 and self.Z == 0:
                        self.Zc = np.sqrt(self.theta**2 / self.Y**2)
                    else:
                        raise ValueError(
                            "Cannot determine Zc from theta when both Z and Y are non-zero."
                        )

                self.D = self.A = np.cosh(self.theta)
                self.B = self.Zc * np.sinh(self.theta)
                self.C = np.sinh(self.theta) / self.Zc

        if self.A is None:
            raise ValueError("Could not determine ABCD parameters.")
        if not np.isclose(self.A, self.D, rtol=1e-5):
            raise ValueError("A and D must be equal for a valid transmission line.")

        self.matrix = np.array([[self.A, self.B], [self.C, self.D]], dtype=complex)

    def __repr__(self):
        fmt = lambda x: f"{abs(x):.4f} ∠ {np.degrees(np.angle(x)):.2f}°"
        return "TLParameters:\n" + "\n".join(
            f"  {p}: {fmt(getattr(self, p))}" for p in "ABCD"
        )

    def __mul__(self, other):
        if isinstance(other, TLParameters):
            r = np.matmul(self.matrix, other.matrix)
            return TLParameters(A=r[0, 0], B=r[0, 1], C=r[1, 0], D=r[1, 1])
        elif isinstance(other, PowerState):
            res = np.matmul(self.matrix, other.vector)
            result = PowerState(v_complex=res[0, 0], i_complex=res[1, 0])
            return result
        raise TypeError("Multiplication only supports TLParameters or PowerState.")

    def __add__(self, other):
        if not isinstance(other, TLParameters):
            raise TypeError("Addition only supports TLParameters instances.")
        d = self.B + other.B
        return TLParameters(
            A=(self.A * other.B + other.A * self.B) / d,
            B=(self.B * other.B) / d,
            C=self.C + other.C + ((self.A - other.A) * (other.D - self.D)) / d,
            D=(self.D * other.B + other.D * self.B) / d,
        )

    def reverse(self):
        self.C, self.B = -self.C, -self.B
        self.matrix = np.array([[self.A, self.B], [self.C, self.D]], dtype=complex)


class PowerState:
    def __init__(self, **kwargs):
        kwargs = {k.lower(): v for k, v in kwargs.items()}

        for key in ["v_mag", "i_mag", "s_mag", "p", "pf"]:
            if key in kwargs and kwargs[key] < 0:
                raise ValueError(f"'{key}' must be non-negative.")
        if "pf" in kwargs and kwargs["pf"] > 1.0:
            raise ValueError("Power factor must be in [0, 1].")

        self.V = self._resolve_phasor(kwargs, "v")
        self.I = self._resolve_phasor(kwargs, "i")
        self.S = self._resolve_power(kwargs)

        if self.V is not None and self.I is not None and self.S is None:
            self.S = self.V * np.conj(self.I)
        elif self.S is not None and self.V is not None and self.I is None:
            if abs(self.V) < 1e-9:
                raise ValueError("Voltage is zero; cannot solve for current.")
            self.I = np.conj(self.S / self.V)
        elif self.S is not None and self.I is not None and self.V is None:
            if abs(self.I) < 1e-9:
                raise ValueError("Current is zero; cannot solve for voltage.")
            self.V = self.S / np.conj(self.I)

        if self.S is None:
            raise ValueError("Insufficient data: need at least two of (V, I, S).")

        self.P = self.S.real
        self.Q = self.S.imag
        self.phi = np.angle(self.V) - np.angle(self.I)
        self.pf = np.cos(self.phi)
        self.state = (
            "Unity" if abs(self.Q) < 1e-6 else ("Lag" if self.Q > 0 else "Lead")
        )
        self.vector = np.array([[self.V], [self.I]], dtype=complex)

    def _resolve_phasor(self, kw, p):
        if f"{p}_complex" in kw:
            return complex(kw[f"{p}_complex"])
        if f"{p}_mag" in kw:
            ang = kw.get(f"{p}_ang", 0.0)
            if kw.get("unit", "deg") == "deg":
                ang = np.radians(ang)
            return float(kw[f"{p}_mag"]) * np.exp(1j * ang)
        return None

    def _resolve_power(self, kw):
        if "s_complex" in kw:
            return complex(kw["s_complex"])
        if "p" in kw and "q" in kw:
            return complex(kw["p"], kw["q"])
        if "pf" in kw and ("state" in kw or "q" in kw):
            phi = np.arccos(kw["pf"])
            q_val = kw.get("q", 1)
            state = str(
                kw.get(
                    "state", "lag" if q_val > 0 else "lead" if q_val < 0 else "unity"
                )
            ).lower()
            if state not in ("lag", "lead", "unity"):
                raise ValueError("State must be 'lag', 'lead', or 'unity'.")
            self.state = state
            phi = {"lag": abs(phi), "lead": -abs(phi), "unity": 0.0}[state]
            if "s_mag" in kw:
                s_mag = float(kw["s_mag"])
            elif "p" in kw:
                s_mag = float(kw["p"]) / kw["pf"] if kw["pf"] else 0.0
            elif "q" in kw:
                s_mag = abs(float(kw["q"]) / np.sin(phi)) if np.sin(phi) else 0.0
            else:
                raise ValueError("Provide 's_mag', 'p', or 'q' along with 'pf'.")
            return s_mag * np.exp(1j * phi)
        return None

    def __repr__(self):
        return (
            f"PowerState:\n"
            f"  V: {abs(self.V):.4e} ∠ {np.degrees(np.angle(self.V)):.2f}°\n"
            f"  I: {abs(self.I):.4e} ∠ {np.degrees(np.angle(self.I)):.2f}°\n"
            f"  S: {abs(self.S):.4e} VA\n"
            f"  P: {self.P:.4e} W\n"
            f"  Q: {self.Q:.4e} VAR\n"
            f"  PF: {self.pf:.4f} [{self.state}]"
        )


class PowerSystem:
    def __init__(self, tl_params, rcv_params, is_3phase=False):
        self.tl = tl_params
        self.is_3phase = is_3phase

        rcv_params_phase = rcv_params.copy()
        if self.is_3phase:
            for k, scale in [
                ("v_mag", np.sqrt(3)),
                ("s_mag", 3),
                ("p", 3),
                ("q", 3),
            ]:
                if k in rcv_params_phase:
                    rcv_params_phase[k] /= scale

        self.rcv = PowerState(**rcv_params_phase)
        self.snd = self.tl * self.rcv

    def get_power_state(self, end, is_3phase_output=None):
        ps = self.snd if end == "sending" else self.rcv
        is_3ph = self.is_3phase if is_3phase_output is None else is_3phase_output

        if not is_3ph:
            return {
                "V": ps.V,
                "I": ps.I,
                "S": ps.S,
                "P": ps.P,
                "Q": ps.Q,
                "pf": ps.pf,
                "state": ps.state,
                "label": "1-Phase",
            }
        else:
            return {
                "V": ps.V * np.sqrt(3),
                "I": ps.I,
                "S": ps.S * 3,
                "P": ps.P * 3,
                "Q": ps.Q * 3,
                "pf": ps.pf,
                "state": ps.state,
                "label": "3-Phase",
            }

    @property
    def efficiency(self):
        snd_p = self.get_power_state("sending")["P"]
        rcv_p = self.get_power_state("receiving")["P"]
        if snd_p < 1e-9 or rcv_p < 1e-9:
            raise ValueError("Power is zero; cannot calculate efficiency.")
        if snd_p < rcv_p:
            raise ValueError("Receiving power exceeds sending power.")
        return rcv_p / snd_p * 100

    @property
    def voltage_regulation(self):
        vr = abs(self.get_power_state("receiving")["V"])
        vs = abs(self.get_power_state("sending")["V"])
        vr_nlod = vs / abs(self.tl.A)
        return (vr_nlod - vr) / vr * 100


def calc_efficiency(sending, receiving):
    if isinstance(sending, TLParameters):
        return calc_efficiency(sending * receiving, receiving)
    if isinstance(receiving, TLParameters):
        import copy

        tl = copy.deepcopy(receiving)
        tl.reverse()
        return calc_efficiency(sending, tl * sending)
    if not (isinstance(sending, PowerState) and isinstance(receiving, PowerState)):
        raise TypeError("Arguments must be PowerState or TLParameters.")
    if sending.P < 1e-9 or receiving.P < 1e-9:
        raise ValueError("Power is zero; cannot calculate efficiency.")
    if sending.P < receiving.P:
        raise ValueError("Receiving power exceeds sending power.")
    return receiving.P / sending.P * 100


def calc_voltage_regulation(tl, receiving):
    if not (isinstance(tl, TLParameters) and isinstance(receiving, PowerState)):
        raise TypeError("Arguments must be TLParameters and PowerState.")
    vr = abs(receiving.V)
    vs = abs((tl * receiving).V)
    vr_nlod = vs / abs(tl.A)
    return (vr_nlod - vr) / vr * 100
