# The model

This document describes **how the model computes shaft power for the reference
vessel**.

## What it computes

Given an operating point — true wind, sea state, and ship speed — the model
returns the **total shaft power [kW]** the vessel needs to hold that speed,
either **with** the wingsails contributing thrust or **without** them.

| Input | Symbol | Units | Convention |
|-------|--------|-------|------------|
| True wind speed | `tws` | m/s | — |
| True wind angle | `twa` | degrees | 0° = head wind, 180° = following wind |
| Significant wave height | `swh` | m | — |
| Mean wave angle | `mwa` | degrees | 0° = head seas, 180° = following seas |
| Ship speed through water | `v` | m/s | — |

**Output:** total shaft power in kW, clamped to be non-negative. With wind
propulsion, the result is `0` when the sails alone provide enough thrust to hold
the speed.

## Structure

The total is the sum of four physically-motivated contributions, evaluated from
the **apparent wind** (the combination of the true wind and the ship's own
motion) and the ship speed:

1. **Effective power** — the power to push the hull through still
   water; it grows with the cube of ship speed.
2. **Aerodynamic drag** — windage on the above-water hull and superstructure,
   driven by the apparent wind.
3. **Added resistance in waves** — extra power demanded by a seaway; it grows
   with the square of the significant wave height and with ship speed, and is
   largest in head seas, decaying towards following seas.
4. **Wind propulsion (sails)** — thrust from the four wingsails, driven by the
   apparent-wind dynamic pressure and a lift characteristic that depends on the
   apparent wind angle. The sails produce no useful thrust near head wind (below
   an onset angle) and are counted only when they *reduce* the net power demand.

Net shaft power is `effective + aerodynamic + wave − sail thrust` (the sail term is
omitted in the no-propulsion variant), clamped at zero.

## Mathematical formulation

The equations below are exactly what the code evaluates (see
[`core/src/lib.rs`](../core/src/lib.rs)). Let $V_w$ be the true wind speed
(`tws`), $\beta$ the true wind angle (`twa`), $H$ the significant wave height
(`swh`), $\mu$ the mean wave angle (`mwa`), and $V$ the ship speed (`v`); angles
are in degrees unless noted.

**Apparent wind** (true wind combined with the ship's own headwind):

$$u_x = V_w\cos\beta + V, \qquad u_y = V_w\sin\beta$$

$$V_a = \sqrt{u_x^2 + u_y^2}, \qquad \alpha = \bigl|\operatorname{atan2}(u_y, u_x)\bigr| \in [0^\circ, 180^\circ]$$

where $V_a$ is the apparent wind speed and $\alpha$ the apparent wind angle (so
$\cos\alpha = u_x / V_a$). The mean wave angle is likewise folded by
head/following symmetry, $\bar\mu = \bigl|\,((\mu + 180)\bmod 360) - 180\,\bigr| \in [0^\circ,180^\circ]$, with $\mu_r = \bar\mu\,\pi/180$ its value in radians.

**Effective (calm-water) power**, growing with the cube of ship speed:

$$P_E = K_{\text{hull}}\,V^3$$

**Aerodynamic drag power**, from the apparent wind on the above-water vessel:

$$P_A = K_{\text{aero}}\,V_a^2 \cos\alpha\,V$$

**Added resistance in waves**, with a directional factor that decays from head
to following seas:

$$P_W = K_{\text{wave}}\,H^2\,V^{3/2}\,\exp\!\bigl(-k_w\,\mu_r^{3}\bigr)$$

**Wind propulsion (sail) power**, from the wingsails' lift characteristic in the
apparent wind. With $s = \sin\!\bigl((\alpha - \alpha_0)\,\pi/180\bigr)$:

$$P_S = K_{\text{sail}}\,V_a^2\,\bigl(s + c_3\,s^3\bigr)\,V$$

Below the onset angle $\alpha_0$ we have $s < 0$, so $P_S < 0$ and no thrust is
credited.

**Total shaft power** (clamped at zero; the sail term contributes only when it
reduces the demand):

$$P_{\text{no WPS}} = \max\!\bigl(0,\; P_E + P_A + P_W\bigr)$$

$$P_{\text{WPS}} = \max\!\bigl(0,\; P_E + P_A + P_W - \max(0,\,P_S)\bigr)$$

The coefficients are the fixed constants in [`core/src/lib.rs`](../core/src/lib.rs):

| Symbol | Constant | Value |
|--------|----------|-------|
| $K_{\text{hull}}$ | `K_HULL` | `4.134483888679617` |
| $K_{\text{aero}}$ | `K_AERO` | `0.153125` |
| $K_{\text{wave}}$ | `K_WAVE` | `11.139517721321859` |
| $k_w$ | `WAVE_ANGLE_DECAY` | `0.2893518518518519` |
| $K_{\text{sail}}$ | `K_SAIL` | `0.85903125` |
| $\alpha_0$ | `SAIL_ONSET_DEG` | `10` (degrees) |
| $c_3$ | `SAIL_NONLINEARITY` | `0.15` |

## Assumptions and limitations

- **Single vessel, single loading condition.** The coefficients are fixed for
  the reference vessel and are not user-tunable; the model does not represent
  other ships, draughts, or trim.
- **Quasi-steady.** Each evaluation is an independent steady-state operating
  point — no manoeuvring, acceleration, seakeeping dynamics, currents, or
  shallow-water effects are modelled.
- **Aggregate shaft power.** The output is the mechanical power delivered to the
  propeller. The controllable-pitch propeller and the (hypothetical) electric
  drivetrain are represented only through this single figure — propeller and
  engine efficiency curves and drivetrain losses are not modelled separately.
- **Port/starboard symmetry.** Wind and wave angles are folded to
  $[0^\circ, 180^\circ]$, so the result depends only on the magnitude of the
  off-bow angle, not its side.
- **Non-negative output.** Total power is clamped at zero; when the sails alone
  exceed the resistance, the model reports `0` rather than crediting surplus
  thrust as generated power.
- **Typical seagoing range.** The model is intended for moderate wind, wave, and
  speed conditions; values far outside normal operation are accepted but
  unvalidated.
- **A benchmark, not an engineering tool.** It provides a common, reproducible
  power model for comparing weather-routing and speed-optimization methods — not
  a substitute for vessel-specific naval-architecture or engineering analysis.
