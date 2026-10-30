//! SWOPP3 performance model — shaft-power prediction for a wind-assisted ship.
//!
//! The total shaft power is the sum of four physical contributions — hull
//! resistance, aerodynamic drag, added resistance in waves, and (optionally)
//! sail thrust. The coefficients below are fixed for a single reference vessel.

#![forbid(unsafe_code)]

// Folded model coefficients (fixed for the reference vessel). These are
// pre-combined, opaque constants — each rolls up the relevant physical
// quantities into a single multiplier for its contribution.
const K_HULL: f64 = 4.134_483_888_679_617; // hull resistance:  K_HULL * v^3
const K_AERO: f64 = 0.153_125; // aerodynamic drag
const K_WAVE: f64 = 11.139_517_721_321_859; // added resistance in waves
const WAVE_ANGLE_DECAY: f64 = 0.289_351_851_851_851_9; // wave directional decay
const K_SAIL: f64 = 0.859_031_25; // sail thrust
const SAIL_ONSET_DEG: f64 = 10.0; // apparent-wind angle below which sails produce no thrust
const SAIL_NONLINEARITY: f64 = 0.15; // sail polar nonlinearity

fn map_angle_to_180_180(angle: f64) -> f64 {
    ((angle + 180.0) % 360.0) - 180.0
}

/// Total shaft power [kW] for a single operating point. `wps` toggles sail
/// thrust. This is the one implementation behind every public function (scalar,
/// batch, FFI, and Python).
#[inline(always)]
fn power_kw(tws: f64, twa: f64, swh: f64, mwa: f64, v: f64, wps: bool) -> f64 {
    let twa_rad = twa.to_radians();
    let ux = tws * twa_rad.cos() + v;
    let uy = tws * twa_rad.sin();
    let aws2 = ux * ux + uy * uy;

    // Apparent-wind angle and mean wave angle, folded to [0, 180] degrees.
    let awa = map_angle_to_180_180(uy.atan2(ux).to_degrees()).abs();
    let mwa = map_angle_to_180_180(mwa).abs().to_radians();

    let hull = K_HULL * v * v * v;
    let aero = K_AERO * aws2 * awa.to_radians().cos() * v;
    let wave = K_WAVE * swh * swh * (-WAVE_ANGLE_DECAY * mwa * mwa * mwa).exp() * v * v.sqrt();

    let mut power = hull + aero + wave;

    if wps {
        let s = (awa - SAIL_ONSET_DEG).to_radians().sin();
        let thrust = K_SAIL * aws2 * (s + SAIL_NONLINEARITY * s * s * s) * v;
        power -= thrust.max(0.0);
    }

    power.max(0.0)
}

/// Predicts the total shaft power requirement for a wind-assisted ship under specified wind and wave conditions, **including wind propulsion system (WPS) sail thrust**.
///
/// This function implements the SWOPP3 performance model, combining hydrodynamic resistance, wave added resistance,
/// aerodynamic drag, and sail thrust. All model coefficients are fixed for a single reference vessel.
///
/// # Arguments
///
/// - `tws_ms`: True wind speed in meters per second (m/s)
/// - `twa_deg`: True wind angle in degrees (0° = head wind)
/// - `swh_m`: Significant wave height in meters (m)
/// - `mwa_deg`: Mean wave angle in degrees (0° = head seas)
/// - `ship_speed_ms`: Ship speed through water in meters per second (m/s)
///
/// # Returns
///
/// - Total shaft power requirement in kilowatts (kW). Returns 0 if sails provide sufficient thrust for the given conditions.
///
/// # Example (Rust)
/// ```rust
/// let power_kw = swopp3_performance_model::predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0);
/// println!("Required shaft power: {:.2} kW", power_kw);
/// ```
pub fn predict_with_wps(
    tws_ms: f64,
    twa_deg: f64,
    swh_m: f64,
    mwa_deg: f64,
    ship_speed_ms: f64,
) -> f64 {
    power_kw(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms, true)
}

/// Predicts the total shaft power requirement for a ship under specified wind and wave conditions, **excluding wind propulsion system (WPS) sail thrust**.
///
/// This function implements the SWOPP3 performance model, combining hydrodynamic resistance, wave added resistance,
/// and aerodynamic drag. All model coefficients are fixed for a single reference vessel.
///
/// # Arguments
///
/// - `tws_ms`: True wind speed in meters per second (m/s)
/// - `twa_deg`: True wind angle in degrees (0° = head wind)
/// - `swh_m`: Significant wave height in meters (m)
/// - `mwa_deg`: Mean wave angle in degrees (0° = head seas)
/// - `ship_speed_ms`: Ship speed through water in meters per second (m/s)
///
/// # Returns
///
/// - Total shaft power requirement in kilowatts (kW).
///
/// # Example (Rust)
/// ```rust
/// let power_kw = swopp3_performance_model::predict_no_wps(12.0, 60.0, 2.0, 45.0, 8.0);
/// println!("Required shaft power: {:.2} kW", power_kw);
/// ```
pub fn predict_no_wps(
    tws_ms: f64,
    twa_deg: f64,
    swh_m: f64,
    mwa_deg: f64,
    ship_speed_ms: f64,
) -> f64 {
    power_kw(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms, false)
}

// ---------------------------------------------------------------------------
// Vectorized (batch) API
// ---------------------------------------------------------------------------

fn predict_batch(
    tws: &[f64],
    twa: &[f64],
    swh: &[f64],
    mwa: &[f64],
    v: &[f64],
    out: &mut [f64],
    wps: bool,
) {
    let n = out.len();
    assert!(
        tws.len() == n && twa.len() == n && swh.len() == n && mwa.len() == n && v.len() == n,
        "all input slices and the output slice must have the same length"
    );
    for i in 0..n {
        out[i] = power_kw(tws[i], twa[i], swh[i], mwa[i], v[i], wps);
    }
}

/// Vectorized [`predict_with_wps`] — writes one power value per input tuple into
/// `out`. All slices must have the same length as `out`.
///
/// # Example
/// ```rust
/// use swopp3_performance_model::predict_with_wps_batch;
/// let tws = [12.0, 10.0];
/// let twa = [60.0, 50.0];
/// let swh = [2.0, 2.0];
/// let mwa = [45.0, 90.0];
/// let v = [8.0, 5.144];
/// let mut out = [0.0; 2];
/// predict_with_wps_batch(&tws, &twa, &swh, &mwa, &v, &mut out);
/// assert!((out[0] - 2329.128_382_522_68).abs() < 1e-6);
/// ```
pub fn predict_with_wps_batch(
    tws: &[f64],
    twa: &[f64],
    swh: &[f64],
    mwa: &[f64],
    v: &[f64],
    out: &mut [f64],
) {
    predict_batch(tws, twa, swh, mwa, v, out, true)
}

/// Vectorized [`predict_no_wps`] — writes one power value per input tuple into
/// `out`. All slices must have the same length as `out`.
///
/// # Example
/// ```rust
/// use swopp3_performance_model::predict_no_wps_batch;
/// let mut out = [0.0; 1];
/// predict_no_wps_batch(&[12.0], &[60.0], &[2.0], &[45.0], &[8.0], &mut out);
/// assert!((out[0] - 3292.232_247_208_213_7).abs() < 1e-6);
/// ```
pub fn predict_no_wps_batch(
    tws: &[f64],
    twa: &[f64],
    swh: &[f64],
    mwa: &[f64],
    v: &[f64],
    out: &mut [f64],
) {
    predict_batch(tws, twa, swh, mwa, v, out, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absolute tolerance for golden-value comparisons [kW].
    const TOL: f64 = 1e-6;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < TOL,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    // Golden values pin the model output so it cannot drift silently. They are
    // cross-checked against the C ABI and the differentiable (NumPy/JAX)
    // implementation for the same inputs.

    #[test]
    fn golden_with_wps() {
        assert_close(
            predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0),
            2329.128_382_522_68,
        );
        assert_close(
            predict_with_wps(10.0, 50.0, 2.0, 90.0, 5.144),
            511.122_048_915_490_6,
        );
    }

    #[test]
    fn golden_no_wps() {
        assert_close(
            predict_no_wps(12.0, 60.0, 2.0, 45.0, 8.0),
            3292.232_247_208_213_7,
        );
        assert_close(
            predict_no_wps(10.0, 50.0, 2.0, 90.0, 5.144),
            858.622_917_938_654_4,
        );
    }

    #[test]
    fn power_is_never_negative() {
        // Strong following wind/sea, low speed: components may go negative but
        // the reported shaft power is clamped at zero.
        assert!(predict_with_wps(20.0, 110.0, 0.0, 0.0, 1.0) >= 0.0);
        assert!(predict_no_wps(0.0, 0.0, 0.0, 0.0, 0.0) >= 0.0);
    }

    #[test]
    fn wps_never_costs_more_than_no_wps() {
        // Sail thrust can only ever reduce (or not change) required power.
        for &twa in &[0.0, 45.0, 90.0, 135.0, 180.0] {
            let with = predict_with_wps(12.0, twa, 2.0, twa, 8.0);
            let without = predict_no_wps(12.0, twa, 2.0, twa, 8.0);
            assert!(
                with <= without + TOL,
                "WPS increased power at twa={twa}: {with} > {without}"
            );
        }
    }

    #[test]
    fn golden_batch() {
        let mut out = [0.0; 2];
        predict_with_wps_batch(
            &[12.0, 10.0],
            &[60.0, 50.0],
            &[2.0, 2.0],
            &[45.0, 90.0],
            &[8.0, 5.144],
            &mut out,
        );
        assert_close(out[0], 2329.128_382_522_68);
        assert_close(out[1], 511.122_048_915_490_6);

        predict_no_wps_batch(
            &[12.0, 10.0],
            &[60.0, 50.0],
            &[2.0, 2.0],
            &[45.0, 90.0],
            &[8.0, 5.144],
            &mut out,
        );
        assert_close(out[0], 3292.232_247_208_213_7);
        assert_close(out[1], 858.622_917_938_654_4);
    }

    #[test]
    fn batch_matches_scalar() {
        // The batch path must reproduce the scalar functions exactly across the
        // whole input domain (they share one implementation).
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 5000;
        let (mut tws, mut twa, mut swh, mut mwa, mut v) = (
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
        );
        for i in 0..n {
            tws[i] = next() * 25.0;
            twa[i] = next() * 360.0;
            swh[i] = next() * 8.0;
            mwa[i] = next() * 360.0;
            v[i] = 0.5 + next() * 11.5;
        }
        let mut out = vec![0.0; n];

        predict_with_wps_batch(&tws, &twa, &swh, &mwa, &v, &mut out);
        for i in 0..n {
            let scalar = predict_with_wps(tws[i], twa[i], swh[i], mwa[i], v[i]);
            assert_eq!(out[i], scalar, "with_wps mismatch at {i}");
        }

        predict_no_wps_batch(&tws, &twa, &swh, &mwa, &v, &mut out);
        for i in 0..n {
            let scalar = predict_no_wps(tws[i], twa[i], swh[i], mwa[i], v[i]);
            assert_eq!(out[i], scalar, "no_wps mismatch at {i}");
        }
    }
}
