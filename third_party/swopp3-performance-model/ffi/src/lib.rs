use swopp3_performance_model;

/// Predicts the total shaft power requirement for a wind-assisted ship under specified wind and wave conditions, including wind propulsion system (WPS) sail thrust.
///
/// # Arguments
/// - `tws_ms`: True wind speed in meters per second (m/s)
/// - `twa_deg`: True wind angle in degrees (0° = head wind)
/// - `swh_m`: Significant wave height in meters (m)
/// - `mwa_deg`: Mean wave angle in degrees (0° = head seas)
/// - `ship_speed_ms`: Ship speed through water in meters per second (m/s)
///
/// # Returns
/// - Total shaft power requirement in kilowatts (kW). Returns 0 if sails provide sufficient thrust.
///
/// # Example
/// ```c
/// double power_kw = swopp3_performance_model_predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0);
/// printf("Required shaft power: %.2f kW\n", power_kw);
/// ```
#[no_mangle]
pub extern "C" fn swopp3_performance_model_predict_with_wps(
    tws_ms: f64,
    twa_deg: f64,
    swh_m: f64,
    mwa_deg: f64,
    ship_speed_ms: f64,
) -> f64 {
    swopp3_performance_model::predict_with_wps(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)
}

/// Predicts the total shaft power requirement for a ship under specified wind and wave conditions, excluding wind propulsion system (WPS) sail thrust.
///
/// # Arguments
/// - `tws_ms`: True wind speed in meters per second (m/s)
/// - `twa_deg`: True wind angle in degrees (0° = head wind)
/// - `swh_m`: Significant wave height in meters (m)
/// - `mwa_deg`: Mean wave angle in degrees (0° = head seas)
/// - `ship_speed_ms`: Ship speed through water in meters per second (m/s)
///
/// # Returns
/// - Total shaft power requirement in kilowatts (kW).
///
/// # Example
/// ```c
/// double power_kw = swopp3_performance_model_predict_no_wps(12.0, 60.0, 2.0, 45.0, 8.0);
/// printf("Required shaft power: %.2f kW\n", power_kw);
/// ```
#[no_mangle]
pub extern "C" fn swopp3_performance_model_predict_no_wps(
    tws_ms: f64,
    twa_deg: f64,
    swh_m: f64,
    mwa_deg: f64,
    ship_speed_ms: f64,
) -> f64 {
    swopp3_performance_model::predict_no_wps(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)
}

/// Vectorized variant of `swopp3_performance_model_predict_with_wps`.
///
/// Computes one power value per input tuple. The five input arrays and the
/// output array must each point to `n` contiguous `double` values. Results are
/// written to `out`, which must be allocated by the caller. Does nothing if
/// `n == 0`.
///
/// # Arguments
/// - `tws_ms`, `twa_deg`, `swh_m`, `mwa_deg`, `ship_speed_ms`: input arrays of length `n`
/// - `out`: output array of length `n` (caller-allocated), receives power in kW
/// - `n`: number of elements
///
/// # Safety
/// Each pointer must be non-null and valid for `n` `double` values; `out` must
/// be valid for writes. The input and output ranges must not overlap.
#[no_mangle]
pub unsafe extern "C" fn swopp3_performance_model_predict_with_wps_batch(
    tws_ms: *const f64,
    twa_deg: *const f64,
    swh_m: *const f64,
    mwa_deg: *const f64,
    ship_speed_ms: *const f64,
    out: *mut f64,
    n: usize,
) {
    if n == 0 {
        return;
    }
    swopp3_performance_model::predict_with_wps_batch(
        std::slice::from_raw_parts(tws_ms, n),
        std::slice::from_raw_parts(twa_deg, n),
        std::slice::from_raw_parts(swh_m, n),
        std::slice::from_raw_parts(mwa_deg, n),
        std::slice::from_raw_parts(ship_speed_ms, n),
        std::slice::from_raw_parts_mut(out, n),
    );
}

/// Vectorized variant of `swopp3_performance_model_predict_no_wps`.
///
/// See `swopp3_performance_model_predict_with_wps_batch` for the array/length
/// contract.
///
/// # Safety
/// Each pointer must be non-null and valid for `n` `double` values; `out` must
/// be valid for writes. The input and output ranges must not overlap.
#[no_mangle]
pub unsafe extern "C" fn swopp3_performance_model_predict_no_wps_batch(
    tws_ms: *const f64,
    twa_deg: *const f64,
    swh_m: *const f64,
    mwa_deg: *const f64,
    ship_speed_ms: *const f64,
    out: *mut f64,
    n: usize,
) {
    if n == 0 {
        return;
    }
    swopp3_performance_model::predict_no_wps_batch(
        std::slice::from_raw_parts(tws_ms, n),
        std::slice::from_raw_parts(twa_deg, n),
        std::slice::from_raw_parts(swh_m, n),
        std::slice::from_raw_parts(mwa_deg, n),
        std::slice::from_raw_parts(ship_speed_ms, n),
        std::slice::from_raw_parts_mut(out, n),
    );
}
