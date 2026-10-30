use ::swopp3_performance_model::{
    predict_no_wps as core_predict_no_wps, predict_no_wps_batch as core_predict_no_wps_batch,
    predict_with_wps as core_predict_with_wps,
    predict_with_wps_batch as core_predict_with_wps_batch,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Predicts the total shaft power requirement for a wind-assisted ship under specified wind and wave conditions, including wind propulsion system (WPS) sail thrust.
///
/// Args:
///     tws_ms (float): True wind speed in meters per second (m/s)
///     twa_deg (float): True wind angle in degrees (0° = head wind)
///     swh_m (float): Significant wave height in meters (m)
///     mwa_deg (float): Mean wave angle in degrees (0° = head seas)
///     ship_speed_ms (float): Ship speed through water in meters per second (m/s)
///
/// Returns:
///     float: Total shaft power requirement in kilowatts (kW). Returns 0 if sails provide sufficient thrust.
///
/// Example:
///     >>> from swopp3_performance_model import predict_with_wps
///     >>> power_kw = predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0)
///     >>> print(f"Required shaft power: {power_kw:.2f} kW")
#[pyfunction(text_signature = "(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)")]
fn predict_with_wps(
    tws_ms: f64,
    twa_deg: f64,
    swh_m: f64,
    mwa_deg: f64,
    ship_speed_ms: f64,
) -> f64 {
    core_predict_with_wps(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)
}

/// Predicts the total shaft power requirement for a ship under specified wind and wave conditions, excluding wind propulsion system (WPS) sail thrust.
///
/// Args:
///     tws_ms (float): True wind speed in meters per second (m/s)
///     twa_deg (float): True wind angle in degrees (0° = head wind)
///     swh_m (float): Significant wave height in meters (m)
///     mwa_deg (float): Mean wave angle in degrees (0° = head seas)
///     ship_speed_ms (float): Ship speed through water in meters per second (m/s)
///
/// Returns:
///     float: Total shaft power requirement in kilowatts (kW).
///
/// Example:
///     >>> from swopp3_performance_model import predict_no_wps
///     >>> power_kw = predict_no_wps(12.0, 60.0, 2.0, 45.0, 8.0)
///     >>> print(f"Required shaft power: {power_kw:.2f} kW")
#[pyfunction(text_signature = "(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)")]
fn predict_no_wps(tws_ms: f64, twa_deg: f64, swh_m: f64, mwa_deg: f64, ship_speed_ms: f64) -> f64 {
    core_predict_no_wps(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)
}

/// Shared implementation for the vectorized functions. Inputs are five 1-D,
/// C-contiguous float64 numpy arrays of equal length; returns a new float64
/// array of the same length. The model is evaluated with the GIL released.
fn predict_batch_impl<'py>(
    py: Python<'py>,
    tws_ms: PyReadonlyArray1<'py, f64>,
    twa_deg: PyReadonlyArray1<'py, f64>,
    swh_m: PyReadonlyArray1<'py, f64>,
    mwa_deg: PyReadonlyArray1<'py, f64>,
    ship_speed_ms: PyReadonlyArray1<'py, f64>,
    wps: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let contiguous = |a: &PyReadonlyArray1<'py, f64>| -> PyResult<()> {
        a.as_slice().map(|_| ()).map_err(|_| {
            PyValueError::new_err(
                "input arrays must be 1-D and C-contiguous (use numpy.ascontiguousarray)",
            )
        })
    };
    contiguous(&tws_ms)?;
    contiguous(&twa_deg)?;
    contiguous(&swh_m)?;
    contiguous(&mwa_deg)?;
    contiguous(&ship_speed_ms)?;

    let tws = tws_ms.as_slice().unwrap();
    let twa = twa_deg.as_slice().unwrap();
    let swh = swh_m.as_slice().unwrap();
    let mwa = mwa_deg.as_slice().unwrap();
    let v = ship_speed_ms.as_slice().unwrap();

    let n = tws.len();
    if twa.len() != n || swh.len() != n || mwa.len() != n || v.len() != n {
        return Err(PyValueError::new_err(
            "all input arrays must have the same length",
        ));
    }

    let mut out = vec![0.0_f64; n];
    py.allow_threads(|| {
        if wps {
            core_predict_with_wps_batch(tws, twa, swh, mwa, v, &mut out);
        } else {
            core_predict_no_wps_batch(tws, twa, swh, mwa, v, &mut out);
        }
    });
    Ok(out.into_pyarray_bound(py))
}

/// Vectorized predict_with_wps over numpy arrays.
///
/// Args:
///     tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms (numpy.ndarray):
///         1-D float64 arrays of equal length.
///
/// Returns:
///     numpy.ndarray: float64 array of shaft power (kW), one per input tuple.
#[pyfunction(text_signature = "(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)")]
fn predict_with_wps_batch<'py>(
    py: Python<'py>,
    tws_ms: PyReadonlyArray1<'py, f64>,
    twa_deg: PyReadonlyArray1<'py, f64>,
    swh_m: PyReadonlyArray1<'py, f64>,
    mwa_deg: PyReadonlyArray1<'py, f64>,
    ship_speed_ms: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    predict_batch_impl(py, tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms, true)
}

/// Vectorized predict_no_wps over numpy arrays. See `predict_with_wps_batch`.
#[pyfunction(text_signature = "(tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms)")]
fn predict_no_wps_batch<'py>(
    py: Python<'py>,
    tws_ms: PyReadonlyArray1<'py, f64>,
    twa_deg: PyReadonlyArray1<'py, f64>,
    swh_m: PyReadonlyArray1<'py, f64>,
    mwa_deg: PyReadonlyArray1<'py, f64>,
    ship_speed_ms: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    predict_batch_impl(py, tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms, false)
}

#[pymodule]
fn swopp3_performance_model(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(predict_with_wps, m)?)?;
    m.add_function(wrap_pyfunction!(predict_no_wps, m)?)?;
    m.add_function(wrap_pyfunction!(predict_with_wps_batch, m)?)?;
    m.add_function(wrap_pyfunction!(predict_no_wps_batch, m)?)?;
    Ok(())
}
