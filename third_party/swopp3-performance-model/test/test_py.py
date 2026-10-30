import numpy as np

import swopp3_performance_model

result1 = swopp3_performance_model.predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0)
result2 = swopp3_performance_model.predict_no_wps(12.0, 60.0, 2.0, 45.0, 8.0)

print(f"predict_with_wps: {result1:.2f}")
print(f"predict_no_wps: {result2:.2f}")

# Vectorized API: must agree with the scalar functions.
tws = np.array([12.0, 10.0])
twa = np.array([60.0, 50.0])
swh = np.array([2.0, 2.0])
mwa = np.array([45.0, 90.0])
v = np.array([8.0, 5.144])

batch_with = swopp3_performance_model.predict_with_wps_batch(tws, twa, swh, mwa, v)
batch_no = swopp3_performance_model.predict_no_wps_batch(tws, twa, swh, mwa, v)
print(f"predict_with_wps_batch: {batch_with}")
print(f"predict_no_wps_batch: {batch_no}")

assert abs(batch_with[0] - result1) < 1e-9
assert abs(batch_no[0] - result2) < 1e-9
print("batch matches scalar: OK")
