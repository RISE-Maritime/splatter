#include <stdio.h>
#include <stddef.h>

// Declare the functions as provided by the FFI
extern double swopp3_performance_model_predict_with_wps(double, double, double, double, double);
extern double swopp3_performance_model_predict_no_wps(double, double, double, double, double);
extern void swopp3_performance_model_predict_with_wps_batch(
    const double *, const double *, const double *, const double *, const double *,
    double *, size_t);
extern void swopp3_performance_model_predict_no_wps_batch(
    const double *, const double *, const double *, const double *, const double *,
    double *, size_t);

int main() {
    double result1 = swopp3_performance_model_predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0);
    double result2 = swopp3_performance_model_predict_no_wps(12.0, 60.0, 2.0, 45.0, 8.0);

    printf("predict_with_wps: %.2f\n", result1);
    printf("predict_no_wps: %.2f\n", result2);

    // Vectorized API
    const double tws[2] = {12.0, 10.0};
    const double twa[2] = {60.0, 50.0};
    const double swh[2] = {2.0, 2.0};
    const double mwa[2] = {45.0, 90.0};
    const double v[2] = {8.0, 5.144};
    double out[2] = {0};

    swopp3_performance_model_predict_with_wps_batch(tws, twa, swh, mwa, v, out, 2);
    printf("predict_with_wps_batch: %.2f %.2f\n", out[0], out[1]);

    swopp3_performance_model_predict_no_wps_batch(tws, twa, swh, mwa, v, out, 2);
    printf("predict_no_wps_batch: %.2f %.2f\n", out[0], out[1]);

    return 0;
}
