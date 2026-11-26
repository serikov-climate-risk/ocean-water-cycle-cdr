// Weighted mean of every time step over the cells that hold a value.
#include <cmath>
#include <limits>

extern "C" void area_mean_cpp(const float *field, const double *weight, long steps, long cells,
                              double *result) {
    for (long t = 0; t < steps; ++t) {
        const float *row = field + t * cells;
        double total = 0.0, sum = 0.0;
        for (long c = 0; c < cells; ++c) {
            if (std::isfinite(row[c])) {
                total += weight[c];
                sum += weight[c] * row[c];
            }
        }
        result[t] = total > 0.0 ? sum / total : std::numeric_limits<double>::quiet_NaN();
    }
}
