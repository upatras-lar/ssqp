// Python's integer and float rounding rules and NumPy's arange, linspace,
// percentile and median, so that the C++ code matches the Python examples to
// the last bit

#pragma once

#include <cmath>
#include <vector>

namespace ssqp
{
namespace python
{
namespace go2
{

inline int floordiv(const int a, const int b)
{
    int q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0)))
    {
        --q;
    }
    return q;
}

inline int pymod(const int a, const int b)
{
    return a - b * floordiv(a, b);
}

inline double pyfmod(const double a, const double b)
{
    double mod = std::fmod(a, b);
    if (mod != 0.0)
    {
        if ((b < 0) != (mod < 0))
        {
            mod += b;
        }
    }
    else
    {
        mod = std::copysign(0.0, b);
    }
    return mod;
}

inline int pyround(const double x)
{
    return static_cast<int>(std::nearbyint(x));
}

inline std::vector<double> arange(const double start, const double stop,
                                  const double step)
{
    const double        length = std::ceil((stop - start) / step);
    std::vector<double> out;
    if (!(length > 0))
    {
        return out;
    }
    const int n = static_cast<int>(length);
    out.resize(n);
    out[0] = start;
    if (n > 1)
    {
        out[1]             = start + step;
        const double delta = out[1] - out[0];
        for (int i = 2; i < n; ++i)
        {
            out[i] = start + i * delta;
        }
    }
    return out;
}

inline std::vector<double> linspace(const double start, const double stop,
                                    const int num)
{
    std::vector<double> out(num);
    const int           div   = num - 1;
    const double        delta = stop - start;
    const double        step  = delta / div;
    for (int i = 0; i < num; ++i)
    {
        out[i] = (step == 0.0 ? i / double(div) * delta : i * step) + start;
    }
    if (num > 1)
    {
        out[num - 1] = stop;
    }
    return out;
}

// NumPy's percentile with its default linear method, of sorted values
inline double percentile(const std::vector<double> &sorted, const double q)
{
    const int    n             = static_cast<int>(sorted.size());
    const double virtual_index = (n - 1) * (q / 100);
    if (virtual_index >= n - 1)
    {
        return sorted[n - 1];
    }
    const int    previous = static_cast<int>(std::floor(virtual_index));
    const double a = sorted[previous], b = sorted[previous + 1];
    const double t    = virtual_index - previous;
    const double diff = b - a;
    return t >= 0.5 ? b - diff * (1 - t) : a + diff * t;
}

// NumPy's median of sorted values
inline double median(const std::vector<double> &sorted)
{
    const size_t n = sorted.size();
    if (n % 2)
    {
        return sorted[n / 2];
    }
    return (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

}
}
}
