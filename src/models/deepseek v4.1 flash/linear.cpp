/**
 * V4.1单token线性层与归一化实现。
 */
#include "models/deepseek v4.1 flash/linear.h"

#include "ops/iq_quant.h"

#include <cmath>
#include <algorithm>
#include <vector>
#include <utility>
#include <cstdint>
#include <stdexcept>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <mutex>

namespace dsv41 {

namespace {
struct CpuLinearStat { double ms = 0.0; uint64_t calls = 0; uint64_t bytes = 0; };
std::map<std::string, CpuLinearStat> gCpuLinear;
std::mutex gCpuLinearMutex;

struct CpuLinearReporter {
    ~CpuLinearReporter() {
        if (std::getenv("DSV41_CPU_TOP") == nullptr) {
            return;
        }
        std::vector<std::pair<std::string, CpuLinearStat>> rows(gCpuLinear.begin(), gCpuLinear.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            return a.second.ms > b.second.ms;
        });
        for (const auto& row : rows) {
            std::fprintf(stderr, "cpu-linear %-42s ms=%9.1f calls=%llu mb=%8.1f\n",
                         row.first.c_str(), row.second.ms,
                         static_cast<unsigned long long>(row.second.calls),
                         row.second.bytes / (1024.0 * 1024.0));
        }
    }
};
CpuLinearReporter gCpuLinearReporter;
}  // namespace


void cpu_linear_totals(double& ms, double& mb) {
    std::lock_guard<std::mutex> lock(gCpuLinearMutex);
    ms = 0.0;
    double bytes = 0.0;
    for (const auto& kv : gCpuLinear) {
        ms += kv.second.ms;
        bytes += static_cast<double>(kv.second.bytes);
    }
    mb = bytes / (1024.0 * 1024.0);
}

bool linear(const gguf::Model& model, const std::string& name,
            const std::vector<float>& x, std::vector<float>& y) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->dims.size() != 2 || tensor->owner == nullptr) {
        return false;
    }
    const size_t cols = static_cast<size_t>(tensor->dims[0]);
    const size_t rows = static_cast<size_t>(tensor->dims[1]);
    if (x.size() != cols || rows == 0) {
        return false;
    }
    std::vector<float> xq;
    if (std::getenv("DSV41_Q8_ACT") != nullptr &&
        (tensor->type == 8 || tensor->type == 14 || tensor->type == 19)) {
        xq.resize(cols);
        for (size_t b = 0; b < cols; b += 32) {
            const size_t n = std::min<size_t>(32, cols - b);
            float amax = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                amax = std::max(amax, std::fabs(x[b + i]));
            }
            const float d = amax / 127.0f;
            if (d == 0.0f) {
                for (size_t i = 0; i < n; ++i) {
                    xq[b + i] = 0.0f;
                }
                continue;
            }
            const float id = 1.0f / d;
            for (size_t i = 0; i < n; ++i) {
                xq[b + i] = std::round(x[b + i] * id) * d;
            }
        }
    }
    const std::vector<float>& xx = xq.empty() ? x : xq;
    const size_t rowBytes = static_cast<size_t>(tensor->bytes / static_cast<uint64_t>(rows));
    const auto cpuStart = std::chrono::steady_clock::now();
    std::vector<unsigned char> raw(static_cast<size_t>(tensor->bytes));
    tensor->owner->read_at(tensor->owner->dataOffset + tensor->offset,
                           raw.data(), raw.size());
    std::vector<float> row(cols);
    y.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        const unsigned char* src = raw.data() + r * rowBytes;
        iq::dequantize_cpu(tensor->type, src, row.data(), cols);
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(row[c]) * xx[c];
        }
        y[r] = static_cast<float>(acc);
    }
    {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cpuStart).count();
        std::lock_guard<std::mutex> lock(gCpuLinearMutex);
        auto& stat = gCpuLinear[name];
        stat.ms += ms;
        ++stat.calls;
        stat.bytes += tensor->bytes;
    }
    return true;
}

bool rmsnorm(const gguf::Model& model, const std::string& name,
             std::vector<float>& x, float eps) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->dims.size() != 1 || tensor->owner == nullptr ||
        tensor->type != 0 || tensor->dims[0] != x.size()) {
        return false;
    }
    std::vector<float> weight(x.size());
    tensor->owner->read_at(tensor->owner->dataOffset + tensor->offset,
                           weight.data(), weight.size() * sizeof(float));
    double sum = 0.0;
    for (float value : x) {
        sum += static_cast<double>(value) * value;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = x[i] * scale * weight[i];
    }
    return true;
}

bool read_f32(const gguf::Model& model, const std::string& name,
              std::vector<float>& y) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->owner == nullptr || tensor->type != 0) {
        return false;
    }
    size_t count = 1;
    for (uint64_t dim : tensor->dims) {
        count *= static_cast<size_t>(dim);
    }
    y.resize(count);
    tensor->owner->read_at(tensor->owner->dataOffset + tensor->offset,
                           y.data(), count * sizeof(float));
    return true;
}

bool linear_grouped(const gguf::Model& model, const std::string& name,
                    const std::vector<float>& x, int groups,
                    std::vector<float>& y) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->owner == nullptr || groups <= 0 ||
        (tensor->dims.size() != 2 && tensor->dims.size() != 3)) {
        return false;
    }
    const size_t cols = static_cast<size_t>(tensor->dims[0]);
    size_t rows = 0;
    size_t rowBytes = 0;
    if (tensor->dims.size() == 3) {
        if (static_cast<int>(tensor->dims[2]) != groups) {
            return false;
        }
        rows = static_cast<size_t>(tensor->dims[1]);
        rowBytes = static_cast<size_t>(tensor->bytes /
            (static_cast<uint64_t>(rows) * groups));
    } else {
        if (tensor->dims[1] % static_cast<uint64_t>(groups) != 0) {
            return false;
        }
        rows = static_cast<size_t>(tensor->dims[1]) / static_cast<size_t>(groups);
        rowBytes = static_cast<size_t>(tensor->bytes / tensor->dims[1]);
    }
    if (x.size() != cols * static_cast<size_t>(groups) || rows == 0) {
        return false;
    }
    std::vector<unsigned char> raw(static_cast<size_t>(tensor->bytes));
    tensor->owner->read_at(tensor->owner->dataOffset + tensor->offset,
                           raw.data(), raw.size());
    std::vector<float> row(cols);
    y.resize(rows * static_cast<size_t>(groups));
    for (int g = 0; g < groups; ++g) {
        const float* xg = x.data() + static_cast<size_t>(g) * cols;
        for (size_t r = 0; r < rows; ++r) {
            const unsigned char* src = raw.data() +
                (static_cast<size_t>(g) * rows + r) * rowBytes;
            iq::dequantize_cpu(tensor->type, src, row.data(), cols);
            double acc = 0.0;
            for (size_t c = 0; c < cols; ++c) {
                acc += static_cast<double>(row[c]) * xg[c];
            }
            y[static_cast<size_t>(g) * rows + r] = static_cast<float>(acc);
        }
    }
    return true;
}

}  // namespace dsv41
