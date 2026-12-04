#include <algorithm>
/**
 * V4.1 Engram查表与门控实现。
 */
#include "models/deepseek v4.1 flash/engram.h"

#include "models/deepseek v4.1 flash/linear.h"
#include "ops/iq_quant.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace dsv41 {
namespace {

constexpr int kHidden = 5120;
constexpr int kHc = 4;

int engram_index(const Config& config, int layer) {
    for (size_t i = 0; i < config.engramLayers.size(); ++i) {
        if (config.engramLayers[i] == layer) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

template <typename T>
bool read_values(const gguf::Model& model, const std::string& name,
                 std::vector<T>& values, uint32_t type) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->type != type || tensor->dims.empty()) {
        return false;
    }
    size_t count = 1;
    for (uint64_t dim : tensor->dims) {
        count *= static_cast<size_t>(dim);
    }
    values.resize(count);
    model.read_tensor(*tensor, values.data(), count * sizeof(T));
    return true;
}

std::vector<float> rms(const float* x, int n, float eps = 1e-6f) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i]) * x[i];
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / n) + eps);
    std::vector<float> out(n);
    for (int i = 0; i < n; ++i) {
        out[i] = x[i] * scale;
    }
    return out;
}

}  // namespace

bool engram_ids(const gguf::Model& model, const Config& config, int layer,
                int token, const std::vector<int>& prev,
                std::vector<int32_t>& ids) {
    const int e = engram_index(config, layer);
    if (e < 0 || config.engramHeads <= 0 || config.engramNgram < 2) {
        return false;
    }
    const int nCols = (config.engramNgram - 1) * config.engramHeads;
    std::vector<int32_t> tokenMap = config.engramTokenMap;
    std::vector<int64_t> primes = config.engramPrimes;
    std::vector<int64_t> offsets = config.engramOffsets;
    std::vector<int64_t> mult = config.engramMultipliers;
    if (tokenMap.empty()) {
        if (!read_values(model, "engram_token_map.weight", tokenMap, 26)) {
            return false;
        }
    }
    if (primes.empty()) {
        if (!read_values(model, "engram_primes.weight", primes, 27) ||
            !read_values(model, "engram_offsets.weight", offsets, 27) ||
            !read_values(model, "engram_multipliers.weight", mult, 27)) {
            return false;
        }
    }
    if (primes.size() < static_cast<size_t>(2 * nCols) ||
        offsets.size() < static_cast<size_t>(2 * nCols) ||
        mult.size() < static_cast<size_t>(2 * config.engramNgram) ||
        config.engramPad < 0 ||
        static_cast<size_t>(config.engramPad) >= tokenMap.size()) {
        return false;
    }
    const int32_t pad = tokenMap[config.engramPad];
    const auto cid = [&](int t) -> int32_t {
        if (t < 0 || static_cast<size_t>(t) >= tokenMap.size()) {
            return -1;
        }
        return tokenMap[t];
    };
    int32_t toks[4] = {pad, pad, pad, pad};
    bool blocked = token < 0 || static_cast<size_t>(token) >= tokenMap.size() || cid(token) < 0;
    toks[0] = blocked ? pad : cid(token);
    for (int s = 1; s < config.engramNgram; ++s) {
        int32_t c = -1;
        if (!blocked && static_cast<int>(prev.size()) >= s) {
            c = cid(prev[prev.size() - s]);
        }
        blocked = blocked || c < 0;
        toks[s] = blocked ? pad : c;
    }
    uint64_t rolling = static_cast<uint64_t>(toks[0]) *
                       static_cast<uint64_t>(mult[0 + e * config.engramNgram]);
    if (std::getenv("DSV41_IDS_DBG")) {
        std::fprintf(stderr, "idsdbg layer=%d e=%d toks=%d,%d,%d,%d mult=%lld,%lld,%lld,%lld rolling=%llu\n",
                     layer, e, toks[0], toks[1], toks[2], toks[3],
                     (long long)mult[0 + e * config.engramNgram], (long long)mult[1 + e * config.engramNgram],
                     (long long)mult[2 + e * config.engramNgram], (long long)mult[3 + e * config.engramNgram],
                     (unsigned long long)rolling);
    }
    ids.assign(nCols, 0);
    for (int o = 1; o < config.engramNgram; ++o) {
        rolling ^= static_cast<uint64_t>(toks[o]) *
                   static_cast<uint64_t>(mult[o + e * config.engramNgram]);
        for (int h = 0; h < config.engramHeads; ++h) {
            const int col = (o - 1) * config.engramHeads + h;
            const int64_t p = primes[col + e * nCols];
            const int64_t off = offsets[col + e * nCols];
            if (p <= 0) {
                return false;
            }
            ids[col] = static_cast<int32_t>(rolling % static_cast<uint64_t>(p) + off);
            if (std::getenv("DSV41_IDS_DBG") && o == 1 && h == 0) {
                std::fprintf(stderr, "idsdbg2 layer=%d rolling=%llu p=%lld off=%lld id=%d\n",
                             layer, (unsigned long long)rolling, (long long)p, (long long)off, ids[col]);
            }
        }
    }
    return true;
}

bool read_engram_rows(const gguf::File& engram, const Config& config, int layer,
                      const std::vector<int32_t>& ids,
                      std::vector<std::vector<float>>& rows) {
    const int e = engram_index(config, layer);
    if (e < 0 || config.engramDim <= 0) {
        return false;
    }
    const gguf::TensorInfo* tensor = engram.find("per_layer_token_embd.weight");
    if (tensor == nullptr || tensor->dims.size() != 2 ||
        static_cast<int>(tensor->dims[0]) != config.engramDim) {
        return false;
    }
    const uint64_t nRows = tensor->dims[1];
    const size_t rowBytes = static_cast<size_t>(tensor->bytes / nRows);
    std::vector<unsigned char> raw(rowBytes);
    rows.assign(ids.size(), std::vector<float>(config.engramDim));
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint64_t row = static_cast<uint64_t>(ids[i]);
        if (ids[i] < 0 || row >= nRows) {
            return false;
        }
        engram.read_at(engram.dataOffset + tensor->offset + row * rowBytes,
                       raw.data(), raw.size());
        iq::dequantize_cpu(tensor->type, raw.data(), rows[i].data(), config.engramDim);
        bool bad = false;
        for (float value : rows[i]) {
            if (!std::isfinite(value)) {
                bad = true;
                break;
            }
        }
        if (bad) {
            std::fill(rows[i].begin(), rows[i].end(), 0.0f);
            static int reported = 0;
            if (reported < 5) {
                std::fprintf(stderr, "engram layer=%d row=%llu 含非有限值，整行置零\n",
                             layer, static_cast<unsigned long long>(row));
                ++reported;
            }
        }
    }
    return true;
}

EngramGpuLinear gEngramGpuLinear = nullptr;

void set_engram_gpu_linear(EngramGpuLinear fn) {
    gEngramGpuLinear = fn;
}

bool apply_engram(const gguf::Model& model, const gguf::File& engram,
                  const Config& config, int layer, int token,
                  const std::vector<int>& prev,
                  std::vector<std::vector<float>>& streams) {
    if (streams.size() != kHc) {
        return false;
    }
    std::vector<int32_t> ids;
    if (!engram_ids(model, config, layer, token, prev, ids)) {
        return false;
    }
    std::vector<std::vector<float>> rows;
    if (!read_engram_rows(engram, config, layer, ids, rows)) {
        return false;
    }
    std::vector<float> feat;
    feat.reserve(rows.size() * config.engramDim);
    for (const auto& row : rows) {
        feat.insert(feat.end(), row.begin(), row.end());
    }
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::string kvName = prefix + "engram_kv.weight";
    if (model.find(kvName) == nullptr) {
        kvName = prefix + "engram_wkv.weight";
    }
    std::vector<float> kv;
    bool gpuDone = false;
    if (gEngramGpuLinear != nullptr) {
        gpuDone = gEngramGpuLinear(model, kvName, feat, kv);
    }
    if (!gpuDone && (!linear(model, kvName, feat, kv) ||
        kv.size() != static_cast<size_t>((kHc + 1) * kHidden))) {
        return false;
    }
    if (kv.size() != static_cast<size_t>((kHc + 1) * kHidden)) {
        return false;
    }
    std::vector<float> gate;
    const gguf::TensorInfo* gateTensor = model.find(prefix + "engram_gate.weight");
    if (gateTensor != nullptr && gateTensor->type == 0 &&
        gateTensor->dims.size() == 2 && gateTensor->dims[0] == static_cast<uint64_t>(kHidden) &&
        gateTensor->dims[1] == static_cast<uint64_t>(kHc)) {
        gate.resize(kHidden * kHc);
        model.read_tensor(*gateTensor, gate.data(), gate.size() * sizeof(float));
    } else {
        std::vector<float> gateQ, gateK;
        const gguf::TensorInfo* q = model.find(prefix + "engram_q.weight");
        const gguf::TensorInfo* k = model.find(prefix + "engram_k.weight");
        if (q == nullptr || k == nullptr || q->type != 30 || k->type != 30 ||
            q->bytes != static_cast<uint64_t>(kHidden * kHc * 2)) {
            return false;
        }
        std::vector<unsigned char> rawQ(q->bytes), rawK(k->bytes);
        model.read_tensor(*q, rawQ.data(), rawQ.size());
        model.read_tensor(*k, rawK.data(), rawK.size());
        gateQ.resize(kHidden * kHc);
        gateK.resize(kHidden * kHc);
        iq::dequantize_cpu(q->type, rawQ.data(), gateQ.data(), gateQ.size());
        iq::dequantize_cpu(k->type, rawK.data(), gateK.data(), gateK.size());
        gate.resize(kHidden * kHc);
        for (int i = 0; i < kHidden * kHc; ++i) {
            gate[i] = gateQ[i] * gateK[i];
        }
    }

    if (std::getenv("DSV41_NAN_DEBUG") != nullptr && layer == 14) {
        auto finite = [](const std::vector<float>& v, const char* tag) {
            size_t bad = 0;
            for (float x : v) bad += std::isfinite(x) ? 0 : 1;
            std::fprintf(stderr, "engram14 %s size=%zu bad=%zu first=%.6g\n", tag, v.size(), bad,
                         v.empty() ? 0.0f : v[0]);
        };
        finite(feat, "feat");
        finite(kv, "kv");
        finite(gate, "gate");
        std::fprintf(stderr, "engram14 token=%d ids:", token);
        for (size_t i = 0; i < ids.size() && i < 4; ++i) std::fprintf(stderr, " %d", ids[i]);
        std::fprintf(stderr, "\n");
    }
    if (const char* dumpPath = std::getenv("DSV41_ENGRAM_DUMP")) {
        if (layer == 1) {
            FILE* fp = std::fopen(dumpPath, "wb");
            if (fp != nullptr) {
                for (int s = 0; s < kHc; ++s) {
                    std::fwrite(streams[s].data(), sizeof(float), kHidden, fp);
                }
                std::fclose(fp);
            }
        }
    }
    const std::vector<float> value(kv.begin() + kHc * kHidden, kv.end());
    for (int s = 0; s < kHc; ++s) {
        const std::vector<float> nx = rms(streams[s].data(), kHidden);
        const std::vector<float> nk = rms(kv.data() + s * kHidden, kHidden);
        double dot = 0.0;
        for (int i = 0; i < kHidden; ++i) {
            dot += static_cast<double>(nx[i]) * nk[i] * gate[s * kHidden + i];
        }
        dot /= std::sqrt(static_cast<double>(kHidden));
        const float mag = std::sqrt(std::max(std::fabs(static_cast<float>(dot)), 1e-6f));
        const float sign = dot < 0.0f ? -1.0f : 1.0f;
        const float g = 1.0f / (1.0f + std::exp(-mag * sign));
        if (std::getenv("DSV41_ENGRAM_DBG") != nullptr) {
            std::fprintf(stderr, "gate[%d..] = %.9g %.9g %.9g\n", s, gate[s*kHidden], gate[s*kHidden+1], gate[s*kHidden+2]);
            double vn = 0.0;
            for (int i = 0; i < kHidden; ++i) vn += static_cast<double>(value[i]) * value[i];
            std::fprintf(stderr, "engram layer=%d token=%d pos_unknown s=%d dot=%.6g g=%.6f |value|=%.6g\n",
                         layer, token, s, dot, g, std::sqrt(vn / kHidden));
        }
        for (int i = 0; i < kHidden; ++i) {
            streams[s][i] += g * value[i];
        }
    }
    return true;
}

}  // namespace dsv41
