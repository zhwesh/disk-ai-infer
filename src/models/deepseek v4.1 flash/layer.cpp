/**
 * V4.1第0层CPU参考实现。
 */
#include "models/deepseek v4.1 flash/layer.h"

#include "models/deepseek v4.1 flash/embed.h"
#include "models/deepseek v4.1 flash/engram.h"
#include "models/deepseek v4.1 flash/gpu.h"
#include "models/deepseek v4.1 flash/linear.h"
#include "ops/iq_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <future>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>

namespace dsv41 {

void note_gpu_expert_fallback();
namespace {
static float halfRound(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    uint16_t h;
    if (exp <= 0) {
        h = static_cast<uint16_t>(sign);
    } else if (exp >= 31) {
        h = static_cast<uint16_t>(sign | 0x7C00u);
    } else {
        h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    }
    const uint32_t s2 = (h & 0x8000u) << 16;
    const uint32_t e2 = (h >> 10) & 0x1Fu;
    const uint32_t m2 = h & 0x3FFu;
    uint32_t out;
    if (e2 == 0) {
        out = s2;
    } else if (e2 == 31) {
        out = s2 | 0x7F800000u;
    } else {
        out = s2 | ((e2 + 112u) << 23) | (m2 << 13);
    }
    std::memcpy(&f, &out, 4);
    return f;
}


constexpr int kHidden = 5120;
constexpr int kHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kHc = 4;
constexpr int kGroups = 8;
constexpr int kOLora = 1024;
constexpr int kExperts = 384;
constexpr int kExpertUsed = 6;
constexpr int kFfn = 2304;
constexpr float kEps = 1e-6f;

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void rms_norm(std::vector<float>& x, float eps) {
    double sum = 0.0;
    for (float v : x) {
        sum += static_cast<double>(v) * v;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / x.size()) + eps);
    for (float& v : x) {
        v *= scale;
    }
}

bool linear_expert(const gguf::Model& model, const std::string& name, int expert,
                   const std::vector<float>& x, std::vector<float>& y) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->owner == nullptr || tensor->dims.size() != 3 ||
        expert < 0 || expert >= static_cast<int>(tensor->dims[2])) {
        return false;
    }
    const size_t cols = static_cast<size_t>(tensor->dims[0]);
    const size_t rows = static_cast<size_t>(tensor->dims[1]);
    const size_t experts = static_cast<size_t>(tensor->dims[2]);
    if (x.size() != cols || rows == 0) {
        return false;
    }
    const size_t rowBytes = static_cast<size_t>(tensor->bytes / (rows * experts));
    const size_t expertBytes = rowBytes * rows;
    std::vector<unsigned char> raw(expertBytes);
    tensor->owner->read_at(tensor->owner->dataOffset + tensor->offset +
                           static_cast<uint64_t>(expert) * expertBytes,
                           raw.data(), raw.size());
    std::vector<float> row(cols);
    y.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        const unsigned char* src = raw.data() + r * rowBytes;
        iq::dequantize_cpu(tensor->type, src, row.data(), cols);
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(row[c]) * x[c];
        }
        y[r] = static_cast<float>(acc);
    }
    return true;
}

void silu_mul(std::vector<float>& gate, const std::vector<float>& up, float clampLimit) {
    for (size_t i = 0; i < gate.size(); ++i) {
        float g = gate[i];
        float u = up[i];
        if (clampLimit > 0.0f) {
            g = std::min(g, clampLimit);
            u = std::min(clampLimit, std::max(-clampLimit, u));
        }
        gate[i] = g * sigmoid(g) * u;
    }
}

bool hc_mixes(const gguf::Model& model, const std::string& prefix,
              const std::string& kind,
              const std::vector<std::vector<float>>& streams,
              std::vector<float>& pre, std::vector<float>& post,
              std::vector<float>& comb, int pos) {
    std::vector<float> flat;
    flat.reserve(kHc * kHidden);
    for (const auto& s : streams) {
        flat.insert(flat.end(), s.begin(), s.end());
    }
    rms_norm(flat, kEps);
    std::vector<float> mixes;
    if (!linear(model, prefix + "." + kind + "_fn.weight", flat, mixes)) {
        return false;
    }
    std::vector<float> base, scale;
    if (mixes.size() != 24 || !read_f32(model, prefix + "." + kind + "_base.weight", base) ||
        !read_f32(model, prefix + "." + kind + "_scale.weight", scale) || base.size() != 24 ||
        scale.size() != 3) {
        return false;
    }
    pre.resize(kHc);
    post.resize(kHc);
    for (int i = 0; i < kHc; ++i) {
        pre[i] = sigmoid(mixes[i] * scale[0] + base[i]) + kEps;
        post[i] = 2.0f * sigmoid(mixes[kHc + i] * scale[1] + base[kHc + i]);
    }
    comb.assign(kHc * kHc, 0.0f);
    for (int dst = 0; dst < kHc; ++dst) {
        for (int src = 0; src < kHc; ++src) {
            comb[dst * kHc + src] = mixes[2 * kHc + dst + src * kHc] * scale[2] +
                                   base[2 * kHc + dst + src * kHc];
        }
    }
    for (int src = 0; src < kHc; ++src) {
        float maxv = comb[src];
        for (int dst = 1; dst < kHc; ++dst) {
            maxv = std::max(maxv, comb[dst * kHc + src]);
        }
        float sum = 0.0f;
        for (int dst = 0; dst < kHc; ++dst) {
            comb[dst * kHc + src] = std::exp(comb[dst * kHc + src] - maxv);
            sum += comb[dst * kHc + src];
        }
        for (int dst = 0; dst < kHc; ++dst) {
            comb[dst * kHc + src] = comb[dst * kHc + src] / sum + kEps;
        }
    }
    for (int src = 0; src < kHc; ++src) {
        float sum = kEps;
        for (int dst = 0; dst < kHc; ++dst) {
            sum += comb[dst * kHc + src];
        }
        for (int dst = 0; dst < kHc; ++dst) {
            comb[dst * kHc + src] /= sum;
        }
    }
    for (int iter = 1; iter < 20; ++iter) {
        for (int dst = 0; dst < kHc; ++dst) {
            float sum = kEps;
            for (int src = 0; src < kHc; ++src) {
                sum += comb[dst * kHc + src];
            }
            for (int src = 0; src < kHc; ++src) {
                comb[dst * kHc + src] /= sum;
            }
        }
        for (int src = 0; src < kHc; ++src) {
            float sum = kEps;
            for (int dst = 0; dst < kHc; ++dst) {
                sum += comb[dst * kHc + src];
            }
            for (int dst = 0; dst < kHc; ++dst) {
                comb[dst * kHc + src] /= sum;
            }
        }
    }
    if (const char* hd = std::getenv("DSV41_HC_DUMP")) {
        int dl = 0;
        for (size_t ci = 0; ci < prefix.size(); ++ci) {
            if (prefix[ci] >= '0' && prefix[ci] <= '9') dl = dl * 10 + (prefix[ci] - '0');
        }
        char hp[512];
        std::snprintf(hp, sizeof(hp), "%s/mixes-l%d-pos%d.bin", hd, dl, pos);
        if (FILE* fp = std::fopen(hp, "wb")) { std::fwrite(mixes.data(), sizeof(float), mixes.size(), fp); std::fclose(fp); }
        std::snprintf(hp, sizeof(hp), "%s/pre-l%d-pos%d.bin", hd, dl, pos);
        if (FILE* fp = std::fopen(hp, "wb")) { std::fwrite(pre.data(), sizeof(float), pre.size(), fp); std::fclose(fp); }
        std::snprintf(hp, sizeof(hp), "%s/post-l%d-pos%d.bin", hd, dl, pos);
        if (FILE* fp = std::fopen(hp, "wb")) { std::fwrite(post.data(), sizeof(float), post.size(), fp); std::fclose(fp); }
        std::snprintf(hp, sizeof(hp), "%s/comb-l%d-pos%d.bin", hd, dl, pos);
        if (FILE* fp = std::fopen(hp, "wb")) { std::fwrite(comb.data(), sizeof(float), comb.size(), fp); std::fclose(fp); }
    }
    return true;
}

std::vector<float> hc_pre_apply(const std::vector<std::vector<float>>& streams,
                                const std::vector<float>& pre) {
    std::vector<float> out(kHidden, 0.0f);
    for (int s = 0; s < kHc; ++s) {
        for (int i = 0; i < kHidden; ++i) {
            out[i] += pre[s] * streams[s][i];
        }
    }
    return out;
}

std::vector<std::vector<float>> hc_post_apply(const std::vector<float>& x,
                                              const std::vector<std::vector<float>>& residual,
                                              const std::vector<float>& post,
                                              const std::vector<float>& comb) {
    std::vector<std::vector<float>> out(kHc, std::vector<float>(kHidden));
    for (int dst = 0; dst < kHc; ++dst) {
        for (int i = 0; i < kHidden; ++i) {
            out[dst][i] = post[dst] * x[i];
        }
        for (int src = 0; src < kHc; ++src) {
            const float c = comb[dst * kHc + src];
            for (int i = 0; i < kHidden; ++i) {
                out[dst][i] += c * residual[src][i];
            }
        }
    }
    return out;
}

struct RopeParams {
    float base = 10000.0f;
    float freqScale = 1.0f;
    int origCtx = 0;
    float betaFast = 32.0f;
    float betaSlow = 1.0f;
    bool yarn = false;
};

RopeParams plain_rope(float base) {
    RopeParams p;
    p.base = base;
    return p;
}

RopeParams compressed_rope(const Config& config) {
    RopeParams p;
    p.base = config.compressRopeBase;
    p.freqScale = config.yarnFactor > 0.0f ? 1.0f / config.yarnFactor : 1.0f;
    p.origCtx = config.yarnOrigCtx;
    p.betaFast = config.yarnBetaFast;
    p.betaSlow = config.yarnBetaSlow;
    p.yarn = true;
    return p;
}

float rope_yarn_corr_factor(int dim, int origCtx, float beta, float base) {
    return static_cast<float>(dim) *
        std::log(static_cast<float>(origCtx) / (beta * 2.0f * static_cast<float>(M_PI))) /
        (2.0f * std::log(base));
}

void rope_corr_dims(const RopeParams& p, int dim, float& low, float& high) {
    const float lo = rope_yarn_corr_factor(dim, p.origCtx, p.betaFast, p.base);
    const float hi = rope_yarn_corr_factor(dim, p.origCtx, p.betaSlow, p.base);
    low = std::max(0.0f, std::floor(lo));
    high = std::min(static_cast<float>(dim - 1), std::ceil(hi));
}

float rope_theta(const RopeParams& p, int dim, int pos, int i, float low, float high) {
    const float thetaExtrap = static_cast<float>(pos) /
        std::pow(p.base, static_cast<float>(2 * i) / static_cast<float>(dim));
    if (!p.yarn) {
        return thetaExtrap;
    }
    const float thetaInterp = p.freqScale * thetaExtrap;
    const float ramp = 1.0f - std::min(1.0f, std::max(0.0f,
        (static_cast<float>(i) - low) / std::max(0.001f, high - low)));
    return thetaInterp * (1.0f - ramp) + thetaExtrap * ramp;
}

void rope_interleaved(std::vector<float>& x, int offset, int dim, int pos, const RopeParams& p) {
    float low = 0.0f;
    float high = 0.0f;
    if (p.yarn) {
        rope_corr_dims(p, dim, low, high);
    }
    for (int i = 0; i < dim / 2; ++i) {
        const float theta = rope_theta(p, dim, pos, i, low, high);
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float a = x[static_cast<size_t>(offset + 2 * i)];
        const float b = x[static_cast<size_t>(offset + 2 * i + 1)];
        x[static_cast<size_t>(offset + 2 * i)] = a * c - b * s;
        x[static_cast<size_t>(offset + 2 * i + 1)] = a * s + b * c;
    }
}

void rope_back_interleaved(std::vector<float>& x, int offset, int dim, int pos, const RopeParams& p) {
    float low = 0.0f;
    float high = 0.0f;
    if (p.yarn) {
        rope_corr_dims(p, dim, low, high);
    }
    for (int i = 0; i < dim / 2; ++i) {
        const float theta = rope_theta(p, dim, pos, i, low, high);
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float a = x[static_cast<size_t>(offset + 2 * i)];
        const float b = x[static_cast<size_t>(offset + 2 * i + 1)];
        x[static_cast<size_t>(offset + 2 * i)] = a * c + b * s;
        x[static_cast<size_t>(offset + 2 * i + 1)] = -a * s + b * c;
    }
}

static std::vector<int> visible_compressed_impl(const std::vector<CompRow>& comp, int pos,
                                    int rawWindow, const std::vector<int>* selected) {
    (void)rawWindow;
    std::vector<int> out;
    if (selected != nullptr) {
        for (int idx : *selected) {
            if (idx >= 0 && idx < static_cast<int>(comp.size()) &&
                comp[idx].endPos <= pos) {
                out.push_back(idx);
            }
        }
    } else {
        for (int i = 0; i < static_cast<int>(comp.size()); ++i) {
            if (comp[i].endPos <= pos) {
                out.push_back(i);
            }
        }
    }
    return out;
}

bool attention(const gguf::Model& model, const std::string& prefix,
               const std::vector<float>& x, const RopeParams& rope, int pos, bool qNorm,
               LayerState* state, const std::vector<CompRow>* compressed,
               const std::vector<int>* selected, int rawWindow,
               std::vector<float>& out) {
    auto linearAttn = [&](const std::string& name, const std::vector<float>& in,
                         std::vector<float>& out) -> bool {
        GpuTensorCache* cache = attention_tensor_cache();
        const bool trace = std::getenv("DSV41_TRACE_LINEAR") != nullptr;
        if (cache != nullptr && gpu_linear(*cache, model, name, in, out)) {
            if (trace) std::fprintf(stderr, "linear-gpu %s\n", name.c_str());
            return true;
        }
        if (trace) std::fprintf(stderr, "linear-cpu %s (cache=%d)\n", name.c_str(), cache != nullptr);
        return linear(model, name, in, out);
    };
    std::vector<float> qa, q, kv, sinks;
    if (!linearAttn(prefix + "attn_q_a.weight", x, qa)) { return false; }
    if (const char* dq0 = std::getenv("DSV41_ATTN_DUMP")) {
        int dl0 = 0;
        const std::string tag0 = prefix.substr(prefix.find("blk."));
        std::size_t d0 = tag0.find('.');
        if (d0 != std::string::npos) {
            std::size_t d1 = tag0.find('.', d0 + 1);
            if (d1 != std::string::npos) dl0 = std::atoi(tag0.substr(d0 + 1, d1 - d0 - 1).c_str());
        }
        char pp0[512];
        std::snprintf(pp0, sizeof(pp0), "%s/qaraw-l%d-pos%d.bin", dq0, dl0, pos);
        if (FILE* fp0 = std::fopen(pp0, "wb")) {
            std::fwrite(x.data(), sizeof(float), x.size(), fp0);
            std::fclose(fp0);
        }
        std::snprintf(pp0, sizeof(pp0), "%s/qarawout-l%d-pos%d.bin", dq0, dl0, pos);
        if (FILE* fp0 = std::fopen(pp0, "wb")) {
            std::fwrite(qa.data(), sizeof(float), qa.size(), fp0);
            std::fclose(fp0);
        }
    }
    if (!rmsnorm(model, prefix + "attn_q_a_norm.weight", qa) ||
        !linearAttn(prefix + "attn_q_b.weight", qa, q) ||
        !linearAttn(prefix + "attn_kv.weight", x, kv) ||
        !rmsnorm(model, prefix + "attn_kv_a_norm.weight", kv) ||
        !read_f32(model, prefix + "attn_sinks.weight", sinks)) {
        return false;
    }
    if (const char* dq = std::getenv("DSV41_ATTN_DUMP")) {
        int dl = 0;
        for (size_t ci = 0; ci < prefix.size(); ++ci) {
            if (prefix[ci] >= '0' && prefix[ci] <= '9') dl = dl * 10 + (prefix[ci] - '0');
        }
        char pp[512];
        std::snprintf(pp, sizeof(pp), "%s/x-l%d-pos%d.bin", dq, dl, pos);
        if (FILE* fp = std::fopen(pp, "wb")) {
            std::fwrite(x.data(), sizeof(float), x.size(), fp);
            std::fclose(fp);
        }
        std::snprintf(pp, sizeof(pp), "%s/qn-l%d-pos%d.bin", dq, dl, pos);
        if (FILE* fp = std::fopen(pp, "wb")) {
            std::fwrite(qa.data(), sizeof(float), qa.size(), fp);
            std::fclose(fp);
        }
    }
    if (qNorm) {
        for (int h = 0; h < kHeads; ++h) {
            double sum = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const double v = q[static_cast<size_t>(h) * kHeadDim + d];
                sum += v * v;
            }
            const float r = 1.0f / std::sqrt(static_cast<float>(sum / kHeadDim) + kEps);
            for (int d = 0; d < kHeadDim; ++d) {
                q[static_cast<size_t>(h) * kHeadDim + d] *= r;
            }
        }
    }
    for (int h = 0; h < kHeads; ++h) {
        rope_interleaved(q, h * kHeadDim + kHeadDim - 64, 64, pos, rope);
    }
    rope_interleaved(kv, kHeadDim - 64, 64, pos, rope);
    if (const char* dump = std::getenv("DSV41_ATTN_DUMP")) {
        int dumpLayer = 0;
        for (size_t ci = 0; ci < prefix.size(); ++ci) {
            if (prefix[ci] >= '0' && prefix[ci] <= '9') dumpLayer = dumpLayer * 10 + (prefix[ci] - '0');
        }
        char path[512];
        std::snprintf(path, sizeof(path), "%s/q-l%d-pos%d.bin", dump, dumpLayer, pos);
        if (FILE* fp = std::fopen(path, "wb")) {
            std::fwrite(q.data(), sizeof(float), q.size(), fp);
            std::fclose(fp);
        }
        std::snprintf(path, sizeof(path), "%s/kv-l%d-pos%d.bin", dump, dumpLayer, pos);
        if (FILE* fp = std::fopen(path, "wb")) {
            std::fwrite(kv.data(), sizeof(float), kv.size(), fp);
            std::fclose(fp);
        }
    }
    LayerState local;
    LayerState* st = state != nullptr ? state : &local;
    if (std::getenv("DSV41_KV_F16") != nullptr) {
        for (auto& v : kv) {
            v = halfRound(v);
        }
    }
    st->keys.push_back(kv);
    st->vals.push_back(kv);
    const int nKeys = static_cast<int>(st->keys.size());
    const int keyStart = rawWindow > 0 && nKeys > rawWindow ? nKeys - rawWindow : 0;
    std::vector<const std::vector<float>*> compVisible;   // 当前token可见的压缩行
    if (compressed != nullptr) {
        for (int idx : visible_compressed_impl(*compressed, pos, rawWindow, selected)) {
            compVisible.push_back(&(*compressed)[idx].kv);
        }
    }
    if (std::getenv("DSV41_NO_COMP") != nullptr) {
        compVisible.clear();
    }
    if (std::getenv("DSV41_DUMP_KEYS") != nullptr) {
        char kp[256];
        std::snprintf(kp, sizeof(kp), ".probe/our-keys-%spos%d.bin", prefix.c_str(), pos);
        FILE* kf = std::fopen(kp, "wb");
        if (kf != nullptr) {
            for (size_t t = static_cast<size_t>(keyStart); t < st->keys.size(); ++t) {
                std::fwrite(st->keys[t].data(), sizeof(float), st->keys[t].size(), kf);
            }
            for (const auto* cv : compVisible) {
                std::fwrite(cv->data(), sizeof(float), cv->size(), kf);
            }
            std::fclose(kf);
        }
        std::fprintf(stderr, "keys %s pos%d raw=%d comp=%zu\n", prefix.c_str(), pos,
                     nKeys - keyStart, compVisible.size());
    }

    std::vector<float> attn;
    const bool tryGpuAttn = std::getenv("DSV41_ATTN_CPU") == nullptr;
    const bool gpuAttn = tryGpuAttn && gpu_attention(q, st->keys, keyStart, compVisible, sinks, attn);
    if (const char* dump = std::getenv("DSV41_ATTN_DUMP")) {
        int dumpLayer = 0;
        for (size_t ci = 0; ci < prefix.size(); ++ci) {
            if (prefix[ci] >= '0' && prefix[ci] <= '9') dumpLayer = dumpLayer * 10 + (prefix[ci] - '0');
        }
        char path[512];
        std::snprintf(path, sizeof(path), "%s/l%d-pos%d.bin", dump, dumpLayer, pos);
        if (FILE* fp = std::fopen(path, "wb")) {
            std::fwrite(attn.data(), sizeof(float), attn.size(), fp);
            std::fclose(fp);
        }
    }
    if (!gpuAttn) {
        attn.assign(q.size(), 0.0f);
        const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
        for (int h = 0; h < kHeads; ++h) {
            const size_t nRaw = st->keys.size() - static_cast<size_t>(keyStart);
            const size_t n = nRaw + compVisible.size();
            std::vector<double> score(n);
            double maxScore = sinks[h];
            for (size_t t = 0; t < nRaw; ++t) {
                const std::vector<float>& key = st->keys[static_cast<size_t>(keyStart) + t];
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    dot += static_cast<double>(q[static_cast<size_t>(h) * kHeadDim + d]) *
                        key[d];
                }
                score[t] = dot * scale;
                if (score[t] > maxScore) {
                    maxScore = score[t];
                }
            }
            for (size_t c = 0; c < compVisible.size(); ++c) {
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    dot += static_cast<double>(q[static_cast<size_t>(h) * kHeadDim + d]) *
                        (*compVisible[c])[d];
                }
                score[nRaw + c] = dot * scale;
                if (score[nRaw + c] > maxScore) {
                    maxScore = score[nRaw + c];
                }
            }
            double den = std::exp(static_cast<double>(sinks[h]) - maxScore);
            for (size_t t = 0; t < n; ++t) {
                den += std::exp(score[t] - maxScore);
            }
            for (int d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (size_t t = 0; t < nRaw; ++t) {
                    const std::vector<float>& val = st->vals[static_cast<size_t>(keyStart) + t];
                    acc += std::exp(score[t] - maxScore) * val[d];
                }
                for (size_t c = 0; c < compVisible.size(); ++c) {
                    acc += std::exp(score[nRaw + c] - maxScore) * (*compVisible[c])[d];
                }
                attn[static_cast<size_t>(h) * kHeadDim + d] = static_cast<float>(acc / den);
            }
        }
    }
    for (int h = 0; h < kHeads; ++h) {
        rope_back_interleaved(attn, h * kHeadDim + kHeadDim - 64, 64, pos, rope);
    }
    std::vector<float> oa;
    bool groupedOk = false;
    if (GpuTensorCache* cache = attention_tensor_cache()) {
        groupedOk = gpu_linear_grouped(*cache, model,
                                       prefix + "attn_output_a.weight",
                                       attn, kGroups, oa);
    }
    if (!groupedOk &&
        !linear_grouped(model, prefix + "attn_output_a.weight", attn, kGroups, oa)) {
        return false;
    }
    if (!linearAttn(prefix + "attn_output_b.weight", oa, out)) {
        return false;
    }
    if (const char* dump2 = std::getenv("DSV41_ATTN_DUMP")) {
        int dl = 0;
        for (size_t ci = 0; ci < prefix.size(); ++ci) {
            if (prefix[ci] >= '0' && prefix[ci] <= '9') dl = dl * 10 + (prefix[ci] - '0');
        }
        char pp[512];
        std::snprintf(pp, sizeof(pp), "%s/oa-l%d-pos%d.bin", dump2, dl, pos);
        if (FILE* fp = std::fopen(pp, "wb")) {
            std::fwrite(oa.data(), sizeof(float), oa.size(), fp);
            std::fclose(fp);
        }
    }
    if (const char* dump = std::getenv("DSV41_ATTN_DUMP")) {
        int dumpLayer = 0;
        for (size_t ci = 0; ci < prefix.size(); ++ci) {
            if (prefix[ci] >= '0' && prefix[ci] <= '9') dumpLayer = dumpLayer * 10 + (prefix[ci] - '0');
        }
        char path[512];
        std::snprintf(path, sizeof(path), "%s/out-l%d-pos%d.bin", dump, dumpLayer, pos);
        if (FILE* fp = std::fopen(path, "wb")) {
            std::fwrite(out.data(), sizeof(float), out.size(), fp);
            std::fclose(fp);
        }
    }
    return true;
}

bool compute_indexer(const gguf::Model& model, const std::string& prefix,
                      const Config& config, const std::vector<float>& x,
                      int pos, const std::vector<CompRow>& comp,
                      std::vector<int>& selected,
                      const std::vector<int>* candidateBlocks,
                      std::vector<int>* pickedBlocks) {
    selected.clear();
    if (config.idxTopK <= 0 || config.idxHead <= 0 || config.idxDim <= 0 || comp.empty()) {
        return true;
    }
    auto linearIndex = [&](const std::string& name, const std::vector<float>& in,
                          std::vector<float>& out) -> bool {
        if (std::getenv("DSV41_INDEXER_GPU") != nullptr) {
            GpuTensorCache* cache = attention_tensor_cache();
            if (cache != nullptr && gpu_linear(*cache, model, name, in, out)) {
                return true;
            }
        }
        return linear(model, name, in, out);
    };
    std::vector<float> qa, qr, iq, iw;
    if (!linearIndex(prefix + "attn_q_a.weight", x, qa) ||
        !rmsnorm(model, prefix + "attn_q_a_norm.weight", qa) ||
        !linearIndex(prefix + "indexer.attn_q_b.weight", qa, iq) ||
        !linearIndex(prefix + "indexer.proj.weight", x, iw) ||
        iq.size() != static_cast<size_t>(config.idxHead * config.idxDim) ||
        iw.size() != static_cast<size_t>(config.idxHead)) {
        return false;
    }
    for (int h = 0; h < config.idxHead; ++h) {
        rope_interleaved(iq, h * config.idxDim + config.idxDim - 64, 64, pos,
                         compressed_rope(config));
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(config.idxDim * config.idxHead));
    std::vector<std::pair<float, int>> scored;
    for (int c = 0; c < static_cast<int>(comp.size()); ++c) {
        if (comp[c].endPos > pos || comp[c].ik.size() != static_cast<size_t>(config.idxDim)) {
            continue;
        }
        double score = 0.0;
        for (int h = 0; h < config.idxHead; ++h) {
            double dot = 0.0;
            for (int d = 0; d < config.idxDim; ++d) {
                dot += static_cast<double>(iq[static_cast<size_t>(h) * config.idxDim + d]) *
                    comp[c].ik[d];
            }
            score += static_cast<double>(iw[h]) * std::max(0.0, dot);
        }
        scored.push_back({static_cast<float>(score * scale), c});
    }
    if (pickedBlocks != nullptr) {
        pickedBlocks->clear();
        const int bs = std::max(1, config.candidateBlockSize);
        const int nBlk = (static_cast<int>(comp.size()) + bs - 1) / bs;
        if (nBlk > 0) {
            std::vector<float> blockScore(static_cast<size_t>(nBlk),
                                          -std::numeric_limits<float>::infinity());
            int newest = -1;
            for (const auto& item : scored) {
                const int b = item.second / bs;
                blockScore[static_cast<size_t>(b)] =
                    std::max(blockScore[static_cast<size_t>(b)], item.first);
                newest = std::max(newest, item.second);
            }
            if (newest >= 0) {
                blockScore[static_cast<size_t>(newest / bs)] += 1e30f;
            }
            std::vector<std::pair<float, int>> blocks;
            for (int b = 0; b < nBlk; ++b) {
                if (std::isfinite(blockScore[static_cast<size_t>(b)])) {
                    blocks.push_back({blockScore[static_cast<size_t>(b)], b});
                }
            }
            std::sort(blocks.begin(), blocks.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            const int keepBlocks = std::min({std::max(1, config.candidateTopKBlocks),
                                             static_cast<int>(blocks.size()), nBlk});
            for (int i = 0; i < keepBlocks; ++i) {
                pickedBlocks->push_back(blocks[static_cast<size_t>(i)].second);
            }
            std::sort(pickedBlocks->begin(), pickedBlocks->end());
        }
    }
    if (candidateBlocks != nullptr && !candidateBlocks->empty()) {
        const int bs = std::max(1, config.candidateBlockSize);
        std::vector<std::pair<float, int>> filtered;
        for (const auto& item : scored) {
            if (std::binary_search(candidateBlocks->begin(), candidateBlocks->end(),
                                   item.second / bs)) {
                filtered.push_back(item);
            }
        }
        scored.swap(filtered);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    const int keep = std::min<int>(config.idxTopK, static_cast<int>(scored.size()));
    for (int i = 0; i < keep; ++i) {
        selected.push_back(scored[i].second);
    }
    std::sort(selected.begin(), selected.end());
    if (std::getenv("DSV41_IDX_DBG") != nullptr) {
        std::fprintf(stderr, "idx %s pos=%d comp=%zu scored=%zu keep=%d sel=",
                     prefix.c_str(), pos, comp.size(), scored.size(), keep);
        for (int s : selected) std::fprintf(stderr, "%d,", s);
        std::fprintf(stderr, " cand=%zu csrc=%d ctop=%d cbs=%d",
                     candidateBlocks == nullptr ? 0 : candidateBlocks->size(),
                     config.candidateSource, config.candidateTopKBlocks,
                     config.candidateBlockSize);
        std::fprintf(stderr, " scores=");
        for (size_t i = 0; i < scored.size() && i < 8; ++i) {
            std::fprintf(stderr, "%d:%.7g,", scored[i].second, scored[i].first);
        }
        std::fprintf(stderr, "\n");
    }
    return true;
}

bool update_compressor(const gguf::Model& model, const std::string& prefix,
                        const Config& config, int layer, int pos,
                        const std::vector<float>& x, LayerState& state) {
    if (layer >= static_cast<int>(config.compressRatios.size()) ||
        layer >= static_cast<int>(config.kvSourceLayer.size()) ||
        config.kvSourceLayer[layer] != layer) {
        return true;
    }
    const int ratio = config.compressRatios[layer];
    if (ratio <= 0) {
        return true;
    }
    std::vector<float> stateKv;
    if (!linear(model, prefix + "attn_compressor_kv.weight", x, stateKv) ||
        stateKv.size() != static_cast<size_t>(kHeadDim)) {
        return false;
    }
    std::vector<float> stateScore(kHeadDim, 0.0f);
    if (ratio > 1 && model.find(prefix + "attn_compressor_gate.weight") != nullptr) {
        if (!linear(model, prefix + "attn_compressor_gate.weight", x, stateScore) ||
            stateScore.size() != static_cast<size_t>(kHeadDim)) {
            return false;
        }
    }
    if (state.pendingKv.empty()) {
        state.pendingStart = pos;
    }
    state.pendingKv.push_back(stateKv);
    state.pendingScore.push_back(stateScore);
    if (static_cast<int>(state.pendingKv.size()) < ratio) {
        return true;
    }
    std::vector<float> comp(kHeadDim, 0.0f);
    for (int d = 0; d < kHeadDim; ++d) {
        float maxScore = state.pendingScore[0][d];
        for (int i = 1; i < ratio; ++i) {
            maxScore = std::max(maxScore, state.pendingScore[i][d]);
        }
        double den = 0.0;
        for (int i = 0; i < ratio; ++i) {
            den += std::exp(static_cast<double>(state.pendingScore[i][d]) - maxScore);
        }
        double acc = 0.0;
        for (int i = 0; i < ratio; ++i) {
            const double w = std::exp(static_cast<double>(state.pendingScore[i][d]) - maxScore) / den;
            acc += w * state.pendingKv[i][d];
        }
        comp[d] = static_cast<float>(acc);
    }
    if (!rmsnorm(model, prefix + "attn_compressor_norm.weight", comp)) {
        return false;
    }
    std::vector<float> ik;
    auto linearIndex = [&](const std::string& name, const std::vector<float>& in,
                          std::vector<float>& out) -> bool {
        if (std::getenv("DSV41_INDEXER_GPU") != nullptr) {
            GpuTensorCache* cache = attention_tensor_cache();
            if (cache != nullptr && gpu_linear(*cache, model, name, in, out)) {
                return true;
            }
        }
        return linear(model, name, in, out);
    };
    if (!linearIndex(prefix + "indexer.attn_k.weight", comp, ik) ||
        ik.size() != static_cast<size_t>(config.idxDim) ||
        !rmsnorm(model, prefix + "indexer.k_norm.weight", ik)) {
        return false;
    }
    rope_interleaved(ik, config.idxDim - 64, 64, state.pendingStart,
                     compressed_rope(config));
    rope_interleaved(comp, kHeadDim - 64, 64, state.pendingStart,
                     compressed_rope(config));
    if (std::getenv("DSV41_KV_F16") != nullptr) {
        for (auto& v : comp) {
            v = halfRound(v);
        }
    }
    state.comp.push_back({comp, ik, state.pendingStart + ratio - 1});
    state.pendingKv.clear();
    state.pendingScore.clear();
    return true;
}

bool moe_ffn(const gguf::Model& model, const std::string& prefix,
             const std::vector<float>& x, std::vector<float>& out,
             float routeLimit, float sharedLimit) {
    std::vector<float> logits, bias;
    if (!linear(model, prefix + "ffn_gate_inp.weight", x, logits) ||
        !read_f32(model, prefix + "exp_probs_b.bias", bias) ||
        logits.size() != kExperts || bias.size() != kExperts) {
        return false;
    }
    std::vector<float> probs(kExperts);
    for (int i = 0; i < kExperts; ++i) {
        const float v = logits[i];
        probs[i] = std::sqrt(v > 20.0f ? v : std::log1p(std::exp(v)));
    }
    std::vector<int> idx(kExperts);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return probs[a] + bias[a] > probs[b] + bias[b];
    });
    idx.resize(kExpertUsed);
    float wsum = 0.0f;
    for (int e : idx) {
        wsum += probs[e];
    }
    wsum += 1e-20f;
    std::vector<float> acc(kHidden, 0.0f);
    std::vector<float> gate, up, down;
    std::vector<std::vector<float>> batchOut;
    std::future<std::vector<float>> sharedFuture;
    if (std::getenv("DSV41_OVERLAP_SHARED") != nullptr && expert_cache() != nullptr) {
        sharedFuture = std::async(std::launch::async, [&]() -> std::vector<float> {
            std::vector<float> g, u, d;
            if (!linear(model, prefix + "ffn_gate_shexp.weight", x, g) ||
                !linear(model, prefix + "ffn_up_shexp.weight", x, u) ||
                g.size() != kFfn || u.size() != kFfn) {
                return {};
            }
            silu_mul(g, u, sharedLimit);
            if (!linear(model, prefix + "ffn_down_shexp.weight", g, d) ||
                d.size() != kHidden) {
                return {};
            }
            return d;
        });
    }
    const bool batchDone = expert_cache() != nullptr &&
        gpu_expert_ffn_batch(model, *expert_cache(), prefix, idx, x, batchOut, routeLimit) &&
        batchOut.size() == idx.size();
    for (size_t k = 0; k < idx.size(); ++k) {
        const int e = idx[k];
        bool gpuDone = false;
        if (batchDone) {
            down = batchOut[k];
            gpuDone = down.size() == kHidden;
        } else if (expert_cache() != nullptr) {
            gpuDone = gpu_expert_ffn(model, *expert_cache(), prefix, e, x, down, routeLimit);
        }
        if (!gpuDone) {
            if (!linear_expert(model, prefix + "ffn_gate_exps.weight", e, x, gate) ||
                !linear_expert(model, prefix + "ffn_up_exps.weight", e, x, up) ||
                gate.size() != kFfn || up.size() != kFfn) {
                return false;
            }
            silu_mul(gate, up, routeLimit);
            if (!linear_expert(model, prefix + "ffn_down_exps.weight", e, gate, down) ||
                down.size() != kHidden) {
                return false;
            }
        }
        if (down.size() != kHidden) {
            return false;
        }
        const float w = probs[e] / wsum * 1.5f;
        for (int i = 0; i < kHidden; ++i) {
            acc[i] += w * down[i];
        }
    }
    std::vector<float> gate_s, up_s, down_s;
    if (sharedFuture.valid()) {
        down_s = sharedFuture.get();
    }
    bool sharedGpu = down_s.size() == kHidden;
    if (!sharedGpu && tensor_cache() != nullptr) {
        sharedGpu = gpu_shared_ffn(model, prefix, x, down_s, sharedLimit);
    }
    if (!sharedGpu) {
        if (!linear(model, prefix + "ffn_gate_shexp.weight", x, gate_s) ||
            !linear(model, prefix + "ffn_up_shexp.weight", x, up_s) ||
            gate_s.size() != kFfn || up_s.size() != kFfn) {
            return false;
        }
        silu_mul(gate_s, up_s, sharedLimit);
        if (!linear(model, prefix + "ffn_down_shexp.weight", gate_s, down_s) ||
            down_s.size() != kHidden) {
            return false;
        }
    }
    out.resize(kHidden);
    for (int i = 0; i < kHidden; ++i) {
        out[i] = acc[i] + down_s[i];
    }
    return true;
}

}  // namespace

std::vector<int> visible_compressed(const std::vector<CompRow>& comp, int pos,
                                    int rawWindow, const std::vector<int>* selected) {
    return visible_compressed_impl(comp, pos, rawWindow, selected);
}

bool compressor_probe(const gguf::Model& model, const Config& config,
                      int layer, int pos, const std::vector<float>& x,
                      LayerState& state) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    return update_compressor(model, prefix, config, layer, pos, x, state);
}

bool indexer_probe(const gguf::Model& model, const Config& config,
                   int layer, int pos, const std::vector<float>& x,
                   const std::vector<CompRow>& comp, int topK,
                   std::vector<int>& selected,
                   std::vector<int>* candidateBlocks,
                   std::vector<int>* pickedBlocks) {
    Config cfg = config;
    cfg.idxTopK = topK;
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    return compute_indexer(model, prefix, cfg, x, pos, comp, selected,
                           candidateBlocks, pickedBlocks);
}

bool layer_n_impl(const gguf::Model& model, int layer, int token,
                  const gguf::File* engram, const Config* config,
                  const std::vector<int>* history,
                  std::vector<std::vector<float>>& streams,
                  std::vector<float>* lastPre,
                  ForwardState* state, int pos) {
    const std::string base = "blk." + std::to_string(layer);
    const std::string prefix = base + ".";
    if (layer == 0) {
        std::vector<float> emb;
        if (!load_token_embedding(model, token, emb) || emb.size() != kHidden) {
            return false;
        }
        streams.assign(kHc, emb);
    }
    bool engramEnabled = true;
    if (const char* layerFilter = std::getenv("DSV41_ENGRAM_LAYERS")) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%d", layer);
        std::string want = std::string(",") + buf + ",";
        std::string have = std::string(",") + layerFilter + ",";
        engramEnabled = have.find(want) != std::string::npos;
    }
    if (engramEnabled && engram != nullptr && config != nullptr && history != nullptr &&
        std::find(config->engramLayers.begin(), config->engramLayers.end(), layer) !=
            config->engramLayers.end()) {
        if (!apply_engram(model, *engram, *config, layer, token, *history, streams)) {
            return false;
        }
    }
    if (std::getenv("DSV41_DUMP_X") != nullptr) {
        char xp[256];
        std::snprintf(xp, sizeof(xp), ".probe/our-x-%d-pos%d.bin", layer, pos);
        FILE* xf = std::fopen(xp, "wb");
        if (xf != nullptr) {
            for (const auto& sv : streams) {
                std::fwrite(sv.data(), sizeof(float), sv.size(), xf);
            }
            std::fclose(xf);
        }
    }
    if (layer == 1 && std::getenv("DSV41_DUMP_L1") != nullptr) {
        char dp[256];
        std::snprintf(dp, sizeof(dp), ".probe/our-l1-engram-pos%d.bin", pos);
        FILE* df = std::fopen(dp, "wb");
        if (df != nullptr) {
            for (const auto& sv : streams) {
                std::fwrite(sv.data(), sizeof(float), sv.size(), df);
            }
            std::fclose(df);
        }
    }
    std::vector<float> attnPre, attnPost, attnComb;
    if (!hc_mixes(model, base, "hc_attn", streams, attnPre, attnPost, attnComb, pos)) {
        return false;
    }
    std::vector<float> cur;
    if (layer == 0 || lastPre == nullptr || lastPre->size() != static_cast<size_t>(kHc)) {
        cur = streams[0];
    } else {
        cur = hc_pre_apply(streams, *lastPre);
    }
    if (const char* cd = std::getenv("DSV41_HC_DUMP")) {
        char cp[512];
        std::snprintf(cp, sizeof(cp), "%s/curpre-l%d-pos%d.bin", cd, layer, pos);
        if (FILE* fp = std::fopen(cp, "wb")) { std::fwrite(cur.data(), sizeof(float), cur.size(), fp); std::fclose(fp); }
    }
    if (!rmsnorm(model, prefix + "attn_norm.weight", cur)) {
        return false;
    }
    RopeParams rope = plain_rope(config != nullptr ? config->ropeBase : 10000.0f);
    if (config != nullptr && layer < static_cast<int>(config->compressRatios.size()) &&
        config->compressRatios[layer] != 0) {
        rope = compressed_rope(*config);
    }
    LayerState* layerState = nullptr;
    LayerState* sourceState = nullptr;
    LayerState* topkState = nullptr;
    const std::vector<CompRow>* compRows = nullptr;
    if (state != nullptr) {
        int src = -1;
        int topkSrc = -1;
        if (config != nullptr && layer < static_cast<int>(config->kvSourceLayer.size()) &&
            config->kvSourceLayer[layer] >= 0) {
            src = config->kvSourceLayer[layer];
        }
        if (config != nullptr && layer < static_cast<int>(config->topkSourceLayer.size()) &&
            config->topkSourceLayer[layer] >= 0) {
            topkSrc = config->topkSourceLayer[layer];
        }
        const int need = std::max({layer, src, topkSrc}) + 1;
        if (state->layers.size() < static_cast<size_t>(need)) {
            state->layers.resize(need);
        }
        layerState = &state->layers[layer];
        if (src >= 0) {
            sourceState = &state->layers[src];
            compRows = &sourceState->comp;
        }
        if (topkSrc >= 0) {
            topkState = &state->layers[topkSrc];
        }
    }
    const auto tLayer0 = std::chrono::steady_clock::now();
    const std::vector<float> compInput = cur;
    if (state != nullptr && config != nullptr && sourceState != nullptr &&
        !update_compressor(model, prefix, *config, layer, pos, compInput, *sourceState)) {
        return false;
    }
    const auto tComp = std::chrono::steady_clock::now();
    const bool qNorm = false;  // deepseek41覆盖路径：wq_b后不执行逐头RMS
    const std::vector<int>* selected = nullptr;
    if (state != nullptr && config != nullptr) {
        const int topkSrc = layer < static_cast<int>(config->topkSourceLayer.size())
            ? config->topkSourceLayer[layer] : -1;
        if (topkSrc == layer && sourceState != nullptr) {
            const bool pick = config->candidateSource == layer;
            const std::vector<int>* cand = nullptr;
            std::vector<int>* picked = nullptr;
            if (pick) {
                picked = &state->candidateBlocks;
            } else if (config->candidateSource >= 0 && layer > config->candidateSource &&
                       !state->candidateBlocks.empty()) {
                cand = &state->candidateBlocks;
            }
            if (!compute_indexer(model, prefix, *config, compInput, pos,
                                 sourceState->comp, layerState->topk, cand, picked)) {
                return false;
            }
        }
        if (topkState != nullptr) {
            selected = &topkState->topk;
        }
    }
    const auto tIdx = std::chrono::steady_clock::now();
    const int rawWindow = config != nullptr ? config->slidingWindow : 0;
    if (!attention(model, prefix, cur, rope, pos, qNorm, layerState, compRows,
                   selected, rawWindow, cur)) {
        return false;
    }
    const auto tAttn = std::chrono::steady_clock::now();
    if (std::getenv("DSV41_DUMP_L1") != nullptr) {
        char dp[256];
        std::snprintf(dp, sizeof(dp), ".probe/our-l%d-attn-pos%d.bin", layer, pos);
        FILE* df = std::fopen(dp, "wb");
        if (df != nullptr) {
            std::fwrite(cur.data(), sizeof(float), cur.size(), df);
            std::fclose(df);
        }
    }
    streams = hc_post_apply(cur, streams, attnPost, attnComb);

    std::vector<float> ffnPre, ffnPost, ffnComb;
    if (!hc_mixes(model, base, "hc_ffn", streams, ffnPre, ffnPost, ffnComb, pos)) {
        return false;
    }
    if (lastPre) {
        *lastPre = ffnPre;
    }
    const std::vector<std::vector<float>> residual = streams;
    cur = hc_pre_apply(streams, attnPre);
    float routeLimit = 0.0f;
    float sharedLimit = 0.0f;
    if (config != nullptr) {
        if (layer < static_cast<int>(config->swigluExp.size())) {
            routeLimit = config->swigluExp[layer];
        }
        if (layer < static_cast<int>(config->swigluShexp.size())) {
            sharedLimit = config->swigluShexp[layer];
        }
    }
    if (!rmsnorm(model, prefix + "ffn_norm.weight", cur) ||
        !moe_ffn(model, prefix, cur, cur, routeLimit, sharedLimit)) {
        return false;
    }
    if (std::getenv("DSV41_DUMP_X") != nullptr) {
        char fp[256];
        std::snprintf(fp, sizeof(fp), ".probe/our-ffn-%d-pos%d.bin", layer, pos);
        FILE* ff = std::fopen(fp, "wb");
        if (ff != nullptr) {
            std::fwrite(cur.data(), sizeof(float), cur.size(), ff);
            std::fclose(ff);
        }
    }
    streams = hc_post_apply(cur, residual, ffnPost, ffnComb);
    if (std::getenv("DSV41_LAYER_TIME") != nullptr) {
        const auto tEnd = std::chrono::steady_clock::now();
        auto ms = [](const auto& a, const auto& b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "layer %d comp=%.1f idx=%.1f attn=%.1f rest=%.1f total=%.1f ms\n",
                     layer, ms(tLayer0, tComp), ms(tComp, tIdx), ms(tIdx, tAttn),
                     ms(tAttn, tEnd), ms(tLayer0, tEnd));
    }
    if (layer == 1 && std::getenv("DSV41_DUMP_L1") != nullptr) {
        char dp[256];
        std::snprintf(dp, sizeof(dp), ".probe/our-l1-out-pos%d.bin", pos);
        FILE* df = std::fopen(dp, "wb");
        if (df != nullptr) {
            for (const auto& sv : streams) {
                std::fwrite(sv.data(), sizeof(float), sv.size(), df);
            }
            std::fclose(df);
        }
    }
    return true;
}

bool layer_n(const gguf::Model& model, int layer, int token,
             std::vector<std::vector<float>>& streams,
             std::vector<float>* lastPre, ForwardState* state, int pos,
             const Config* config) {
    return layer_n_impl(model, layer, token, nullptr, config, nullptr, streams,
                        lastPre, state, pos);
}

bool layer_n_engram(const gguf::Model& model, const gguf::File& engram,
                    const Config& config, int layer, int token,
                    const std::vector<int>& history,
                    std::vector<std::vector<float>>& streams,
                    std::vector<float>* lastPre, ForwardState* state, int pos) {
    return layer_n_impl(model, layer, token, &engram, &config, &history, streams,
                        lastPre, state, pos);
}

bool forward_impl(const gguf::Model& model, const gguf::File* engram,
                  const Config* config, int token,
                  const std::vector<int>& history, int layers, int pos,
                  ForwardState* state, std::vector<float>& logits) {
    const auto fwdStart = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> streams;
    std::vector<float> lastPre;
    for (int l = 0; l < layers; ++l) {
        if (!layer_n_impl(model, l, token, engram, config, &history, streams,
                          &lastPre, state, pos)) {
            return false;
        }
        if (std::getenv("DSV41_NAN_DEBUG") != nullptr) {
            for (int i = 0; i < kHc; ++i) {
                for (int j = 0; j < kHidden; ++j) {
                    if (!std::isfinite(streams[i][j])) {
                        std::fprintf(stderr, "nan layer=%d token=%d pos=%d stream=%d dim=%d\n",
                                     l, token, pos, i, j);
                        return false;
                    }
                }
            }
        }
    }
    std::vector<float> out(kHidden, 0.0f);
    if (lastPre.size() == static_cast<size_t>(kHc)) {
        out = hc_pre_apply(streams, lastPre);
    } else {
        for (const auto& s : streams) {
            for (int i = 0; i < kHidden; ++i) {
                out[i] += s[i] / static_cast<float>(kHc);
            }
        }
    }
    if (!rmsnorm(model, "output_norm.weight", out)) {
        return false;
    }
    const uint64_t outReadBefore = gguf::read_bytes();
    const bool traceOutput = std::getenv("DSV41_TRACE_OUTPUT") != nullptr;
    bool gpuLogits = false;
    double gpuOutputMs = 0.0;
    if (std::getenv("DSV41_OUTPUT_CPU") == nullptr) {
        GpuTensorCache* cache = output_tensor_cache();
        if (cache == nullptr) {
            cache = attention_tensor_cache();
        }
        if (cache != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            gpuLogits = gpu_linear(*cache, model, "output.weight", out, logits);
            gpuOutputMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
    }
    if (gpuLogits) {
        phase_add(4, gpuOutputMs);
    }
    if (!gpuLogits && !linear(model, "output.weight", out, logits)) {
        return false;
    }
    if (traceOutput) {
        const uint64_t outReadAfter = gguf::read_bytes();
        std::fprintf(stderr, "output gpu=%d read_bytes=%llu gpu_ms=%.3f\n", gpuLogits ? 1 : 0,
                     static_cast<unsigned long long>(outReadAfter - outReadBefore), gpuOutputMs);
    }
    if (std::getenv("DSV41_PHASE_TIME") != nullptr) {
        phase_report();
    }
    if (std::getenv("DSV41_FWD_TIME") != nullptr) {
        const auto fend = std::chrono::steady_clock::now();
        static uint64_t lastRead = 0;
        static double lastMs = 0.0, lastMb = 0.0;
        const uint64_t readNow = gguf::read_bytes();
        double msNow = 0.0, mbNow = 0.0;
        cpu_linear_totals(msNow, mbNow);
        std::fprintf(stderr,
                     "forward pos=%d wall=%.0f ms disk=%.0f MB cpu-linear=%.0f ms/%.0f MB\n",
                     pos, std::chrono::duration<double, std::milli>(fend - fwdStart).count(),
                     (readNow - lastRead) / (1024.0 * 1024.0),
                     msNow - lastMs, mbNow - lastMb);
        lastRead = readNow;
        lastMs = msNow;
        lastMb = mbNow;
    }
    return true;
}

bool forward(const gguf::Model& model, int token, int layers,
             std::vector<float>& logits) {
    if (model.files.empty()) {
        return false;
    }
    const Config config = load_config(*model.files[0]);
    return forward_impl(model, nullptr, &config, token, {}, layers, 0, nullptr, logits);
}

bool forward_engram(const gguf::Model& model, const gguf::File& engram,
                    const Config& config, int token,
                    const std::vector<int>& history, int layers,
                    std::vector<float>& logits) {
    return forward_impl(model, &engram, &config, token, history, layers, 0, nullptr, logits);
}

bool forward_step(const gguf::Model& model, const gguf::File* engram,
                  const Config& config, int token,
                  const std::vector<int>& history, int layers, int pos,
                  ForwardState& state, std::vector<float>& logits) {
    return forward_impl(model, engram, &config, token, history, layers, pos,
                        &state, logits);
}

bool layer0(const gguf::Model& model, int token,
            std::vector<std::vector<float>>& streams,
            std::vector<float>* lastPre, ForwardState* state, int pos,
            const Config* config) {
    return layer_n_impl(model, 0, token, nullptr, config, nullptr, streams,
                        lastPre, state, pos);
}

}  // namespace dsv41
