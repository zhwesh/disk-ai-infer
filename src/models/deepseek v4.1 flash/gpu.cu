/**
 * V4.1显存专家缓存与GPU专家FFN实现。
 */
#include "models/deepseek v4.1 flash/gpu.h"

#include <chrono>

#include "ops/iq_quant.h"
#include "models/deepseek v4.1 flash/attn.h"

#include <cuda_runtime.h>

#include <cmath>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

/************************************************** */

/**
 * 返回专家切片本地缓存目录。
 * @returns 目录路径，空串表示禁用
 */
std::string sliceCacheDir() {
    const char* env = std::getenv("DSV41_EXPERT_CACHE_DIR");
    std::string dir = env != nullptr ? env : "/var/tmp/dsv41-expert-cache";
    if (dir.empty()) {
        return std::string();
    }
    ::mkdir(dir.c_str(), 0775);
    return dir;
}

/**
 * 返回专家切片本地缓存容量上限。
 * @returns 容量字节数
 */
size_t sliceCacheCap() {
    const char* env = std::getenv("DSV41_EXPERT_CACHE_MB");
    long mb = env != nullptr ? std::atol(env) : 12000L;
    if (mb <= 0) {
        return 0;
    }
    return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
}

/**
 * 返回专家切片缓存文件路径。
 * @param key 切片键
 * @returns 文件路径，空串表示禁用
 */
std::string sliceCachePath(const std::string& key) {
    std::string dir = sliceCacheDir();
    if (dir.empty()) {
        return std::string();
    }
    std::string name = key;
    for (char& ch : name) {
        if (ch == '/' || ch == '#' || ch == '.') {
            ch = '_';
        }
    }
    return dir + "/" + name + ".bin";
}

/**
 * 从缓存文件读取切片。
 * @param path 文件路径
 * @param dst 目标缓冲
 * @param bytes 字节数
 * @returns 是否读取完整
 */
bool readSliceFile(const std::string& path, void* dst, size_t bytes) {
    if (path.empty()) {
        return false;
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = ::read(fd, static_cast<char*>(dst) + got, bytes - got);
        if (n <= 0) {
            break;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (got != bytes) {
        ::unlink(path.c_str());
        return false;
    }
    return true;
}

/**
 * 写入缓存文件。
 * @param path 文件路径
 * @param src 源缓冲
 * @param bytes 字节数
 */
void writeSliceFile(const std::string& path, const void* src, size_t bytes) {
    if (path.empty()) {
        return;
    }
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return;
    }
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = ::write(fd, static_cast<const char*>(src) + done, bytes - done);
        if (n <= 0) {
            break;
        }
        done += static_cast<size_t>(n);
    }
    ::close(fd);
    if (done != bytes) {
        ::unlink(path.c_str());
    }
}

/**
 * 按容量上限淘汰最旧的缓存文件。
 * @param capBytes 容量上限
 */
void evictSliceCache(size_t capBytes) {
    static size_t writes = 0;
    if (capBytes == 0 || (++writes % 64) != 0) {
        return;
    }
    std::string dir = sliceCacheDir();
    if (dir.empty()) {
        return;
    }
    DIR* d = ::opendir(dir.c_str());
    if (d == nullptr) {
        return;
    }
    struct Item {
        std::string path;
        size_t bytes;
        time_t mtime;
    };
    std::vector<Item> items;
    size_t total = 0;
    while (struct dirent* e = ::readdir(d)) {
        const char* n = e->d_name;
        if (std::strstr(n, ".bin") == nullptr) {
            continue;
        }
        std::string path = dir + "/" + n;
        struct stat st;
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        items.push_back({path, static_cast<size_t>(st.st_size), st.st_mtime});
        total += static_cast<size_t>(st.st_size);
    }
    ::closedir(d);
    if (total <= capBytes) {
        return;
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return a.mtime < b.mtime;
    });
    const size_t target = capBytes * 9 / 10;
    for (const Item& item : items) {
        ::unlink(item.path.c_str());
        total -= item.bytes;
        if (total <= target) {
            break;
        }
    }
}

}  // namespace

namespace dsv41 {

namespace {
double gPhaseMs[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
std::map<std::string, double> gLinearMs;
std::map<std::string, double> gAcqMs;
std::map<std::string, double> gKernMs;

bool phaseEnabled() {
    static const bool on = std::getenv("DSV41_PHASE_TIME") != nullptr;
    return on;
}
}

void phase_add(int slot, double ms) {
    if (slot >= 0 && slot < 8) {
        gPhaseMs[slot] += ms;
    }
}

void phase_report() {
    std::fprintf(stderr,
                 "phase attn=%.1f shared=%.1f experts=%.1f linear=%.1f output=%.1f "
                 "exp_load=%.1f exp_compute=%.1f other=%.1f ms\n",
                 gPhaseMs[0], gPhaseMs[1], gPhaseMs[2], gPhaseMs[3], gPhaseMs[4],
                 gPhaseMs[5], gPhaseMs[6], gPhaseMs[7]);
    if (std::getenv("DSV41_PHASE_TOP") != nullptr && !gLinearMs.empty()) {
        std::vector<std::pair<double, std::string>> rows;
        for (const auto& kv : gLinearMs) {
            rows.emplace_back(kv.second, kv.first);
        }
        std::sort(rows.begin(), rows.end(), std::greater<std::pair<double, std::string>>());
        for (size_t i = 0; i < rows.size() && i < 10; ++i) {
            std::fprintf(stderr, "linear-top %-40s ms=%.1f\n", rows[i].second.c_str(),
                         rows[i].first);
        }
        gLinearMs.clear();
        std::vector<std::pair<double, std::string>> acq;
        std::vector<std::pair<double, std::string>> kern;
        for (const auto& kv : gAcqMs) {
            acq.emplace_back(kv.second, kv.first);
        }
        for (const auto& kv : gKernMs) {
            kern.emplace_back(kv.second, kv.first);
        }
        std::sort(acq.begin(), acq.end(), [](const auto& x, const auto& y) {
            return x.second > y.second;
        });
        std::sort(kern.begin(), kern.end(), [](const auto& x, const auto& y) {
            return x.second > y.second;
        });
        for (size_t i = 0; i < acq.size() && i < 5; ++i) {
            std::fprintf(stderr, "acq-top  %-40s ms=%.1f\n", acq[i].second.c_str(), acq[i].first);
        }
        for (size_t i = 0; i < kern.size() && i < 5; ++i) {
            std::fprintf(stderr, "kern-top %-40s ms=%.1f\n", kern[i].second.c_str(), kern[i].first);
        }
        gAcqMs.clear();
        gKernMs.clear();
    }
    for (int i = 0; i < 8; ++i) {
        gPhaseMs[i] = 0.0;
    }
}

namespace {
thread_local int gNoPhase = 0;

struct PhaseTimer {
    int slot;
    cudaEvent_t a;
    cudaEvent_t b;
    bool on;
    std::string name;
    explicit PhaseTimer(int s, bool enable = true, const std::string& n = std::string())
        : slot(s), a(nullptr), b(nullptr), on(enable && phaseEnabled()), name(n) {
        if (!on) {
            return;
        }
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a);
    }
    ~PhaseTimer() {
        if (!on) {
            return;
        }
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        phase_add(slot, ms);
        if (!name.empty() && std::getenv("DSV41_PHASE_TOP") != nullptr) {
            gLinearMs[name] += ms;
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
};
}

namespace {

GpuExpertCache* gCache = nullptr;
GpuTensorCache* gTensors = nullptr;
GpuTensorCache* gAttentionTensors = nullptr;
GpuTensorCache* gOutputTensors = nullptr;
int gExpertFallbacks = 0;

void check(cudaError_t err, const char* action) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

GpuTensorCache::GpuTensorCache(size_t capacityBytes)
    : capacity_(capacityBytes), used_(0), tick_(0), hits_(0), misses_(0),
      evictions_(0), diskBytes_(0), h2dBytes_(0) {}

GpuTensorCache::~GpuTensorCache() {
    for (Entry& entry : entries_) {
        cudaFree(entry.device);
    }
}

bool GpuTensorCache::evict(size_t need) {
    while (used_ + need > capacity_) {
        if (entries_.empty()) {
            return false;
        }
        auto victim = std::min_element(entries_.begin(), entries_.end(),
            [](const Entry& a, const Entry& b) { return a.tick < b.tick; });
        cudaFree(victim->device);
        used_ -= victim->bytes;
        entries_.erase(victim);
        ++evictions_;
    }
    return true;
}

bool GpuTensorCache::acquire(const gguf::Model& model, const std::string& name,
                             const void*& device, size_t& bytes, uint32_t& type,
                             int& rows, int& cols) {
    for (Entry& entry : entries_) {
        if (entry.key == name) {
            entry.tick = ++tick_;
            device = entry.device;
            bytes = entry.bytes;
            type = entry.type;
            rows = entry.rows;
            cols = entry.cols;
            ++hits_;
            return true;
        }
    }
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->owner == nullptr ||
        (tensor->dims.size() != 2 && tensor->dims.size() != 3) ||
        tensor->dims[0] == 0 || tensor->dims[1] == 0) {
        return false;
    }
    const size_t nbytes = static_cast<size_t>(tensor->bytes);
    if (!evict(nbytes)) {
        return false;
    }
    std::vector<unsigned char> host(nbytes);
    model.read_tensor(*tensor, host.data(), nbytes);
    const bool padQ6K = tensor->type == 14 && name.find("output_a") == std::string::npos &&
                        name.find("exps") == std::string::npos &&
                        nbytes % sizeof(iq::BlockQ6K) == 0;
    const size_t devBytes = padQ6K
                                ? (nbytes / sizeof(iq::BlockQ6K)) * iq::kQ6KPaddedBytes
                                : nbytes;
    void* dev = nullptr;
    if (cudaMalloc(&dev, devBytes) != cudaSuccess) {
        return false;
    }
    if (padQ6K) {
        try {
            iq::repack_q6k_padded(host.data(), dev, nbytes / sizeof(iq::BlockQ6K), nullptr);
        } catch (...) {
            cudaFree(dev);
            return false;
        }
    } else if (cudaMemcpy(dev, host.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev);
        return false;
    }
    const uint32_t devType = padQ6K ? iq::kQ6KPaddedType : tensor->type;
    entries_.push_back(Entry{name, dev, devBytes, devType,
                             static_cast<int>(tensor->dims[1]),
                             static_cast<int>(tensor->dims[0]), ++tick_});
    used_ += devBytes;
    diskBytes_ += nbytes;
    h2dBytes_ += devBytes;
    ++misses_;
    device = dev;
    bytes = devBytes;
    type = devType;
    rows = static_cast<int>(tensor->dims[1]);
    cols = static_cast<int>(tensor->dims[0]);
    return true;
}

bool gpu_linear(GpuTensorCache& cache, const gguf::Model& model,
                const std::string& name, const std::vector<float>& x,
                std::vector<float>& y) {
    PhaseTimer phaseTimer(3, gNoPhase == 0 && name != "output.weight",
                          gNoPhase == 0 ? name : std::string());
    const bool detailed = gNoPhase == 0 && std::getenv("DSV41_PHASE_TOP") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const void* weights = nullptr;
    size_t bytes = 0;
    uint32_t type = 0;
    int rows = 0;
    int cols = 0;
    if (!cache.acquire(model, name, weights, bytes, type, rows, cols)) {
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (detailed) {
        gAcqMs[name] += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (std::getenv("DSV41_TRACE_LINEAR") != nullptr) {
        static int gLinCalls = 0;
        if (gLinCalls < 40) {
            std::fprintf(stderr, "gemv %s rows=%d cols=%d type=%d bytes=%zu\n",
                         name.c_str(), rows, (int)cols, (int)type, bytes);
            ++gLinCalls;
        }
    }
    if (type != 13 && type != 8 && type != 14 && type != 16 && type != 17 &&
        type != 18 && type != 19 && type != 20 && type != 21 && type != 22 &&
        type != 39 && type != iq::kQ6KPaddedType) {
        return false;
    }
    if (x.size() != static_cast<size_t>(cols)) {
        return false;
    }
    float* devX = nullptr;
    float* devY = nullptr;
    if (cudaMalloc(&devX, x.size() * sizeof(float)) != cudaSuccess) {
        return false;
    }
    if (cudaMalloc(&devY, static_cast<size_t>(rows) * sizeof(float)) != cudaSuccess) {
        cudaFree(devX);
        return false;
    }
    bool ok = cudaMemcpy(devX, x.data(), x.size() * sizeof(float),
                         cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        try {
            iq::gemv(type, weights, devX, devY, rows, cols, nullptr);
        } catch (...) {
            ok = false;
        }
    }
    y.resize(static_cast<size_t>(rows));
    if (ok) {
        ok = cudaMemcpy(y.data(), devY, y.size() * sizeof(float),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(devX);
    cudaFree(devY);
    if (detailed) {
        gKernMs[name] += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t1).count();
    }
    return ok;
}

bool gpu_linear_grouped(GpuTensorCache& cache, const gguf::Model& model,
                        const std::string& name, const std::vector<float>& x,
                        int groups, std::vector<float>& y) {
    const void* weights = nullptr;
    size_t bytes = 0;
    uint32_t type = 0;
    int rows = 0;
    int cols = 0;
    if (groups <= 0 ||
        !cache.acquire(model, name, weights, bytes, type, rows, cols)) {
        return false;
    }
    if (type != 13 && type != 8 && type != 14 && type != 16 && type != 17 &&
        type != 18 && type != 19 && type != 20 && type != 21 && type != 22 &&
        type != 39 && type != iq::kQ6KPaddedType) {
        return false;
    }
    if (x.size() != static_cast<size_t>(cols) * static_cast<size_t>(groups) ||
        rows % groups != 0) {
        return false;
    }
    const int groupRows = rows / groups;
    const size_t rowBytes = bytes / static_cast<size_t>(rows);
    float* devX = nullptr;
    float* devY = nullptr;
    if (cudaMalloc(&devX, static_cast<size_t>(cols) * sizeof(float)) != cudaSuccess) {
        return false;
    }
    if (cudaMalloc(&devY, static_cast<size_t>(groupRows) * sizeof(float)) != cudaSuccess) {
        cudaFree(devX);
        return false;
    }
    y.resize(static_cast<size_t>(rows));
    bool ok = true;
    for (int g = 0; g < groups && ok; ++g) {
        const float* xg = x.data() + static_cast<size_t>(g) * cols;
        const void* wg = static_cast<const unsigned char*>(weights) +
            static_cast<size_t>(g) * static_cast<size_t>(groupRows) * rowBytes;
        ok = cudaMemcpy(devX, xg, static_cast<size_t>(cols) * sizeof(float),
                        cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok) {
            try {
                iq::gemv(type, wg, devX, devY, groupRows, cols, nullptr);
            } catch (...) {
                ok = false;
            }
        }
        if (ok) {
            ok = cudaMemcpy(y.data() + static_cast<size_t>(g) * groupRows, devY,
                            static_cast<size_t>(groupRows) * sizeof(float),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    }
    cudaFree(devX);
    cudaFree(devY);
    return ok;
}

bool gpu_shared_ffn(const gguf::Model& model, const std::string& prefix,
                    const std::vector<float>& x, std::vector<float>& y,
                    float clampLimit) {
    GpuTensorCache* cache = tensor_cache();
    if (cache == nullptr) {
        return false;
    }
    PhaseTimer phaseTimer(1);
    struct NoPhaseGuard {
        NoPhaseGuard() { ++gNoPhase; }
        ~NoPhaseGuard() { --gNoPhase; }
    } noPhaseGuard;
    std::vector<float> gate;
    std::vector<float> up;
    if (!gpu_linear(*cache, model, prefix + "ffn_gate_shexp.weight", x, gate) ||
        !gpu_linear(*cache, model, prefix + "ffn_up_shexp.weight", x, up) ||
        gate.size() != up.size()) {
        return false;
    }
    for (size_t i = 0; i < gate.size(); ++i) {
        const float g = clampLimit > 0.0f ? std::min(gate[i], clampLimit) : gate[i];
        const float u = clampLimit > 0.0f
            ? std::min(clampLimit, std::max(-clampLimit, up[i])) : up[i];
        gate[i] = g / (1.0f + std::exp(-g)) * u;
    }
    return gpu_linear(*cache, model, prefix + "ffn_down_shexp.weight", gate, y);
}


bool gpu_attention(const std::vector<float>& q,
                   const std::vector<std::vector<float>>& keys,
                   int keyStart,
                   const std::vector<const std::vector<float>*>& comp,
                   const std::vector<float>& sinks,
                   std::vector<float>& out) {
    const int heads = static_cast<int>(sinks.size());
    if (heads <= 0 || q.size() % static_cast<size_t>(heads) != 0) {
        return false;
    }
    PhaseTimer phaseTimer(0);
    const int headDim = static_cast<int>(q.size() / static_cast<size_t>(heads));
    const int start = std::max(0, std::min(keyStart, static_cast<int>(keys.size())));
    const int nRaw = static_cast<int>(keys.size()) - start;
    const int nComp = static_cast<int>(comp.size());
    std::vector<float> flatKeys;
    flatKeys.reserve(static_cast<size_t>(nRaw) * headDim);
    for (int i = start; i < static_cast<int>(keys.size()); ++i) {
        const auto& k = keys[static_cast<size_t>(i)];
        if (k.size() != static_cast<size_t>(headDim)) {
            return false;
        }
        flatKeys.insert(flatKeys.end(), k.begin(), k.end());
    }
    std::vector<float> flatComp;
    flatComp.reserve(static_cast<size_t>(nComp) * headDim);
    for (const auto* c : comp) {
        if (c == nullptr || c->size() != static_cast<size_t>(headDim)) {
            return false;
        }
        flatComp.insert(flatComp.end(), c->begin(), c->end());
    }
    float* dq = nullptr;
    float* dk = nullptr;
    float* dc = nullptr;
    float* ds = nullptr;
    float* dy = nullptr;
    bool ok = true;
    ok = ok && cudaMalloc(&dq, q.size() * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&dk, std::max<size_t>(1, flatKeys.size()) * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&dc, std::max<size_t>(1, flatComp.size()) * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&ds, sinks.size() * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&dy, q.size() * sizeof(float)) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        if (!flatKeys.empty()) {
            ok = ok && cudaMemcpy(dk, flatKeys.data(), flatKeys.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!flatComp.empty()) {
            ok = ok && cudaMemcpy(dc, flatComp.data(), flatComp.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        ok = ok && cudaMemcpy(ds, sinks.data(), sinks.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        try {
            attention_launch(dq, dk, nRaw, dc, nComp, ds, heads, headDim, dy, nullptr);
        } catch (...) {
            ok = false;
        }
    }
    if (ok) {
        out.resize(q.size());
        ok = cudaMemcpy(out.data(), dy, q.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dc);
    cudaFree(ds);
    cudaFree(dy);
    return ok;
}

void set_tensor_cache(GpuTensorCache* cache) {
    gTensors = cache;
}

GpuTensorCache* tensor_cache() {
    return gTensors;
}

void set_output_tensor_cache(GpuTensorCache* cache) { gOutputTensors = cache; }

GpuTensorCache* output_tensor_cache() { return gOutputTensors; }

void set_attention_tensor_cache(GpuTensorCache* cache) {
    gAttentionTensors = cache;
}

GpuTensorCache* attention_tensor_cache() {
    return gAttentionTensors;
}

GpuExpertCache::GpuExpertCache(size_t capacityBytes)
    : capacity_(capacityBytes), used_(0), tick_(0), hits_(0), misses_(0),
      evictions_(0), diskBytes_(0), h2dBytes_(0) {}

GpuExpertCache::~GpuExpertCache() {
    clear();
}

void GpuExpertCache::clear() {
    for (Entry& entry : entries_) {
        cudaFree(entry.device);
    }
    entries_.clear();
    used_ = 0;
}

bool GpuExpertCache::evict(size_t need) {
    while (used_ + need > capacity_) {
        if (entries_.empty()) {
            return false;
        }
        auto victim = std::min_element(entries_.begin(), entries_.end(),
            [](const Entry& a, const Entry& b) { return a.tick < b.tick; });
        cudaFree(victim->device);
        used_ -= victim->bytes;
        entries_.erase(victim);
        ++evictions_;
    }
    return true;
}

bool GpuExpertCache::acquire(const gguf::Model& model, const std::string& name,
                             int expert, const void*& device, size_t& bytes) {
    const std::string key = name + "#" + std::to_string(expert);
    for (Entry& entry : entries_) {
        if (entry.key == key) {
            entry.tick = ++tick_;
            device = entry.device;
            bytes = entry.bytes;
            ++hits_;
            return true;
        }
    }
    const gguf::TensorInfo* tensor = model.find(name);
    if (tensor == nullptr || tensor->owner == nullptr || tensor->dims.size() != 3 ||
        expert < 0 || expert >= static_cast<int>(tensor->dims[2])) {
        return false;
    }
    const size_t rows = static_cast<size_t>(tensor->dims[1]);
    const size_t experts = static_cast<size_t>(tensor->dims[2]);
    if (rows == 0 || experts == 0) {
        return false;
    }
    const size_t rowBytes = static_cast<size_t>(tensor->bytes / (rows * experts));
    const size_t expertBytes = rowBytes * rows;
    if (expertBytes == 0 || expertBytes > capacity_) {
        return false;
    }
    if (!evict(expertBytes)) {
        return false;
    }
    std::vector<unsigned char> raw(expertBytes);
    const uint64_t offset = tensor->owner->dataOffset + tensor->offset +
                            static_cast<uint64_t>(expert) * expertBytes;
    const std::string cachePath = sliceCachePath(key);
    const auto readStart = std::chrono::steady_clock::now();
    auto readEnd = readStart;
    if (!readSliceFile(cachePath, raw.data(), expertBytes)) {
        tensor->owner->read_at(offset, raw.data(), raw.size());
        readEnd = std::chrono::steady_clock::now();
        readSeconds_ += std::chrono::duration<double>(readEnd - readStart).count();
        writeSliceFile(cachePath, raw.data(), expertBytes);
        evictSliceCache(sliceCacheCap());
    }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, expertBytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (cudaMemcpy(ptr, raw.data(), expertBytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(ptr);
        cudaGetLastError();
        return false;
    }
    const auto copyEnd = std::chrono::steady_clock::now();
    h2dSeconds_ += std::chrono::duration<double>(copyEnd - readEnd).count();
    entries_.push_back({key, ptr, expertBytes, ++tick_});
    used_ += expertBytes;
    ++misses_;
    diskBytes_ += expertBytes;
    h2dBytes_ += expertBytes;
    device = ptr;
    bytes = expertBytes;
    return true;
}

bool gpu_expert_ffn(const gguf::Model& model, GpuExpertCache& cache,
                    const std::string& prefix, int expert,
                    const std::vector<float>& x, std::vector<float>& y,
                    float clampLimit) {
    const auto computeStart = std::chrono::steady_clock::now();
    const std::string gateName = prefix + "ffn_gate_exps.weight";
    const std::string upName = prefix + "ffn_up_exps.weight";
    const std::string downName = prefix + "ffn_down_exps.weight";
    const gguf::TensorInfo* gate = model.find(gateName);
    const gguf::TensorInfo* up = model.find(upName);
    const gguf::TensorInfo* down = model.find(downName);
    if (gate == nullptr || up == nullptr || down == nullptr ||
        gate->dims.size() != 3 || up->dims.size() != 3 || down->dims.size() != 3) {
        return false;
    }
    const int cols = static_cast<int>(gate->dims[0]);
    const int ffn = static_cast<int>(gate->dims[1]);
    if (static_cast<int>(x.size()) != cols || up->dims[0] != gate->dims[0] ||
        up->dims[1] != gate->dims[1] || down->dims[0] != gate->dims[1] ||
        down->dims[1] != gate->dims[0]) {
        return false;
    }
    const void* gateDev = nullptr;
    const void* upDev = nullptr;
    const void* downDev = nullptr;
    size_t gateBytes = 0;
    size_t upBytes = 0;
    size_t downBytes = 0;
    if (!cache.acquire(model, gateName, expert, gateDev, gateBytes) ||
        !cache.acquire(model, upName, expert, upDev, upBytes) ||
        !cache.acquire(model, downName, expert, downDev, downBytes)) {
        return false;
    }

    float* xDev = nullptr;
    float* gateOut = nullptr;
    float* upOut = nullptr;
    float* downOut = nullptr;
    bool ok = false;
    try {
        check(cudaMalloc(&xDev, x.size() * sizeof(float)), "cudaMalloc x");
        check(cudaMalloc(&gateOut, static_cast<size_t>(ffn) * sizeof(float)), "cudaMalloc gate");
        check(cudaMalloc(&upOut, static_cast<size_t>(ffn) * sizeof(float)), "cudaMalloc up");
        check(cudaMalloc(&downOut, static_cast<size_t>(cols) * sizeof(float)), "cudaMalloc down");
        check(cudaMemcpy(xDev, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
        iq::gemv(gate->type, gateDev, xDev, gateOut, ffn, cols);
        iq::gemv(up->type, upDev, xDev, upOut, ffn, cols);
        std::vector<float> gateHost(ffn);
        std::vector<float> upHost(ffn);
        check(cudaMemcpy(gateHost.data(), gateOut, gateHost.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy gate");
        check(cudaMemcpy(upHost.data(), upOut, upHost.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy up");
        for (int i = 0; i < ffn; ++i) {
            const float g = clampLimit > 0.0f ? std::min(gateHost[i], clampLimit) : gateHost[i];
            const float u = clampLimit > 0.0f
                ? std::min(clampLimit, std::max(-clampLimit, upHost[i])) : upHost[i];
            gateHost[i] = g * (1.0f / (1.0f + std::exp(-g))) * u;
        }
        check(cudaMemcpy(gateOut, gateHost.data(), gateHost.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "copy swiglu");
        iq::gemv(down->type, downDev, gateOut, downOut, cols, ffn);
        y.resize(cols);
        check(cudaMemcpy(y.data(), downOut, y.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy down");
        check(cudaDeviceSynchronize(), "sync");
        ok = true;
    } catch (const std::exception&) {
        cudaGetLastError();
        ok = false;
    }
    cudaFree(xDev);
    cudaFree(gateOut);
    cudaFree(upOut);
    cudaFree(downOut);
    cache.add_compute_seconds(std::chrono::duration<double>(
        std::chrono::steady_clock::now() - computeStart).count());
    return ok;
}

void note_gpu_expert_fallback() { ++gExpertFallbacks; }

int gpu_expert_fallbacks() { return gExpertFallbacks; }

void reset_gpu_expert_fallbacks() { gExpertFallbacks = 0; }

void set_expert_cache(GpuExpertCache* cache) {
    gCache = cache;
}

GpuExpertCache* expert_cache() {
    return gCache;
}


bool gpu_expert_ffn_batch(const gguf::Model& model, GpuExpertCache& cache,
                          const std::string& prefix, const std::vector<int>& experts,
                          const std::vector<float>& x, std::vector<std::vector<float>>& ys,
                          float clampLimit) {
    const int n = static_cast<int>(experts.size());
    if (n <= 0) {
        if (std::getenv("DSV41_GPU_DEBUG") != nullptr) std::fprintf(stderr, "expert-batch fail line %d\n", __LINE__);
        return false;
    }
    PhaseTimer phaseTimer(2);
    const std::string gateName = prefix + "ffn_gate_exps.weight";
    const std::string upName = prefix + "ffn_up_exps.weight";
    const std::string downName = prefix + "ffn_down_exps.weight";
    const gguf::TensorInfo* gate = model.find(gateName);
    const gguf::TensorInfo* up = model.find(upName);
    const gguf::TensorInfo* down = model.find(downName);
    if (gate == nullptr || up == nullptr || down == nullptr ||
        gate->dims.size() != 3 || up->dims.size() != 3 || down->dims.size() != 3 ||
        gate->type != up->type) {
        if (std::getenv("DSV41_GPU_DEBUG") != nullptr) std::fprintf(stderr, "expert-batch fail line %d\n", __LINE__);
        return false;
    }
    const int cols = static_cast<int>(gate->dims[0]);
    const int ffn = static_cast<int>(gate->dims[1]);
    if (static_cast<int>(x.size()) != cols || up->dims[0] != gate->dims[0] ||
        up->dims[1] != gate->dims[1] || down->dims[0] != gate->dims[1] ||
        down->dims[1] != gate->dims[0]) {
        if (std::getenv("DSV41_GPU_DEBUG") != nullptr) std::fprintf(stderr, "expert-batch fail line %d\n", __LINE__);
        return false;
    }
    std::vector<const void*> gatePtrs(n), upPtrs(n), downPtrs(n);
    const auto loadStart = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        size_t bytes = 0;
        if (!cache.acquire(model, gateName, experts[i], gatePtrs[i], bytes) ||
            !cache.acquire(model, upName, experts[i], upPtrs[i], bytes) ||
            !cache.acquire(model, downName, experts[i], downPtrs[i], bytes)) {
            if (std::getenv("DSV41_GPU_DEBUG") != nullptr) std::fprintf(stderr, "expert-batch fail line %d\n", __LINE__);
            return false;
        }
    }
    phase_add(5, std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - loadStart).count());
    std::vector<const uint8_t*> gateHost(n), upHost(n), downHost(n);
    for (int i = 0; i < n; ++i) {
        gateHost[i] = static_cast<const uint8_t*>(gatePtrs[i]);
        upHost[i] = static_cast<const uint8_t*>(upPtrs[i]);
        downHost[i] = static_cast<const uint8_t*>(downPtrs[i]);
    }
    float* xDev = nullptr;
    float* gateOut = nullptr;
    float* upOut = nullptr;
    float* downOut = nullptr;
    bool ok = false;
    const auto start = std::chrono::steady_clock::now();
    try {
        check(cudaMalloc(&xDev, x.size() * sizeof(float)), "cudaMalloc x");
        check(cudaMalloc(&gateOut, static_cast<size_t>(n) * ffn * sizeof(float)), "cudaMalloc gate");
        check(cudaMalloc(&upOut, static_cast<size_t>(n) * ffn * sizeof(float)), "cudaMalloc up");
        check(cudaMalloc(&downOut, static_cast<size_t>(n) * cols * sizeof(float)), "cudaMalloc down");
        check(cudaMemcpy(xDev, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
        std::vector<const void*> gateArgs(n), upArgs(n), downArgs(n);
        std::vector<const float*> xPtrs(n, xDev);
        for (int i = 0; i < n; ++i) {
            gateArgs[i] = gateHost[i];
            upArgs[i] = upHost[i];
            downArgs[i] = downHost[i];
        }
        iq::gemv_experts(gate->type, gateArgs.data(), xPtrs.data(),
                         gateOut, ffn, cols, n);
        iq::gemv_experts(up->type, upArgs.data(), xPtrs.data(),
                         upOut, ffn, cols, n);
        std::vector<float> gateHostOut(static_cast<size_t>(n) * ffn);
        std::vector<float> upHostOut(static_cast<size_t>(n) * ffn);
        check(cudaMemcpy(gateHostOut.data(), gateOut, gateHostOut.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy gate");
        check(cudaMemcpy(upHostOut.data(), upOut, upHostOut.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy up");
        for (size_t i = 0; i < gateHostOut.size(); ++i) {
            const float g = clampLimit > 0.0f ? std::min(gateHostOut[i], clampLimit) : gateHostOut[i];
            const float u = clampLimit > 0.0f
                ? std::min(clampLimit, std::max(-clampLimit, upHostOut[i])) : upHostOut[i];
            gateHostOut[i] = g * (1.0f / (1.0f + std::exp(-g))) * u;
        }
        check(cudaMemcpy(gateOut, gateHostOut.data(), gateHostOut.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "copy swiglu");
        std::vector<const float*> xGatePtrs(n);
        for (int i = 0; i < n; ++i) {
            xGatePtrs[i] = gateOut + static_cast<size_t>(i) * ffn;
        }
        iq::gemv_experts(down->type, downArgs.data(), xGatePtrs.data(),
                         downOut, cols, ffn, n);
        check(cudaDeviceSynchronize(), "sync");
        std::vector<float> downHostOut(static_cast<size_t>(n) * cols);
        check(cudaMemcpy(downHostOut.data(), downOut, downHostOut.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy down");
        ys.resize(n);
        for (int i = 0; i < n; ++i) {
            ys[i].assign(downHostOut.begin() + static_cast<size_t>(i) * cols,
                         downHostOut.begin() + static_cast<size_t>(i + 1) * cols);
        }
        ok = true;
    } catch (const std::exception&) {
        cudaGetLastError();
        ok = false;
    }
    cudaFree(xDev);
    cudaFree(gateOut);
    cudaFree(upOut);
    cudaFree(downOut);
    cache.add_compute_seconds(std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count());
    return ok;
}

}  // namespace dsv41
