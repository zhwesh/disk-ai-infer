/**
 * GGUF文件解析与张量索引实现。
 */
#include "core/gguf.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace gguf {
namespace {

double gReadSeconds = 0.0;   // 累计读取耗时
uint64_t gReadBytes = 0;    // 累计读取字节数
std::mutex gReadStatsMutex;  // 读取统计互斥锁

struct TensorReadStat {
    double seconds = 0.0;   // 累计耗时
    uint64_t bytes = 0;     // 累计字节数
    uint64_t calls = 0;     // 调用次数
};
std::unordered_map<std::string, TensorReadStat> gTensorReads;  // 按张量名统计

constexpr uint32_t kGGUFMagic = 0x46554747u;
constexpr uint32_t kGGUFVersion = 3;
constexpr uint64_t kMaxString = 1ull << 30;

/**
 * 向上对齐。
 */
uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

/**
 * 读取固定宽度小端整数。
 */
template <typename T>
T load_le(const unsigned char* p) {
    T v = 0;
    for (size_t i = 0; i < sizeof(T); ++i) {
        v |= static_cast<T>(p[i]) << (8 * i);
    }
    return v;
}

/**
 * 读取器，维护文件内偏移。
 */
struct Reader {
    const File& file;
    uint64_t pos = 0;

    uint8_t u8() {
        unsigned char b = 0;
        file.read_at(pos, &b, 1);
        ++pos;
        return b;
    }

    uint16_t u16() {
        unsigned char b[2];
        file.read_at(pos, b, sizeof(b));
        pos += sizeof(b);
        return load_le<uint16_t>(b);
    }

    uint32_t u32() {
        unsigned char b[4];
        file.read_at(pos, b, sizeof(b));
        pos += sizeof(b);
        return load_le<uint32_t>(b);
    }

    uint64_t u64() {
        unsigned char b[8];
        file.read_at(pos, b, sizeof(b));
        pos += sizeof(b);
        return load_le<uint64_t>(b);
    }

    int64_t i64() {
        return static_cast<int64_t>(u64());
    }

    float f32() {
        const uint32_t bits = u32();
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    double f64() {
        const uint64_t bits = u64();
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    std::string str() {
        const uint64_t bytes = u64();
        if (bytes > kMaxString) {
            throw std::runtime_error("GGUF字符串长度越界");
        }
        std::string value(static_cast<size_t>(bytes), '\0');
        if (bytes > 0) {
            file.read_at(pos, value.data(), static_cast<size_t>(bytes));
            pos += bytes;
        }
        return value;
    }
};

/**
 * 跳过数组元素。
 */
void skip_value(Reader& r, uint32_t type, uint64_t count);

/**
 * 读取元数据值。
 */
MetaValue read_value(Reader& r, uint32_t type, bool keepArray) {
    MetaValue value;
    value.type = type;
    switch (type) {
        case 0:  // UINT8
            value.u = r.u8();
            break;
        case 1:  // INT8
            value.i = static_cast<int8_t>(r.u8());
            break;
        case 2:  // UINT16
            value.u = r.u16();
            break;
        case 3:  // INT16
            value.i = static_cast<int16_t>(r.u16());
            break;
        case 4:  // UINT32
            value.u = r.u32();
            break;
        case 5:  // INT32
            value.i = static_cast<int32_t>(r.u32());
            break;
        case 6:  // FLOAT32
            value.f = r.f32();
            break;
        case 7:  // BOOL
            value.b = r.u8() != 0;
            break;
        case 8:  // STRING
            value.str = r.str();
            break;
        case 9: {  // ARRAY
            const uint32_t elemType = r.u32();
            const uint64_t count = r.u64();
            if (count > kMaxString) {
                throw std::runtime_error("GGUF数组长度越界");
            }
            if (!keepArray) {
                skip_value(r, elemType, count);
                break;
            }
            if (elemType == 8) {
                value.strings.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    value.strings.push_back(r.str());
                }
            } else if ((elemType >= 0 && elemType <= 7) || elemType == 10 || elemType == 11) {
                if (elemType == 6) {
                    value.floats.reserve(static_cast<size_t>(count));
                } else {
                    value.ints.reserve(static_cast<size_t>(count));
                }
                for (uint64_t i = 0; i < count; ++i) {
                    const MetaValue item = read_value(r, elemType, false);
                    if (elemType == 6) {
                        value.floats.push_back(item.f);
                    } else if (elemType == 7) {
                        value.ints.push_back(item.b ? 1 : 0);
                    } else if (elemType == 8) {
                        value.ints.push_back(static_cast<int64_t>(item.u));
                    } else if (elemType == 0 || elemType == 2 || elemType == 4 || elemType == 10) {
                        value.ints.push_back(static_cast<int64_t>(item.u));
                    } else {
                        value.ints.push_back(item.i);
                    }
                }
            } else {
                skip_value(r, elemType, count);
            }
            break;
        }
        case 10:  // UINT64
            value.u = r.u64();
            break;
        case 11:  // INT64
            value.i = r.i64();
            break;
        case 12:  // FLOAT64
            value.f = r.f64();
            break;
        default:
            throw std::runtime_error("GGUF元数据类型未知: " + std::to_string(type));
    }
    return value;
}

void skip_value(Reader& r, uint32_t type, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        switch (type) {
            case 0:
            case 1:
            case 7:
                r.u8();
                break;
            case 2:
            case 3:
                r.u16();
                break;
            case 4:
            case 5:
            case 6:
                r.u32();
                break;
            case 8:
                r.str();
                break;
            case 9: {
                const uint32_t elemType = r.u32();
                const uint64_t elemCount = r.u64();
                skip_value(r, elemType, elemCount);
                break;
            }
            case 10:
            case 11:
            case 12:
                r.u64();
                break;
            default:
                throw std::runtime_error("GGUF数组元素类型未知: " + std::to_string(type));
        }
    }
}

}  // namespace

const char* type_name(uint32_t type) {
    switch (type) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 39: return "MXFP4";
        default: return "UNKNOWN";
    }
}

uint32_t type_block_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 28: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: case 39: return 32;
        case 10: case 11: case 12: case 13: case 14: case 15:
        case 16: case 17: case 18: case 19: case 21: case 22:
        case 23: case 29: return 256;
        case 24: return 1;
        case 25: return 1;
        case 26: return 1;
        case 27: return 1;
        default:
            throw std::runtime_error("GGUF张量类型不支持: " + std::to_string(type));
    }
}

uint32_t type_size(uint32_t type) {
    switch (type) {
        case 0: return 4;    // F32
        case 1: return 2;    // F16
        case 2: return 18;   // Q4_0
        case 3: return 20;   // Q4_1
        case 6: return 22;   // Q5_0
        case 7: return 24;   // Q5_1
        case 8: return 34;   // Q8_0
        case 9: return 40;   // Q8_1
        case 10: return 84;  // Q2_K
        case 11: return 110; // Q3_K
        case 12: return 144; // Q4_K
        case 13: return 176; // Q5_K
        case 14: return 210; // Q6_K
        case 15: return 292; // Q8_K
        case 16: return 66;  // IQ2_XXS
        case 17: return 74;  // IQ2_XS
        case 18: return 98;  // IQ3_XXS
        case 19: return 50;  // IQ1_S
        case 20: return 18;  // IQ4_NL
        case 21: return 110; // IQ3_S
        case 22: return 82;  // IQ2_S
        case 23: return 136; // IQ4_XS
        case 24: return 1;   // I8
        case 25: return 2;   // I16
        case 26: return 4;   // I32
        case 27: return 8;   // I64
        case 28: return 8;   // F64
        case 29: return 56;  // IQ1_M
        case 30: return 2;   // BF16
        case 39: return 17;  // MXFP4
        default:
            throw std::runtime_error("GGUF张量类型不支持: " + std::to_string(type));
    }
}

uint64_t tensor_bytes(uint32_t type, const std::vector<uint64_t>& dims) {
    if (dims.empty()) {
        throw std::runtime_error("GGUF张量维度为空");
    }
    uint64_t numel = 1;
    for (const uint64_t dim : dims) {
        if (dim == 0) {
            throw std::runtime_error("GGUF张量维度包含0");
        }
        if (numel > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error("GGUF张量元素数溢出");
        }
        numel *= dim;
    }
    const uint32_t block = type_block_size(type);
    if (numel % block != 0) {
        throw std::runtime_error("GGUF张量元素数不能被量化块整除");
    }
    const uint64_t blocks = numel / block;
    if (blocks > std::numeric_limits<uint64_t>::max() / type_size(type)) {
        throw std::runtime_error("GGUF张量字节数溢出");
    }
    return blocks * type_size(type);
}

File::~File() {
    close();
}

void File::close() {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

void File::open(const std::string& filePath) {
    close();
    path = filePath;
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("打开GGUF失败: " + path + ": " + std::strerror(errno));
    }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("读取GGUF状态失败: " + path + ": " + std::strerror(errno));
    }
    fileSize = static_cast<uint64_t>(st.st_size);

    Reader r{*this, 0};
    const uint32_t magic = r.u32();
    const uint32_t version = r.u32();
    if (magic != kGGUFMagic) {
        throw std::runtime_error("GGUF魔数不匹配: " + path);
    }
    if (version != kGGUFVersion) {
        throw std::runtime_error("GGUF版本不支持: " + std::to_string(version));
    }
    nTensors = r.u64();
    nMetadata = r.u64();
    if (nTensors > (1ull << 24) || nMetadata > (1ull << 24)) {
        throw std::runtime_error("GGUF头计数越界: " + path);
    }

    for (uint64_t i = 0; i < nMetadata; ++i) {
        const std::string key = r.str();
        const uint32_t type = r.u32();
        metadata[key] = read_value(r, type, true);
    }

    tensors.resize(static_cast<size_t>(nTensors));
    for (uint64_t i = 0; i < nTensors; ++i) {
        TensorInfo& tensor = tensors[static_cast<size_t>(i)];
        tensor.name = r.str();
        const uint32_t nDims = r.u32();
        if (nDims == 0 || nDims > 8) {
            throw std::runtime_error("GGUF张量维度数量非法: " + tensor.name);
        }
        tensor.dims.resize(nDims);
        for (uint32_t d = 0; d < nDims; ++d) {
            tensor.dims[d] = r.u64();
        }
        tensor.type = r.u32();
        tensor.offset = r.u64();
        tensor.bytes = tensor_bytes(tensor.type, tensor.dims);
        if (tensor.offset > fileSize || tensor.bytes > fileSize - tensor.offset) {
            throw std::runtime_error("GGUF张量偏移越界: " + tensor.name);
        }
        if (!index.emplace(tensor.name, static_cast<size_t>(i)).second) {
            throw std::runtime_error("GGUF张量名称重复: " + tensor.name);
        }
    }

    dataOffset = align_up(r.pos, 32);
    if (dataOffset > fileSize) {
        throw std::runtime_error("GGUF数据段偏移越界: " + path);
    }
    for (TensorInfo& tensor : tensors) {
        if (tensor.offset > fileSize - dataOffset ||
            tensor.bytes > fileSize - dataOffset - tensor.offset) {
            throw std::runtime_error("GGUF张量数据越界: " + tensor.name);
        }
        tensor.owner = this;
    }
}

void File::read_at(uint64_t offset, void* dst, size_t bytes) const {
    if (offset > fileSize || bytes > fileSize - offset) {
        throw std::runtime_error("GGUF读取越界: " + path);
    }
    if (std::getenv("DSV41_READ_TRACE") != nullptr && bytes >= (1u << 20)) {
        std::fprintf(stderr, "read-at %s %zu\n", path.c_str(), bytes);
    }
    const auto start = std::chrono::steady_clock::now();
    unsigned char* out = static_cast<unsigned char*>(dst);
    size_t remain = bytes;
    size_t localBytes = 0;
    uint64_t pos = offset;
    while (remain > 0) {
        const ssize_t n = ::pread(fd, out, remain, static_cast<off_t>(pos));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("GGUF读取失败: " + path + ": " + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("GGUF读取提前结束: " + path);
        }
        out += n;
        pos += static_cast<uint64_t>(n);
        remain -= static_cast<size_t>(n);
        localBytes += static_cast<size_t>(n);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::lock_guard<std::mutex> lock(gReadStatsMutex);
    gReadBytes += static_cast<uint64_t>(localBytes);
    gReadSeconds += elapsed.count();
}

void File::read_tensor(const TensorInfo& tensor, void* dst, size_t bytes) const {
    if (bytes > tensor.bytes) {
        throw std::runtime_error("GGUF张量读取超过张量长度: " + tensor.name);
    }
    const auto start = std::chrono::steady_clock::now();
    read_at(dataOffset + tensor.offset, dst, bytes);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::lock_guard<std::mutex> lock(gReadStatsMutex);
    TensorReadStat& stat = gTensorReads[tensor.name];
    stat.seconds += elapsed;
    stat.bytes += bytes;
    stat.calls += 1;
}

const TensorInfo* File::find(const std::string& name) const {
    const auto it = index.find(name);
    return it == index.end() ? nullptr : &tensors[it->second];
}

uint64_t File::get_uint(const std::string& key, uint64_t fallback) const {
    const auto it = metadata.find(key);
    if (it == metadata.end()) {
        return fallback;
    }
    if (it->second.type == 11 || it->second.type == 5) {
        return static_cast<uint64_t>(it->second.i);
    }
    return it->second.u;
}

int64_t File::get_int(const std::string& key, int64_t fallback) const {
    const auto it = metadata.find(key);
    if (it == metadata.end()) {
        return fallback;
    }
    if (it->second.type == 10 || it->second.type == 4 || it->second.type == 2 || it->second.type == 0) {
        return static_cast<int64_t>(it->second.u);
    }
    return it->second.i;
}

bool File::get_bool(const std::string& key, bool fallback) const {
    const auto it = metadata.find(key);
    if (it == metadata.end()) {
        return fallback;
    }
    return it->second.b;
}

float File::get_float(const std::string& key, float fallback) const {
    const auto it = metadata.find(key);
    if (it == metadata.end()) {
        return fallback;
    }
    return static_cast<float>(it->second.f);
}

std::string File::get_string(const std::string& key, const std::string& fallback) const {
    const auto it = metadata.find(key);
    if (it == metadata.end() || it->second.type != 8) {
        return fallback;
    }
    return it->second.str;
}

std::vector<std::string> File::get_strings(const std::string& key) const {
    const auto it = metadata.find(key);
    if (it == metadata.end() || it->second.type != 9) {
        return {};
    }
    return it->second.strings;
}

std::vector<int64_t> File::get_ints(const std::string& key) const {
    const auto it = metadata.find(key);
    if (it == metadata.end() || it->second.type != 9) {
        return {};
    }
    return it->second.ints;
}

std::vector<float> File::get_floats(const std::string& key) const {
    const auto it = metadata.find(key);
    if (it == metadata.end() || it->second.type != 9) {
        return {};
    }
    return it->second.floats;
}

void Model::add_file(const std::string& path) {
    auto file = std::make_unique<File>();
    file->open(path);
    for (TensorInfo& tensor : file->tensors) {
        tensor.owner = file.get();
        tensor.shard = static_cast<int>(file->get_uint("split.no", 0));
        if (index.find(tensor.name) != index.end()) {
            throw std::runtime_error("GGUF模型张量名称重复: " + tensor.name);
        }
        index.emplace(tensor.name, &tensor);
        tensors.push_back(&tensor);
    }
    files.push_back(std::move(file));
}

int Model::add_shards(const std::string& firstShard) {
    const std::regex pattern(R"(-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch match;
    if (!std::regex_search(firstShard, match, pattern)) {
        add_file(firstShard);
        return 1;
    }
    const std::string prefix = firstShard.substr(0, static_cast<size_t>(match.position(0)));
    const std::string countText = match[2].str();
    const int count = std::stoi(countText);
    int added = 0;
    for (int i = 1; i <= count; ++i) {
        char number[16];
        std::snprintf(number, sizeof(number), "%05d", i);
        const std::string path = prefix + "-" + number + "-of-" + countText + ".gguf";
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("GGUF分片缺失: " + path);
        }
        add_file(path);
        ++added;
    }
    return added;
}

const TensorInfo* Model::find(const std::string& name) const {
    const auto it = index.find(name);
    return it == index.end() ? nullptr : it->second;
}

void Model::read_tensor(const TensorInfo& tensor, void* dst, size_t bytes) const {
    if (tensor.owner == nullptr) {
        throw std::runtime_error("GGUF张量无归属文件: " + tensor.name);
    }
    const std::string& name = tensor.name;
    if (std::getenv("DSV41_IO_TRACE") != nullptr && bytes >= (1u << 20)) {
        std::fprintf(stderr, "tensor-read %-46s %7.1f MB\n", name.c_str(),
                     bytes / (1024.0 * 1024.0));
    }
    const bool cacheable = hostCacheLimit > 0 && bytes == tensor.bytes &&
                           (bytes <= (32u << 20) ||
                            name.find("attn") != std::string::npos ||
                            name.find("_shexp") != std::string::npos ||
                            name.find("output.weight") != std::string::npos);
    if (cacheable) {
        std::lock_guard<std::mutex> lock(hostCacheMutex);
        auto it = hostCache.find(tensor.name);
        if (it == hostCache.end() && hostCacheBytes + bytes <= hostCacheLimit) {
            std::vector<unsigned char> buf(bytes);
            tensor.owner->read_tensor(tensor, buf.data(), bytes);
            hostCacheBytes += bytes;
            ++hostCacheMisses;
            it = hostCache.emplace(tensor.name, std::move(buf)).first;
        }
        if (it != hostCache.end()) {
            ++hostCacheHits;
            std::memcpy(dst, it->second.data(), bytes);
            return;
        }
        ++hostCacheMisses;
    }
    if (std::getenv("DSV41_IO_TRACE") != nullptr && bytes >= (1u << 20)) {
        std::fprintf(stderr, "disk-read %-46s %7.1f MB\n", name.c_str(),
                     bytes / (1024.0 * 1024.0));
    }
    tensor.owner->read_tensor(tensor, dst, bytes);
}

void Model::enable_host_attn_cache(size_t limitBytes) {
    std::lock_guard<std::mutex> lock(hostCacheMutex);
    hostCacheLimit = limitBytes;
}

void Model::host_cache_breakdown(size_t& attn, size_t& shexp, size_t& output) const {
    std::lock_guard<std::mutex> lock(hostCacheMutex);
    attn = shexp = output = 0;
    for (const auto& kv : hostCache) {
        if (kv.first.find("attn") != std::string::npos) {
            attn += kv.second.size();
        } else if (kv.first.find("_shexp") != std::string::npos) {
            shexp += kv.second.size();
        } else if (kv.first.find("output.weight") != std::string::npos) {
            output += kv.second.size();
        }
    }
}

void Model::host_cache_stats(size_t& hits, size_t& misses, size_t& bytes) const {
    std::lock_guard<std::mutex> lock(hostCacheMutex);
    hits = hostCacheHits;
    misses = hostCacheMisses;
    bytes = hostCacheBytes;
}

double read_seconds() {
    std::lock_guard<std::mutex> lock(gReadStatsMutex);
    return gReadSeconds;
}

uint64_t read_bytes() {
    std::lock_guard<std::mutex> lock(gReadStatsMutex);
    return gReadBytes;
}

void reset_io_stats() {
    std::lock_guard<std::mutex> lock(gReadStatsMutex);
    gReadSeconds = 0.0;
    gReadBytes = 0;
    gTensorReads.clear();
}

void dump_read_stats(int topN) {
    std::vector<std::pair<std::string, TensorReadStat>> rows;
    {
        std::lock_guard<std::mutex> lock(gReadStatsMutex);
        rows.assign(gTensorReads.begin(), gTensorReads.end());
    }
    const bool byCalls = std::getenv("DSV41_IO_CALLS") != nullptr;
    std::sort(rows.begin(), rows.end(), [byCalls](const auto& a, const auto& b) {
        if (byCalls) {
            return a.second.calls > b.second.calls;
        }
        return a.second.bytes > b.second.bytes;
    });
    const int count = topN < 0 ? static_cast<int>(rows.size())
                               : std::min<int>(topN, static_cast<int>(rows.size()));
    for (int i = 0; i < count; ++i) {
        const auto& row = rows[static_cast<size_t>(i)];
        std::printf("io-top %-42s mb=%9.1f sec=%8.2f calls=%llu\n", row.first.c_str(),
                    row.second.bytes / (1024.0 * 1024.0), row.second.seconds,
                    static_cast<unsigned long long>(row.second.calls));
    }
}

}  // namespace gguf
