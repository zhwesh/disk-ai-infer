/**
 * GGUF文件解析与张量索引。
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace gguf {

/**
 * 返回累计GGUF读取耗时。
 * @returns 读取耗时，单位秒
 */
double read_seconds();

/**
 * 返回累计GGUF读取字节数。
 * @returns 读取字节数
 */
uint64_t read_bytes();

/**
 * 重置GGUF读取统计。
 */
void reset_io_stats();

/**
 * 输出按张量统计的读取卷与耗时
 * @param topN 输出条目数，负值输出全部
 */
void dump_read_stats(int topN = 20);

/**
 * GGUF张量类型编号。
 */
enum class Type : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30
};

/**
 * 元数据值。
 */
struct MetaValue {
    uint32_t type = 0;              // GGUF元数据类型
    uint64_t u = 0;                 // 无符号标量
    int64_t i = 0;                  // 有符号标量
    double f = 0.0;                 // 浮点标量
    bool b = false;                 // 布尔标量
    std::string str;                // 字符串标量
    std::vector<std::string> strings;  // 字符串数组
    std::vector<int64_t> ints;      // 整数数组
    std::vector<float> floats;      // 浮点数组
};

/**
 * 张量描述。
 */
struct TensorInfo {
    std::string name;               // 张量名称
    std::vector<uint64_t> dims;     // 维度，dims[0]为最内层
    uint32_t type = 0;              // GGUF类型编号
    uint64_t offset = 0;            // 数据段相对偏移
    uint64_t bytes = 0;             // 张量字节数
    int shard = 0;                  // 分片编号
    const struct File* owner = nullptr;  // 所属文件
};

/**
 * 单个GGUF文件。
 */
struct File {
    std::string path;               // 文件路径
    int fd = -1;                    // 只读文件描述符
    uint64_t fileSize = 0;          // 文件字节数
    uint64_t dataOffset = 0;        // 数据段起始偏移
    uint64_t nTensors = 0;          // 张量数量
    uint64_t nMetadata = 0;         // 元数据项数量
    std::map<std::string, MetaValue> metadata;  // 元数据
    std::vector<TensorInfo> tensors;            // 张量表
    std::unordered_map<std::string, size_t> index;  // 名称到张量表下标

    File() = default;
    ~File();

    File(const File&) = delete;
    File& operator=(const File&) = delete;

    /**
     * 打开并解析GGUF文件。
     * @param path 文件路径
     */
    void open(const std::string& path);

    /**
     * 关闭文件。
     */
    void close();

    /**
     * 读取文件区间。
     * @param offset 文件绝对偏移
     * @param dst 目标缓冲区
     * @param bytes 读取字节数
     */
    void read_at(uint64_t offset, void* dst, size_t bytes) const;

    /**
     * 读取张量数据。
     * @param tensor 张量描述
     * @param dst 目标缓冲区
     * @param bytes 读取字节数
     */
    void read_tensor(const TensorInfo& tensor, void* dst, size_t bytes) const;

    /**
     * 查找张量。
     * @param name 张量名称
     * @returns 张量描述指针，未找到时为nullptr
     */
    const TensorInfo* find(const std::string& name) const;

    /**
     * 查询标量元数据。
     */
    uint64_t get_uint(const std::string& key, uint64_t fallback = 0) const;
    int64_t get_int(const std::string& key, int64_t fallback = 0) const;
    float get_float(const std::string& key, float fallback = 0.0f) const;
    bool get_bool(const std::string& key, bool fallback = false) const;
    std::string get_string(const std::string& key, const std::string& fallback = "") const;
    std::vector<std::string> get_strings(const std::string& key) const;
    std::vector<int64_t> get_ints(const std::string& key) const;
    std::vector<float> get_floats(const std::string& key) const;
};

/**
 * 多分片GGUF模型。
 */
struct Model {
    std::vector<std::unique_ptr<File>> files;  // 文件集合
    std::vector<const TensorInfo*> tensors;    // 全部张量
    std::unordered_map<std::string, const TensorInfo*> index;  // 名称索引

    /**
     * 添加一个GGUF文件。
     * @param path 文件路径
     */
    void add_file(const std::string& path);

    /**
     * 按分片文件名模式添加全部分片。
     * @param firstShard 第一个分片路径
     * @returns 添加的分片数量
     */
    int add_shards(const std::string& firstShard);

    /**
     * 查找张量。
     */
    const TensorInfo* find(const std::string& name) const;

    /**
     * 读取张量。
     */
    void read_tensor(const TensorInfo& tensor, void* dst, size_t bytes) const;

    /**
     * 启用attention张量的主机内存缓存。
     * @param limitBytes 缓存上限字节数，0 表示关闭
     */
    void enable_host_attn_cache(size_t limitBytes);

    /**
     * 读取主机缓存统计
     * @param hits 命中次数
     * @param misses 未命中次数
     * @param bytes 已缓存字节数
     */
    void host_cache_stats(size_t& hits, size_t& misses, size_t& bytes) const;

    /**
     * 按类别统计主机缓存字节数
     * @param attn attention类字节数
     * @param shexp 共享专家类字节数
     * @param output 输出层字节数
     */
    void host_cache_breakdown(size_t& attn, size_t& shexp, size_t& output) const;

    mutable std::unordered_map<std::string, std::vector<unsigned char>> hostCache;  // 常驻张量
    mutable size_t hostCacheBytes = 0;   // 已缓存字节数
    mutable size_t hostCacheHits = 0;    // 命中次数
    mutable size_t hostCacheMisses = 0;  // 未命中次数
    size_t hostCacheLimit = 0;           // 缓存上限
    mutable std::mutex hostCacheMutex;   // 缓存互斥锁
};

/**
 * 返回类型名称。
 */
const char* type_name(uint32_t type);

/**
 * 返回量化块元素数。
 */
uint32_t type_block_size(uint32_t type);

/**
 * 返回量化块字节数。
 */
uint32_t type_size(uint32_t type);

/**
 * 计算张量字节数。
 */
uint64_t tensor_bytes(uint32_t type, const std::vector<uint64_t>& dims);

}  // namespace gguf
