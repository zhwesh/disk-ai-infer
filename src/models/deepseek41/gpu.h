/**
 * V4.1显存专家缓存与GPU专家FFN。
 */
#pragma once

#include "core/gguf.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

/**
 * 显存专家切片缓存。
 */
class GpuExpertCache {
public:
    /**
     * 构造缓存。
     * @param capacityBytes 显存容量上限
     */
    explicit GpuExpertCache(size_t capacityBytes = 8ULL * 1024 * 1024 * 1024);
    ~GpuExpertCache();

    GpuExpertCache(const GpuExpertCache&) = delete;
    GpuExpertCache& operator=(const GpuExpertCache&) = delete;

    /**
     * 获取一个专家切片的显存指针。
     * @param model 模型
     * @param name 张量名
     * @param expert 专家编号
     * @param device 显存指针输出
     * @param bytes 切片字节数输出
     * @returns 是否成功
     */
    bool acquire(const gguf::Model& model, const std::string& name, int expert,
                 const void*& device, size_t& bytes);

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t evictions() const { return evictions_; }
    size_t disk_bytes() const { return diskBytes_; }
    size_t h2d_bytes() const { return h2dBytes_; }
    size_t used_bytes() const { return used_; }
    double read_seconds() const { return readSeconds_; }
    double h2d_seconds() const { return h2dSeconds_; }
    double compute_seconds() const { return computeSeconds_; }
    void add_compute_seconds(double value) { computeSeconds_ += value; }

private:
    struct Entry {
        std::string key;
        void* device;
        size_t bytes;
        uint64_t tick;
    };

    bool evict(size_t need);
    void clear();

    std::vector<Entry> entries_;
    size_t capacity_;
    size_t used_;
    uint64_t tick_;
    size_t hits_;
    size_t misses_;
    size_t evictions_;
    size_t diskBytes_;
    size_t h2dBytes_;
    double readSeconds_ = 0.0;
    double h2dSeconds_ = 0.0;
    double computeSeconds_ = 0.0;
};

/**
 * 使用显存缓存计算一个专家的FFN。
 * @param model 模型
 * @param cache 显存缓存
 * @param prefix 层前缀
 * @param expert 专家编号
 * @param x 输入
 * @param y 输出
 * @returns 是否成功
 */
bool gpu_expert_ffn(const gguf::Model& model, GpuExpertCache& cache,
                    const std::string& prefix, int expert,
                    const std::vector<float>& x, std::vector<float>& y,
                    float clampLimit);

/**
 * 使用显存缓存批量计算多个专家的FFN。
 * @param model 模型
 * @param cache 显存缓存
 * @param prefix 层前缀
 * @param experts 专家编号
 * @param x 输入
 * @param ys 每个专家的输出
 * @returns 是否成功
 */
/**
 * 累加阶段耗时
 * @param slot 阶段编号
 * @param ms 毫秒
 */
void phase_add(int slot, double ms);

/**
 * 打印并清零阶段耗时
 */
void phase_report();

bool gpu_expert_ffn_batch(const gguf::Model& model, GpuExpertCache& cache,
                          const std::string& prefix, const std::vector<int>& experts,
                          const std::vector<float>& x, std::vector<std::vector<float>>& ys,
                          float clampLimit);


/**
 * 显存完整张量缓存。
 */
class GpuTensorCache {
public:
    /**
     * 构造缓存。
     * @param capacityBytes 显存容量上限
     */
    explicit GpuTensorCache(size_t capacityBytes = 1ULL * 1024 * 1024 * 1024);
    ~GpuTensorCache();

    GpuTensorCache(const GpuTensorCache&) = delete;
    GpuTensorCache& operator=(const GpuTensorCache&) = delete;

    /**
     * 获取一个完整张量的显存指针。
     * @param model 模型
     * @param name 张量名
     * @param device 显存指针输出
     * @param bytes 张量字节数输出
     * @param type 张量类型输出
     * @param rows 行数输出
     * @param cols 列数输出
     * @returns 是否成功
     */
    bool acquire(const gguf::Model& model, const std::string& name,
                 const void*& device, size_t& bytes, uint32_t& type,
                 int& rows, int& cols);

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t evictions() const { return evictions_; }
    size_t disk_bytes() const { return diskBytes_; }
    size_t h2d_bytes() const { return h2dBytes_; }
    size_t used_bytes() const { return used_; }

private:
    struct Entry {
        std::string key;
        void* device;
        size_t bytes;
        uint32_t type;
        int rows;
        int cols;
        uint64_t tick;
    };

    bool evict(size_t need);

    std::vector<Entry> entries_;
    size_t capacity_;
    size_t used_;
    uint64_t tick_;
    size_t hits_;
    size_t misses_;
    size_t evictions_;
    size_t diskBytes_;
    size_t h2dBytes_;
};

/**
 * 使用显存缓存计算一个二维线性层。
 * @param cache 显存缓存
 * @param model 模型
 * @param name 张量名
 * @param x 输入
 * @param y 输出
 * @returns 是否成功
 */
bool gpu_linear(GpuTensorCache& cache, const gguf::Model& model,
                const std::string& name, const std::vector<float>& x,
                std::vector<float>& y);
/**
 * 使用显存缓存计算分组矩阵乘。
 * @param cache 显存张量缓存
 * @param model 模型
 * @param name 张量名
 * @param x 输入
 * @param groups 分组数
 * @param y 输出
 * @returns 是否成功
 */
bool gpu_linear_grouped(GpuTensorCache& cache, const gguf::Model& model,
                        const std::string& name, const std::vector<float>& x,
                        int groups, std::vector<float>& y);

/**
 * 使用显存缓存计算共享专家FFN。
 * @param model 模型
 * @param prefix 层前缀
 * @param x 输入
 * @param y 输出
 * @returns 是否成功
 */
bool gpu_shared_ffn(const gguf::Model& model, const std::string& prefix,
                    const std::vector<float>& x, std::vector<float>& y,
                    float clampLimit);

bool gpu_attention(const std::vector<float>& q,
                   const std::vector<std::vector<float>>& keys,
                   int keyStart,
                   const std::vector<const std::vector<float>*>& comp,
                   const std::vector<float>& sinks,
                   std::vector<float>& out);

/**
 * 设置当前线程使用的张量缓存。
 * @param cache 缓存指针，可为空
 */
void set_tensor_cache(GpuTensorCache* cache);

/**
 * 返回当前线程使用的张量缓存。
 * @returns 缓存指针，可为空
 */
GpuTensorCache* tensor_cache();

/**
 * 设置当前线程使用的attention张量缓存。
 * @param cache 缓存指针，可为空
 */
void set_attention_tensor_cache(GpuTensorCache* cache);

void set_output_tensor_cache(GpuTensorCache* cache);

GpuTensorCache* output_tensor_cache();

/**
 * 返回当前线程使用的attention张量缓存。
 * @returns 缓存指针，可为空
 */
GpuTensorCache* attention_tensor_cache();

/**
 * 设置当前线程使用的专家缓存。
 * @param cache 缓存指针，可为空
 */
void set_expert_cache(GpuExpertCache* cache);

int gpu_expert_fallbacks();

void reset_gpu_expert_fallbacks();

/**
 * 返回当前线程使用的专家缓存。
 * @returns 缓存指针，可为空
 */
GpuExpertCache* expert_cache();

}  // namespace dsv41
