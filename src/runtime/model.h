/**
 * 推理运行时模型抽象与注册表。
 * 应用层只依赖IModel，模型目录提供具体实现并注册架构名。
 */
#pragma once

#include "runtime/chat_template.h"
#include "runtime/tokenizer.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace infer {

/**
 * 缓存统计快照。
 */
struct CacheCounters {
    size_t hits = 0;           // 全部缓存命中
    size_t misses = 0;         // 全部缓存未命中
    size_t expertHits = 0;     // 专家缓存命中
    size_t expertMisses = 0;   // 专家缓存未命中
};

/**
 * 模型加载选项。
 */
struct ModelOptions {
    std::string firstShard;    // 首个分片路径
    std::string engramShard;   // Engram分片路径，空或-表示无
};

/**
 * 推理模型抽象。
 */
class IModel {
public:
    virtual ~IModel() = default;

    /**
     * 计算一个token的前向并输出logits。
     * @param token token编号
     * @param pos 位置
     * @param logits 输出logits
     * @returns 是否成功
     */
    virtual bool forward(int token, int pos, std::vector<float>& logits) = 0;

    /**
     * 清空推理状态。
     */
    virtual void reset() = 0;

    /**
     * 返回层数。
     * @returns 层数
     */
    virtual int numLayers() const = 0;

    /**
     * 返回分词器。
     * @returns 分词器引用
     */
    virtual const ITokenizer& tokenizer() const = 0;

    /**
     * 返回对话模板。
     * @returns 模板引用
     */
    virtual const IChatTemplate& chatTemplate() const = 0;

    /**
     * 返回缓存统计。
     * @returns 统计快照
     */
    virtual CacheCounters cacheCounters() const = 0;

    /**
     * 返回缓存明细文本。
     * @returns 每个缓存的命中与占用信息
     */
    virtual std::string cacheReport() const { return std::string(); }

    /**
     * 返回GPU专家路径回退次数。
     * @returns 回退次数
     */
    virtual int fallbackCount() const { return 0; }
};

/**
 * 模型工厂。
 */
using ModelFactory = std::function<std::unique_ptr<IModel>(const ModelOptions&)>;

/**
 * 架构注册表。
 */
class ModelRegistry {
public:
    /**
     * 注册模型架构。
     * @param arch GGUF中的general.architecture
     * @param factory 工厂函数
     * @returns 是否注册成功
     */
    static bool registerArch(const std::string& arch, ModelFactory factory);

    /**
     * 按GGUF元数据创建模型。
     * @param options 加载选项
     * @returns 模型实例，失败时为nullptr
     */
    static std::unique_ptr<IModel> create(const ModelOptions& options);

    /**
     * 读取GGUF架构名。
     * @param firstShard 首个分片路径
     * @returns 架构名，失败时为空字符串
     */
    static std::string detectArch(const std::string& firstShard);
};

}  // namespace infer
