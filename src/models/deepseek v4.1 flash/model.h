/**
 * V4.1模型实现：加载、前向与缓存管理。
 */
#pragma once

#include "core/gguf.h"
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/gpu.h"
#include "models/deepseek v4.1 flash/layer.h"
#include "models/deepseek v4.1 flash/template.h"
#include "models/deepseek v4.1 flash/tokenizer.h"
#include "runtime/model.h"

#include <memory>
#include <string>
#include <vector>

namespace dsv41 {

/**
 * V4.1分词器到运行时接口的适配器。
 */
class TokenizerAdapter : public infer::ITokenizer {
public:
    /**
     * 构造适配器。
     * @param tokenizer V4.1分词器
     * @param bos BOS编号
     * @param eos EOS编号
     */
    TokenizerAdapter(const Tokenizer& tokenizer, int bos, int eos)
        : tokenizer_(tokenizer), bos_(bos), eos_(eos) {}

    std::vector<int> encode(const std::string& text) const override {
        return tokenizer_.encode(text);
    }

    std::string decode(const std::vector<int>& ids) const override {
        return tokenizer_.decode(ids);
    }

    std::string tokenText(int id) const override {
        return tokenizer_.token_text(id);
    }

    int bosId() const override { return bos_; }
    int eosId() const override { return eos_; }

private:
    const Tokenizer& tokenizer_;   // V4.1分词器
    int bos_;                      // BOS编号
    int eos_;                      // EOS编号
};

/**
 * V4.1模型。
 */
class DeepSeek41Model : public infer::IModel {
public:
    /**
     * 加载V4.1模型。
     * @param options 加载选项
     */
    explicit DeepSeek41Model(const infer::ModelOptions& options);

    ~DeepSeek41Model() override;

    bool forward(int token, int pos, std::vector<float>& logits) override;

    void reset() override;

    int numLayers() const override { return config_.nLayer; }

    const infer::ITokenizer& tokenizer() const override { return *adapter_; }

    const infer::IChatTemplate& chatTemplate() const override { return template_; }

    infer::CacheCounters cacheCounters() const override;

    std::string cacheReport() const override;

    int fallbackCount() const override;

    /**
     * 返回V4.1配置。
     * @returns 配置引用
     */
    const Config& config() const { return config_; }

private:
    /**
     * 按环境变量创建显存缓存。
     */
    void setupCaches();

    gguf::Model model_;                                  // 主模型
    gguf::File engram_;                                  // Engram分片
    const gguf::File* engramPtr_ = nullptr;              // Engram指针
    Config config_;                                      // 模型配置
    Tokenizer tokenizer_;                                // 分词器
    std::unique_ptr<infer::ITokenizer> adapter_;         // 分词器适配器
    DeepSeek41Template template_;                        // 对话模板
    ForwardState state_;                                 // K/V状态
    std::vector<int> history_;                           // 历史token
    std::unique_ptr<GpuExpertCache> expertCache_;        // 专家缓存
    std::unique_ptr<GpuTensorCache> tensorCache_;        // 张量缓存
    std::unique_ptr<GpuTensorCache> attnCache_;          // attention缓存
    std::unique_ptr<GpuTensorCache> outputCache_;        // 输出缓存
    std::unique_ptr<GpuTensorCache> engramCache_;        // Engram缓存
};

}  // namespace dsv41
