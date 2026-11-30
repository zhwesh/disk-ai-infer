/**
 * DeepSeek-V4.1 GGUF分词器。
 */
#pragma once

#include "core/gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

/**
 * 字节级BPE分词器。
 */
class Tokenizer {
public:
    /**
     * 从GGUF元数据加载词表与合并表。
     * @param file GGUF文件
     * @returns 是否加载成功
     */
    bool load(const gguf::File& file);

    /**
     * 编码UTF-8文本。
     * @param text 输入文本
     * @returns token编号序列
     */
    std::vector<int> encode(const std::string& text) const;

    /**
     * 解码token编号序列。
     * @param ids token编号序列
     * @returns UTF-8文本
     */
    std::string decode(const std::vector<int>& ids) const;

    /**
     * 读取token编号对应的词表字符串。
     * @param id token编号
     * @returns 词表字符串；编号越界时返回空字符串
     */
    std::string token_text(int id) const;

private:
    std::vector<std::string> tokens_;                       // 编号到token
    std::unordered_map<std::string, int> vocab_;            // token到编号
    std::unordered_map<std::string, int> ranks_;            // 合并对到优先级
    std::unordered_map<uint32_t, uint32_t> byteToChar_;     // 字节到Unicode码点
    std::unordered_map<uint32_t, uint8_t> charToByte_;      // Unicode码点到字节
};

}  // namespace dsv41
