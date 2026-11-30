/**
 * 推理运行时分词器接口。
 * 具体词表与切分规则由模型实现提供，运行时只依赖该抽象。
 */
#pragma once

#include <string>
#include <vector>

namespace infer {

/**
 * 分词器抽象。
 */
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    /**
     * 将UTF-8文本编码为token编号。
     * @param text 输入文本
     * @returns token编号序列
     */
    virtual std::vector<int> encode(const std::string& text) const = 0;

    /**
     * 将token编号序列解码为UTF-8文本。
     * @param ids token编号序列
     * @returns 解码文本
     */
    virtual std::string decode(const std::vector<int>& ids) const = 0;

    /**
     * 返回token编号对应的词表字符串。
     * @param id token编号
     * @returns 词表字符串
     */
    virtual std::string tokenText(int id) const = 0;

    /**
     * 返回起始token编号。
     * @returns BOS编号
     */
    virtual int bosId() const = 0;

    /**
     * 返回结束token编号。
     * @returns EOS编号
     */
    virtual int eosId() const = 0;
};

}  // namespace infer
