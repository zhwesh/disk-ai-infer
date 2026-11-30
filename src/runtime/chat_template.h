/**
 * 推理运行时对话模板接口。
 * 模型目录负责模板细节，应用层只构造消息与选项。
 */
#pragma once

#include "runtime/tokenizer.h"

#include <string>
#include <vector>

namespace infer {

/**
 * 对话消息。
 */
struct ChatMessage {
    std::string role;      // system、user或assistant
    std::string content;   // 消息文本
};

/**
 * 提示模式。
 */
enum class ChatMode {
    Plain,        // User/Assistant纯文本
    Special,      // 模型特殊token
    Instruction   // ### Instruction/Response
};

/**
 * 模板选项。
 */
struct ChatOptions {
    ChatMode mode = ChatMode::Special;   // 提示模式
    bool thinking = false;              // 是否thinking
    int effort = 75;                    // thinking强度
    bool noTag = false;                 // 不添加think标记
    bool firstTurn = true;              // 是否首轮
    std::string system;                 // system文本
    std::string primer;                 // 回复前缀
};

/**
 * 对话模板抽象。
 */
class IChatTemplate {
public:
    virtual ~IChatTemplate() = default;

    /**
     * 将消息构建为token序列。
     * @param messages 本轮消息
     * @param options 模板选项
     * @param tokenizer 分词器
     * @returns 提示token序列
     */
    virtual std::vector<int> build(const std::vector<ChatMessage>& messages,
                                   const ChatOptions& options,
                                   const ITokenizer& tokenizer) const = 0;

    /**
     * 校验模板依赖的特殊token。
     * @param tokenizer 分词器
     * @param error 错误信息输出
     * @returns 是否通过
     */
    virtual bool validate(const ITokenizer& tokenizer, std::string& error) const = 0;
};

}  // namespace infer
