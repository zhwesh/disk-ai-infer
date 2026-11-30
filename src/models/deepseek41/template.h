/**
 * V4.1对话模板。
 */
#pragma once

#include "runtime/chat_template.h"

#include <string>
#include <vector>

namespace dsv41 {

/**
 * V4.1特殊token编号。
 */
namespace chat {
constexpr int kUserToken = 128803;      // <｜User｜>
constexpr int kAssistantToken = 128804; // <｜Assistant｜>
constexpr int kSystemToken = 128799;    // <｜System｜>
constexpr int kThinkToken = 128821;     // <think>
constexpr int kNoThinkToken = 128822;   // </think>
}  // namespace chat

/**
 * V4.1对话模板实现。
 */
class DeepSeek41Template : public infer::IChatTemplate {
public:
    std::vector<int> build(const std::vector<infer::ChatMessage>& messages,
                           const infer::ChatOptions& options,
                           const infer::ITokenizer& tokenizer) const override;

    bool validate(const infer::ITokenizer& tokenizer, std::string& error) const override;
};

}  // namespace dsv41
