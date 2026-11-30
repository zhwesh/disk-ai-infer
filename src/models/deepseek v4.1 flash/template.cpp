/**
 * V4.1对话模板实现。
 */
#include "models/deepseek v4.1 flash/template.h"

#include <cstdio>

namespace dsv41 {
namespace {

/**
 * 返回消息中第一条指定角色的内容。
 * @param messages 消息列表
 * @param role 角色
 * @returns 内容，缺省为空字符串
 */
std::string findMessage(const std::vector<infer::ChatMessage>& messages,
                        const std::string& role) {
    for (const infer::ChatMessage& message : messages) {
        if (message.role == role) {
            return message.content;
        }
    }
    return std::string();
}

}  // namespace

std::vector<int> DeepSeek41Template::build(
    const std::vector<infer::ChatMessage>& messages, const infer::ChatOptions& options,
    const infer::ITokenizer& tokenizer) const {
    const std::string user = findMessage(messages, "user");
    std::vector<int> prompt;
    if (options.mode == infer::ChatMode::Instruction) {
        const std::string text =
            "### Instruction:\n" + user + "\n\n### Response:\n";
        prompt = tokenizer.encode(text);
        if (options.firstTurn) {
            prompt.insert(prompt.begin(), tokenizer.bosId());
        }
        return prompt;
    }
    if (options.mode == infer::ChatMode::Plain) {
        std::string text;
        if (options.firstTurn && !options.system.empty()) {
            text = "System: " + options.system + "\n";
        }
        text += "User: " + user + "\nAssistant:";
        prompt = tokenizer.encode(text);
        if (options.firstTurn) {
            prompt.insert(prompt.begin(), tokenizer.bosId());
        }
        return prompt;
    }
    if (options.firstTurn) {
        std::string system = options.system;
        if (options.thinking) {
            int effort = options.effort;
            if (effort < 1) {
                effort = 1;
            } else if (effort > 100) {
                effort = 100;
            }
            char prefix[160];
            std::snprintf(prefix, sizeof(prefix),
                          "Reasoning Effort: %d (range 1-100, the higher the value, "
                          "the more thorough the reasoning)\n\n",
                          effort);
            system = std::string(prefix) + system;
        }
        if (!system.empty()) {
            prompt.push_back(chat::kSystemToken);
            const std::vector<int> systemTokens = tokenizer.encode(system);
            prompt.insert(prompt.end(), systemTokens.begin(), systemTokens.end());
        }
    }
    prompt.push_back(chat::kUserToken);
    const std::vector<int> userTokens = tokenizer.encode(user);
    prompt.insert(prompt.end(), userTokens.begin(), userTokens.end());
    prompt.push_back(chat::kAssistantToken);
    if (!options.noTag) {
        prompt.push_back(options.thinking ? chat::kThinkToken : chat::kNoThinkToken);
    }
    if (options.firstTurn) {
        prompt.insert(prompt.begin(), tokenizer.bosId());
    }
    if (!options.primer.empty()) {
        const std::vector<int> primerTokens = tokenizer.encode(options.primer);
        prompt.insert(prompt.end(), primerTokens.begin(), primerTokens.end());
    }
    return prompt;
}

bool DeepSeek41Template::validate(const infer::ITokenizer& tokenizer,
                                  std::string& error) const {
    const std::vector<std::pair<int, std::string>> expected = {
        {tokenizer.bosId(), "<｜begin▁of▁sentence｜>"},
        {chat::kUserToken, "<｜User｜>"},
        {chat::kAssistantToken, "<｜Assistant｜>"},
        {chat::kSystemToken, "<｜System｜>"},
        {chat::kThinkToken, "<think>"},
        {chat::kNoThinkToken, "</think>"},
    };
    for (const auto& item : expected) {
        const std::string text = tokenizer.tokenText(item.first);
        if (text != item.second) {
            error = "特殊token不一致: id=" + std::to_string(item.first) + " text=" + text;
            return false;
        }
    }
    return true;
}

}  // namespace dsv41
