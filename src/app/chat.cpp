#include "models/deepseek41/config.h"
#include "models/deepseek41/layer.h"
#include "models/deepseek41/gpu.h"
#include "models/deepseek41/engram.h"
#include "models/deepseek41/tokenizer.h"
#include "core/gguf.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <limits>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <locale.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kUserToken = 128803;
constexpr int kAssistantToken = 128804;
constexpr int kSystemToken = 128799;    // <｜System｜>
constexpr int kNoThinkToken = 128822;   // </think>
constexpr int kThinkToken = 128821;     // <think>

dsv41::GpuTensorCache* gEngramCache = nullptr;

bool engramGpuLinear(const gguf::Model& model, const std::string& name,
                     const std::vector<float>& x, std::vector<float>& y) {
    return gEngramCache != nullptr && dsv41::gpu_linear(*gEngramCache, model, name, x, y);
}

/**
 * 按温度与top-p从logits采样一个token。
 * @param logits 模型输出logits
 * @param temperature 温度，<=0时退化为argmax
 * @param topP 核采样阈值
 * @param rng 随机数引擎
 * @returns 采样得到的token编号
 */
int sample_token(const std::vector<float>& logits, float temperature, float topP,
                 std::mt19937& rng) {
    if (logits.empty()) {
        return 1;
    }
    if (temperature <= 0.0f) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) -
                                logits.begin());
    }
    std::vector<int> order(logits.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return logits[a] > logits[b]; });
    const float maxLogit = logits[static_cast<size_t>(order[0])];
    std::vector<double> probs(order.size());
    double total = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
        const double value =
            std::exp(static_cast<double>(logits[static_cast<size_t>(order[i])] - maxLogit) /
                     static_cast<double>(temperature));
        probs[i] = value;
        total += value;
    }
    for (double& value : probs) {
        value /= total;
    }
    size_t keep = probs.size();
    if (topP > 0.0f && topP < 1.0f) {
        double cumulative = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cumulative += probs[i];
            if (cumulative >= static_cast<double>(topP)) {
                keep = i + 1;
                break;
            }
        }
    }
    double mass = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        mass += probs[i];
    }
    std::uniform_real_distribution<double> dist(0.0, mass);
    const double pick = dist(rng);
    double cumulative = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        cumulative += probs[i];
        if (pick <= cumulative) {
            return order[i];
        }
    }
    return order[keep - 1];
}

int sample_without_eos(const std::vector<float>& logits, float temperature, float topP,
                       std::mt19937& rng) {
    std::vector<float> filtered = logits;
    if (filtered.size() > 1) {
        filtered[1] = -std::numeric_limits<float>::infinity();
    }
    return sample_token(filtered, temperature, topP, rng);
}

/**
 * 将秒数格式化为分秒字符串。
 * @param seconds 秒数
 * @returns 形如00分12秒的字符串
 */
std::string formatDuration(double seconds) {
    const int total = static_cast<int>(std::llround(seconds));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d分%02d秒", total / 60, total % 60);
    return std::string(buf);
}

/**
 * 后台打印推理计时。
 */
class Progress {
public:
    void start() {
        if (!isatty(fileno(stderr))) {
            return;
        }
        start_ = std::chrono::steady_clock::now();
        stop_.store(false);
        thread_ = std::thread([this]() {
            while (!stop_.load()) {
                const double seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_).count();
                std::fprintf(stderr, "\r推理中 %s", formatDuration(seconds).c_str());
                std::fflush(stderr);
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        });
    }

    void stop() {
        stop_.store(true);
        if (thread_.joinable()) {
            thread_.join();
        }
        if (isatty(fileno(stderr))) {
            std::fprintf(stderr, "\r%*s\r", 32, "");
            std::fflush(stderr);
        }
    }

private:
    std::atomic<bool> stop_{false};
    std::chrono::steady_clock::time_point start_{};
    std::thread thread_;
};

/**
 * 缓存统计快照。
 */
struct CacheSnapshot {
    size_t hits = 0;
    size_t misses = 0;
    size_t expertHits = 0;
    size_t expertMisses = 0;
};

/**
 * 读取当前显存缓存统计。
 * @param expert 专家缓存
 * @param tensor 张量缓存
 * @param attn attention缓存
 * @param output 输出缓存
 * @param engram Engram缓存
 * @returns 统计快照
 */
CacheSnapshot snapshot(const dsv41::GpuExpertCache* expert,
                       const dsv41::GpuTensorCache* tensor,
                       const dsv41::GpuTensorCache* attn,
                       const dsv41::GpuTensorCache* output,
                       const dsv41::GpuTensorCache* engram) {
    CacheSnapshot s;
    if (expert != nullptr) {
        s.expertHits = expert->hits();
        s.expertMisses = expert->misses();
        s.hits += s.expertHits;
        s.misses += s.expertMisses;
    }
    const dsv41::GpuTensorCache* caches[] = {tensor, attn, output, engram};
    for (const dsv41::GpuTensorCache* cache : caches) {
        if (cache != nullptr) {
            s.hits += cache->hits();
            s.misses += cache->misses();
        }
    }
    return s;
}

/**
 * 计算两个快照的增量。
 * @param before 起始快照
 * @param after 结束快照
 * @returns 增量统计
 */
CacheSnapshot delta(const CacheSnapshot& before, const CacheSnapshot& after) {
    CacheSnapshot s;
    s.hits = after.hits - before.hits;
    s.misses = after.misses - before.misses;
    s.expertHits = after.expertHits - before.expertHits;
    s.expertMisses = after.expertMisses - before.expertMisses;
    return s;
}

/**
 * 计算命中率。
 * @param hits 命中数
 * @param misses 未命中数
 * @returns 百分比；无访问时返回负值
 */
double hitRate(size_t hits, size_t misses) {
    if (hits + misses == 0) {
        return -1.0;
    }
    return 100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses);
}

/**
 * 打印命中率。
 * @param label 标签
 * @param hits 命中数
 * @param misses 未命中数
 */
void printRate(const char* label, size_t hits, size_t misses) {
    const double rate = hitRate(hits, misses);
    if (rate < 0.0) {
        std::printf("%s --", label);
    } else {
        std::printf("%s %.1f%%", label, rate);
    }
}

/**
 * 打印一次对话统计。
 * @param totalSeconds 总耗时
 * @param prefillSeconds 首token耗时
 * @param decodeSeconds 解码耗时
 * @param promptTokens 提示token数
 * @param generatedTokens 生成token数
 * @param contextTokens 上下文token数
 * @param maxContext 上下文上限
 * @param cache 本轮缓存增量
 */
void printStats(double totalSeconds, double prefillSeconds, double decodeSeconds,
                int promptTokens, int generatedTokens, int contextTokens,
                int maxContext, const CacheSnapshot& cache,
                uint64_t readBytes, double readSeconds) {
    const int decodeTokens = generatedTokens > 1 ? generatedTokens - 1 : 0;
    const double decodeRate = decodeSeconds > 0.0 && decodeTokens > 0
                                  ? static_cast<double>(decodeTokens) / decodeSeconds
                                  : 0.0;
    const double totalRate = totalSeconds > 0.0
                                 ? static_cast<double>(generatedTokens) / totalSeconds
                                 : 0.0;
    std::printf("用时 %s，首token %s\n", formatDuration(totalSeconds).c_str(),
                formatDuration(prefillSeconds).c_str());
    std::printf("提示 %d tokens，生成 %d tokens，上下文 %d / %d tokens\n",
                promptTokens, generatedTokens, contextTokens, maxContext);
    if (decodeTokens > 0) {
        std::printf("解码 %.2f tok/s，总吞吐 %.2f tok/s\n", decodeRate, totalRate);
    } else {
        std::printf("解码 --，总吞吐 %.2f tok/s\n", totalRate);
    }
    std::printf("I/O 读取 %.1f MB，读写耗时 %.1f s\n",
                static_cast<double>(readBytes) / (1024.0 * 1024.0), readSeconds);
    printRate("缓存命中率", cache.hits, cache.misses);
    printRate("，专家", cache.expertHits, cache.expertMisses);
    std::printf("\n");
}

/**
 * 判断字符串是否为退出命令。
 * @param line 输入
 * @returns 是否退出
 */

/**
 * 返回指定字节位置前一个UTF-8码点的起始位置。
 * @param point 当前字节位置
 * @returns 前一个码点起始位置
 */
int utf8Prev(int point) {
    if (point <= 0) {
        return 0;
    }
    int i = point - 1;
    while (i > 0 && (static_cast<unsigned char>(rl_line_buffer[i]) & 0xC0) == 0x80) {
        --i;
    }
    return i;
}

/**
 * 返回指定字节位置后一个UTF-8码点的结束位置。
 * @param point 当前字节位置
 * @returns 后一个码点结束位置
 */
int utf8Next(int point) {
    if (point >= rl_end) {
        return rl_end;
    }
    int i = point + 1;
    while (i < rl_end && (static_cast<unsigned char>(rl_line_buffer[i]) & 0xC0) == 0x80) {
        ++i;
    }
    return i;
}

/**
 * 删除光标前一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8Rubout(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point <= 0) {
        rl_ding();
        return 0;
    }
    const int start = utf8Prev(rl_point);
    const int bytes = rl_point - start;
    std::memmove(rl_line_buffer + start, rl_line_buffer + rl_point,
                 static_cast<size_t>(rl_end - rl_point + 1));
    rl_point = start;
    rl_end -= bytes;
    rl_redisplay();
    return 0;
}

/**
 * 光标前移一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8BackwardChar(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point <= 0) {
        rl_ding();
        return 0;
    }
    rl_point = utf8Prev(rl_point);
    rl_redisplay();
    return 0;
}

/**
 * 光标后移一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8ForwardChar(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point >= rl_end) {
        rl_ding();
        return 0;
    }
    rl_point = utf8Next(rl_point);
    rl_redisplay();
    return 0;
}

/**
 * 删除光标处一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8DeleteChar(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point >= rl_end) {
        rl_ding();
        return 0;
    }
    const int end = utf8Next(rl_point);
    const int bytes = end - rl_point;
    std::memmove(rl_line_buffer + rl_point, rl_line_buffer + end,
                 static_cast<size_t>(rl_end - end + 1));
    rl_end -= bytes;
    rl_redisplay();
    return 0;
}

/**
 * 绑定UTF-8感知的行编辑按键。
 */
void bindUtf8Editing() {
    rl_bind_key('\177', utf8Rubout);
    rl_bind_key('\b', utf8Rubout);
    rl_bind_keyseq("\\e[D", utf8BackwardChar);
    rl_bind_keyseq("\\e[C", utf8ForwardChar);
    rl_bind_keyseq("\\e[3~", utf8DeleteChar);
}

bool isExit(const std::string& line) {
    return line == "/exit" || line == "/quit" || line == "exit" || line == "quit";
}

/**
 * 打印交互帮助。
 */
void printHelp() {
    std::printf("命令：\n");
    std::printf("  /help    显示帮助\n");
    std::printf("  /reset   清空对话上下文\n");
    std::printf("  /exit    退出\n");
    std::printf("直接输入文本开始对话。文本提示会自动加入BOS。\n");
    std::printf("缓存命中率为显存专家/attention/张量/output/Engram缓存的本轮增量。\n");
}

}  // namespace

int main(int argc, char** argv) {
    setlocale(LC_ALL, "");
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <first-shard> <engram|->\n", argv[0]);
        return 1;
    }

    gguf::Model model;
    model.add_shards(argv[1]);
    {
        size_t hostMb = 10240;
        if (const char* env = std::getenv("DSV41_HOST_MB")) {
            hostMb = static_cast<size_t>(std::strtoull(env, nullptr, 10));
        }
        model.enable_host_attn_cache(hostMb * 1024ull * 1024ull);
    }
    gguf::File engram;
    gguf::File* engramPtr = nullptr;
    if (std::string(argv[2]) != "-") {
        engram.open(argv[2]);
        engramPtr = &engram;
    }
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    dsv41::Tokenizer tokenizer;
    if (!tokenizer.load(*model.files[0])) {
        std::fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }
    const std::vector<std::pair<int, std::string>> specialTokens = {
        {0, "<｜begin▁of▁sentence｜>"},
        {kUserToken, "<｜User｜>"},
        {kAssistantToken, "<｜Assistant｜>"},
        {kSystemToken, "<｜System｜>"},
        {kThinkToken, "<think>"},
        {kNoThinkToken, "</think>"},
    };
    for (const auto& item : specialTokens) {
        if (tokenizer.token_text(item.first) != item.second) {
            std::fprintf(stderr, "特殊token不一致: id=%d text=%s\n",
                         item.first, tokenizer.token_text(item.first).c_str());
            return 1;
        }
    }

    std::unique_ptr<dsv41::GpuExpertCache> gpuCache;
    std::unique_ptr<dsv41::GpuTensorCache> tensorCache;
    std::unique_ptr<dsv41::GpuTensorCache> attnCache;
    std::unique_ptr<dsv41::GpuTensorCache> outputCache;
    std::unique_ptr<dsv41::GpuTensorCache> engramCache;
    if (std::getenv("DSV41_CPU") == nullptr) {
        size_t mb = 4736;
        if (const char* value = std::getenv("DSV41_GPU_MB")) {
            mb = static_cast<size_t>(std::atoi(value));
        }
        gpuCache = std::make_unique<dsv41::GpuExpertCache>(mb * 1024ULL * 1024ULL);
        dsv41::set_expert_cache(gpuCache.get());
        size_t tensorMb = 1728;
        if (const char* value = std::getenv("DSV41_TENSOR_MB")) {
            tensorMb = static_cast<size_t>(std::atoi(value));
        }
        tensorCache = std::make_unique<dsv41::GpuTensorCache>(tensorMb * 1024ULL * 1024ULL);
        dsv41::set_tensor_cache(tensorCache.get());
        size_t attnMb = 4224;
        if (const char* value = std::getenv("DSV41_ATTN_MB")) {
            attnMb = static_cast<size_t>(std::atoi(value));
        }
        if (attnMb > 0) {
            attnCache = std::make_unique<dsv41::GpuTensorCache>(attnMb * 1024ULL * 1024ULL);
            dsv41::set_attention_tensor_cache(attnCache.get());
        }
        size_t outputMb = 640;
        if (const char* value = std::getenv("DSV41_OUTPUT_MB")) {
            outputMb = static_cast<size_t>(std::atoi(value));
        }
        if (outputMb > 0) {
            outputCache = std::make_unique<dsv41::GpuTensorCache>(outputMb * 1024ULL * 1024ULL);
            dsv41::set_output_tensor_cache(outputCache.get());
        }
        size_t engramMb = 256;
        if (const char* value = std::getenv("DSV41_ENGRAM_MB")) {
            engramMb = static_cast<size_t>(std::atoi(value));
        }
        if (engramMb > 0) {
            engramCache = std::make_unique<dsv41::GpuTensorCache>(engramMb * 1024ULL * 1024ULL);
            gEngramCache = engramCache.get();
            dsv41::set_engram_gpu_linear(engramGpuLinear);
        }
    }

    int maxNew = 64;
    if (const char* value = std::getenv("DSV41_CHAT_MAX")) {
        maxNew = std::atoi(value);
    }
    if (maxNew < 1) {
        maxNew = 1;
    }
    float chatTemperature = 0.0f;
    if (const char* value = std::getenv("DSV41_CHAT_TEMP")) {
        chatTemperature = static_cast<float>(std::atof(value));
    }
    float chatTopP = 1.0f;
    if (const char* value = std::getenv("DSV41_CHAT_TOP_P")) {
        chatTopP = static_cast<float>(std::atof(value));
    }
    std::mt19937 rng(0x5eed1234u);
    int maxContext = 4096;
    if (const char* value = std::getenv("DSV41_CHAT_CTX")) {
        maxContext = std::atoi(value);
        if (maxContext < 256) {
            maxContext = 256;
        }
    }

    dsv41::ForwardState state;
    std::vector<int> history;
    int pos = 0;

    std::printf("DeepSeek-V4.1-Flash-1017终端对话\n");
    std::printf("模型：%s\n", argv[1]);
    std::printf("上下文上限：%d tokens；单轮最大生成：%d tokens；temperature=%.2f top_p=%.2f\n",
                maxContext, maxNew, chatTemperature, chatTopP);
    printHelp();
    std::printf("\n");

    bindUtf8Editing();
    std::string line;
    while (true) {
        char* input = readline("用户> ");
        if (input == nullptr) {
            break;
        }
        line = input;
        std::free(input);
        if (!line.empty()) {
            add_history(line.c_str());
        }
        const size_t begin = line.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) {
            continue;
        }
        const size_t inputEnd = line.find_last_not_of(" \t\r\n");
        line = line.substr(begin, inputEnd - begin + 1);

        if (isExit(line)) {
            break;
        }
        if (line == "/help") {
            printHelp();
            continue;
        }
        if (line == "/reset") {
            state = dsv41::ForwardState();
            history.clear();
            pos = 0;
            std::printf("上下文已清空。\n\n");
            continue;
        }

        const bool thinking = std::getenv("DSV41_CHAT_THINK") != nullptr;
        const bool plainPrompt = std::getenv("DSV41_CHAT_PLAIN") != nullptr;
        const bool instructionPrompt = std::getenv("DSV41_CHAT_INSTRUCTION") != nullptr;
        std::vector<int> prompt;
        if (instructionPrompt) {
            std::string text = "### Instruction:\n" + line + "\n\n### Response:\n";
            prompt = tokenizer.encode(text);
            if (history.empty()) {
                prompt.insert(prompt.begin(), 0);
            }
        } else if (plainPrompt) {
            const char* envSystem = std::getenv("DSV41_CHAT_SYSTEM");
            const std::string systemPrompt = envSystem != nullptr ? envSystem : "";
            std::string text;
            if (history.empty() && !systemPrompt.empty()) {
                text = "System: " + systemPrompt + "\n";
            }
            text += "User: " + line + "\nAssistant:";
            prompt = tokenizer.encode(text);
            if (history.empty()) {
                prompt.insert(prompt.begin(), 0);
            }
        } else {
            if (history.empty()) {
                const char* envSystem = std::getenv("DSV41_CHAT_SYSTEM");
                std::string systemPrompt = envSystem != nullptr ? envSystem : "";
                if (thinking) {
                    int effort = 75;
                    if (const char* envEffort = std::getenv("DSV41_CHAT_EFFORT")) {
                        effort = std::atoi(envEffort);
                    }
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
                    systemPrompt = std::string(prefix) + systemPrompt;
                }
                if (!systemPrompt.empty()) {
                    prompt.push_back(kSystemToken);
                    const std::vector<int> systemTokens = tokenizer.encode(systemPrompt);
                    prompt.insert(prompt.end(), systemTokens.begin(), systemTokens.end());
                }
            }
            prompt.push_back(kUserToken);
            const std::vector<int> userTokens = tokenizer.encode(line);
            prompt.insert(prompt.end(), userTokens.begin(), userTokens.end());
            prompt.push_back(kAssistantToken);
            if (std::getenv("DSV41_CHAT_NOTAG") == nullptr) {
                prompt.push_back(thinking ? kThinkToken : kNoThinkToken);
            }
            if (history.empty()) {
                prompt.insert(prompt.begin(), 0);   // 首轮以BOS起始
            }
        }
        if (const char* primer = std::getenv("DSV41_CHAT_PRIMER")) {
            if (primer[0] != '\0') {
                const std::vector<int> primerTokens = tokenizer.encode(primer);
                prompt.insert(prompt.end(), primerTokens.begin(), primerTokens.end());
            }
        }
        if (prompt.empty()) {
            std::printf("输入无法编码。\n\n");
            continue;
        }
        if (pos + static_cast<int>(prompt.size()) >= maxContext) {
            std::printf("上下文已满，请使用/reset清空。\n\n");
            continue;
        }

        const CacheSnapshot before = snapshot(gpuCache.get(), tensorCache.get(),
                                              attnCache.get(), outputCache.get(),
                                              engramCache.get());
        const uint64_t turnReadBefore = gguf::read_bytes();
        const double turnReadSecondsBefore = gguf::read_seconds();
        const auto turnStart = std::chrono::steady_clock::now();
        Progress progress;
        progress.start();

        int next = 0;
        float nextLogit = 0.0f;
        std::vector<float> lastLogits;
        bool failed = false;
        for (int token : prompt) {
            std::vector<float> logits;
            if (!dsv41::forward_step(model, engramPtr, config, token, history, 40, pos,
                                     state, logits)) {
                std::printf("前向失败：pos=%d\n", pos);
                failed = true;
                break;
            }
            lastLogits = logits;
            history.push_back(token);
            ++pos;
        }
        if (failed) {
            progress.stop();
            continue;
        }
        bool hasContent = false;
        next = sample_without_eos(lastLogits, chatTemperature, chatTopP, rng);
        nextLogit = lastLogits.empty() ? 0.0f : lastLogits[static_cast<size_t>(next)];
        const auto prefillEnd = std::chrono::steady_clock::now();
        if (std::getenv("DSV41_CHAT_DEBUG") != nullptr) {
            std::vector<int> order(lastLogits.size());
            for (size_t i = 0; i < order.size(); ++i) {
                order[i] = static_cast<int>(i);
            }
            std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                              [&](int a, int b) { return lastLogits[a] > lastLogits[b]; });
            std::fprintf(stderr, "prompt ids:");
            for (int id : prompt) {
                std::fprintf(stderr, " %d", id);
            }
            std::fprintf(stderr, "\nnext=%d(%s) logit=%.4f\ntop5:", next,
                         tokenizer.decode({next}).c_str(), nextLogit);
            for (int i = 0; i < 5; ++i) {
                const int id = order[i];
                std::fprintf(stderr, " %d(%s)=%.4f", id,
                             tokenizer.decode({id}).c_str(), lastLogits[id]);
            }
            std::fprintf(stderr, "\n");
        }

        std::vector<int> output;
        auto lastTokenTime = prefillEnd;
        while (static_cast<int>(output.size()) < maxNew && pos < maxContext) {
            if (next == 1) {
                if (hasContent) {
                    break;
                }
                next = sample_without_eos(lastLogits, chatTemperature, chatTopP, rng);
            }
            output.push_back(next);
            const std::string piece = tokenizer.decode({next});
            for (unsigned char ch : piece) {
                if (!std::isspace(ch)) {
                    hasContent = true;
                    break;
                }
            }
            lastTokenTime = std::chrono::steady_clock::now();
            if (pos + 1 >= maxContext) {
                break;
            }
            std::vector<float> logits;
            if (!dsv41::forward_step(model, engramPtr, config, next, history, 40, pos,
                                     state, logits)) {
                std::printf("前向失败：pos=%d\n", pos);
                failed = true;
                break;
            }
            history.push_back(next);
            ++pos;
            next = hasContent ? sample_token(logits, chatTemperature, chatTopP, rng)
                              : sample_without_eos(logits, chatTemperature, chatTopP, rng);
            nextLogit = logits.empty() ? 0.0f : logits[static_cast<size_t>(next)];
        }
        if (!failed && pos < maxContext) {
            std::vector<float> logits;
            if (!dsv41::forward_step(model, engramPtr, config, 1, history, 40, pos, state,
                                     logits)) {
                failed = true;
            } else {
                history.push_back(1);
                ++pos;
            }
        }
        const auto turnEnd = std::chrono::steady_clock::now();
        progress.stop();
        if (failed) {
            continue;
        }

        const double totalSeconds = std::chrono::duration<double>(turnEnd - turnStart).count();
        const double prefillSeconds = std::chrono::duration<double>(prefillEnd - turnStart).count();
        const double decodeSeconds = std::chrono::duration<double>(lastTokenTime - prefillEnd).count();
        const CacheSnapshot after = snapshot(gpuCache.get(), tensorCache.get(),
                                             attnCache.get(), outputCache.get(),
                                             engramCache.get());

        std::printf("助手> %s\n", tokenizer.decode(output).c_str());
        std::printf("\n");
        printStats(totalSeconds, prefillSeconds, decodeSeconds,
                   static_cast<int>(prompt.size()), static_cast<int>(output.size()),
                   pos, maxContext, delta(before, after),
                   gguf::read_bytes() - turnReadBefore,
                   gguf::read_seconds() - turnReadSecondsBefore);
        if (static_cast<int>(output.size()) >= maxNew) {
            std::printf("（达到单轮生成长度上限）\n\n");
        }
        std::printf("\n");
    }

    dsv41::set_expert_cache(nullptr);
    dsv41::set_tensor_cache(nullptr);
    dsv41::set_attention_tensor_cache(nullptr);
    dsv41::set_output_tensor_cache(nullptr);
    dsv41::set_engram_gpu_linear(nullptr);
    gEngramCache = nullptr;
    if (std::getenv("DSV41_IO_TOP") != nullptr) {
        gguf::dump_read_stats(20);
    }
    return 0;
}
