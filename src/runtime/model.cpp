/**
 * 推理运行时模型注册表实现。
 */
#include "runtime/model.h"

#include "core/gguf.h"

#include <cstdio>
#include <map>

namespace infer {
namespace {

/**
 * 返回架构注册表。
 * @returns 注册表引用
 */
std::map<std::string, ModelFactory>& registry() {
    static std::map<std::string, ModelFactory> table;
    return table;
}

}  // namespace

bool ModelRegistry::registerArch(const std::string& arch, ModelFactory factory) {
    if (arch.empty() || !factory) {
        return false;
    }
    registry()[arch] = std::move(factory);
    return true;
}

std::string ModelRegistry::detectArch(const std::string& firstShard) {
    try {
        gguf::File file;
        file.open(firstShard);
        return file.get_string("general.architecture", "");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "读取模型架构失败: %s\n", error.what());
        return std::string();
    }
}

std::unique_ptr<IModel> ModelRegistry::create(const ModelOptions& options) {
    const std::string arch = detectArch(options.firstShard);
    if (arch.empty()) {
        return nullptr;
    }
    const auto it = registry().find(arch);
    if (it == registry().end()) {
        std::fprintf(stderr, "未注册的模型架构: %s\n", arch.c_str());
        return nullptr;
    }
    return it->second(options);
}

}  // namespace infer
