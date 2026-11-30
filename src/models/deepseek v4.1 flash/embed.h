/**
 * V4.1 token嵌入查表。
 */
#pragma once

#include "core/gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

/**
 * 读取单个token的嵌入向量。
 * @param model GGUF模型
 * @param token token编号
 * @param out 输出向量，长度为hidden
 * @returns 成功时返回true
 */
bool load_token_embedding(const gguf::Model& model, int token, std::vector<float>& out);

}  // namespace dsv41
