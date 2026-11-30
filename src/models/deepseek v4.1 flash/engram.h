/**
 * V4.1 Engram查表与门控。
 */
#pragma once

#include "models/deepseek v4.1 flash/config.h"
#include "core/gguf.h"

#include <cstdint>
#include <vector>

namespace dsv41 {

using EngramGpuLinear = bool (*)(const gguf::Model&, const std::string&,
                                 const std::vector<float>&, std::vector<float>&);

void set_engram_gpu_linear(EngramGpuLinear fn);

/**
 * 计算指定Engram层的n-gram哈希编号。
 * @param model 主模型
 * @param config V4.1配置
 * @param layer 层号
 * @param token 当前token
 * @param prev 历史token，按时间顺序排列
 * @param ids 输出编号，长度为(ngram-1)*heads
 * @returns 成功时返回true
 */
bool engram_ids(const gguf::Model& model, const Config& config, int layer,
                int token, const std::vector<int>& prev,
                std::vector<int32_t>& ids);

/**
 * 从Engram表读取并反量化编号对应的行。
 * @param engram Engram GGUF文件
 * @param config V4.1配置
 * @param layer 层号
 * @param ids 编号
 * @param rows 输出行数据，每行dim个float
 * @returns 成功时返回true
 */
bool read_engram_rows(const gguf::File& engram, const Config& config, int layer,
                      const std::vector<int32_t>& ids,
                      std::vector<std::vector<float>>& rows);

/**
 * 对4路隐藏状态应用Engram门控。
 * @param model 主模型
 * @param engram Engram GGUF文件
 * @param config V4.1配置
 * @param layer 层号
 * @param token 当前token
 * @param prev 历史token
 * @param streams 输入输出4路隐藏状态
 * @returns 成功时返回true
 */
bool apply_engram(const gguf::Model& model, const gguf::File& engram,
                  const Config& config, int layer, int token,
                  const std::vector<int>& prev,
                  std::vector<std::vector<float>>& streams);

}  // namespace dsv41
