/**
 * V4.1单token线性层与归一化。
 */
#pragma once

#include "core/gguf.h"

#include <string>
#include <vector>

namespace dsv41 {

/**
 * 计算y = W*x + b。
 * @param model GGUF模型
 * @param name 张量名称
 * @param x 输入向量
 * @param y 输出向量
 * @returns 成功时返回true
 */
bool linear(const gguf::Model& model, const std::string& name,
            const std::vector<float>& x, std::vector<float>& y);

/**
 * 对向量执行RMSNorm。
 * @param model GGUF模型
 * @param name 归一化权重名称
 * @param x 输入输出向量
 * @param eps 数值稳定项
 * @returns 成功时返回true
 */
bool rmsnorm(const gguf::Model& model, const std::string& name,
             std::vector<float>& x, float eps = 1e-20f);

/**
 * 读取F32向量。
 * @param model GGUF模型
 * @param name 张量名称
 * @param y 输出向量
 * @returns 成功时返回true
 */
bool read_f32(const gguf::Model& model, const std::string& name,
              std::vector<float>& y);

/**
 * 计算分组线性层y[g] = W[g]*x[g]。
 * @param model GGUF模型
 * @param name 张量名称
 * @param x 输入向量
 * @param groups 分组数
 * @param y 输出向量
 * @returns 成功时返回true
 */
bool linear_grouped(const gguf::Model& model, const std::string& name,
                    const std::vector<float>& x, int groups,
                    std::vector<float>& y);

}  // namespace dsv41

namespace dsv41 {

/**
 * 汇总CPU线性层累计耗时与读取字节。
 * @param ms 累计耗时（毫秒）
 * @param mb 累计读取字节（MB）
 */
void cpu_linear_totals(double& ms, double& mb);

}  // namespace dsv41
