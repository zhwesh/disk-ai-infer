/**
 * IQ2_XXS、IQ2_S、IQ4_NL反量化与GEMV验证。
 */
#include "core/gguf.h"
#include "ops/iq_quant.h"

#include "ggml-quants.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* kDefaultDir =
    "/media/zws/339A47C7422DA7261/model/deepseek v4.1 flash 1017";

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(a[i] - b[i]));
    }
    return diff;
}

void test_dequant(const gguf::TensorInfo& tensor, const std::vector<unsigned char>& raw,
                  uint32_t type, int64_t count) {
    std::vector<float> ours(static_cast<size_t>(count));
    std::vector<float> ref(static_cast<size_t>(count));
    iq::dequantize_cpu(type, raw.data(), ours.data(), count);
    if (type == 16) {
        dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(raw.data()), ref.data(), count);
    } else if (type == 17) {
        dequantize_row_iq2_xs(reinterpret_cast<const block_iq2_xs*>(raw.data()), ref.data(), count);
    } else if (type == 18) {
        dequantize_row_iq3_xxs(reinterpret_cast<const block_iq3_xxs*>(raw.data()), ref.data(), count);
    } else if (type == 22) {
        dequantize_row_iq2_s(reinterpret_cast<const block_iq2_s*>(raw.data()), ref.data(), count);
    } else if (type == 20) {
        dequantize_row_iq4_nl(reinterpret_cast<const block_iq4_nl*>(raw.data()), ref.data(), count);
    } else if (type == 8) {
        dequantize_row_q8_0(reinterpret_cast<const block_q8_0*>(raw.data()), ref.data(), count);
    } else if (type == 13) {
        dequantize_row_q5_K(reinterpret_cast<const block_q5_K*>(raw.data()), ref.data(), count);
    } else if (type == 14) {
        dequantize_row_q6_K(reinterpret_cast<const block_q6_K*>(raw.data()), ref.data(), count);
    } else if (type == 19) {
        dequantize_row_iq1_s(reinterpret_cast<const block_iq1_s*>(raw.data()), ref.data(), count);
    } else {
        throw std::runtime_error("bad test type");
    }
    const float diff = max_diff(ours, ref);
    std::cout << tensor.name << " dequant type=" << gguf::type_name(type)
              << " max_diff=" << diff << "\n";
    assert(diff < 1e-6f);
}

void test_gemv(const gguf::TensorInfo& tensor, const std::vector<unsigned char>& raw,
               uint32_t type, int cols) {
    const int rows = 1;
    const size_t bytes = iq::row_bytes(type, cols);
    assert(bytes <= raw.size());
    std::vector<float> x(static_cast<size_t>(cols));
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x) {
        v = dist(rng);
    }
    std::vector<float> ref(static_cast<size_t>(cols));
    iq::dequantize_cpu(type, raw.data(), ref.data(), cols);
    float expect = 0.0f;
    for (int i = 0; i < cols; ++i) {
        expect += ref[i] * x[i];
    }

    unsigned char* devW = nullptr;
    float* devX = nullptr;
    float* devY = nullptr;
    cudaMalloc(&devW, bytes);
    cudaMalloc(&devX, static_cast<size_t>(cols) * sizeof(float));
    cudaMalloc(&devY, sizeof(float));
    cudaMemcpy(devW, raw.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(devX, x.data(), static_cast<size_t>(cols) * sizeof(float), cudaMemcpyHostToDevice);
    iq::gemv(type, devW, devX, devY, rows, cols, nullptr);
    float got = 0.0f;
    cudaMemcpy(&got, devY, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(devW);
    cudaFree(devX);
    cudaFree(devY);
    const float diff = std::fabs(got - expect);
    std::cout << tensor.name << " gemv type=" << gguf::type_name(type)
              << " got=" << got << " expect=" << expect << " diff=" << diff << "\n";
    assert(diff < 1e-3f);
}

void test_gemm(const gguf::TensorInfo& tensor, const std::vector<unsigned char>& raw,
               uint32_t type, int cols) {
    const int rows = 1;
    const int batch = 3;
    const size_t bytes = iq::row_bytes(type, cols);
    assert(bytes <= raw.size());
    std::vector<float> x(static_cast<size_t>(batch) * cols);
    std::mt19937 rng(5678);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x) {
        v = dist(rng);
    }
    std::vector<float> ref(static_cast<size_t>(cols));
    iq::dequantize_cpu(type, raw.data(), ref.data(), cols);
    std::vector<float> expect(static_cast<size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        float acc = 0.0f;
        for (int i = 0; i < cols; ++i) {
            acc += ref[i] * x[static_cast<size_t>(b) * cols + i];
        }
        expect[b] = acc;
    }

    unsigned char* devW = nullptr;
    float* devX = nullptr;
    float* devY = nullptr;
    cudaMalloc(&devW, bytes);
    cudaMalloc(&devX, x.size() * sizeof(float));
    cudaMalloc(&devY, static_cast<size_t>(batch) * sizeof(float));
    cudaMemcpy(devW, raw.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(devX, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    iq::gemm(type, devW, devX, devY, rows, cols, batch, nullptr);
    std::vector<float> got(static_cast<size_t>(batch));
    cudaMemcpy(got.data(), devY, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(devW);
    cudaFree(devX);
    cudaFree(devY);
    float diff = 0.0f;
    for (int b = 0; b < batch; ++b) {
        diff = std::max(diff, std::fabs(got[b] - expect[b]));
    }
    std::cout << tensor.name << " gemm type=" << gguf::type_name(type)
              << " batch=" << batch << " diff=" << diff << "\n";
    assert(diff < 1e-3f);
}

}  // namespace

void test_synthetic_quant() {
    std::mt19937 rng(1234);
    std::vector<unsigned char> raw5(176 * 2);
    for (auto& v : raw5) {
        v = static_cast<unsigned char>(rng() & 0xff);
    }
    raw5[0] = 0x00; raw5[1] = 0x3c;   // d = 1
    raw5[2] = 0x00; raw5[3] = 0x3c;   // dmin = 1
    std::vector<float> ours5(512);
    std::vector<float> ref5(512);
    iq::dequantize_cpu(13, raw5.data(), ours5.data(), 512);
    dequantize_row_q5_K(reinterpret_cast<const block_q5_K*>(raw5.data()), ref5.data(), 512);
    const float diff5 = max_diff(ours5, ref5);
    std::cout << "Q5_K synthetic max_diff=" << diff5 << "\n";
    assert(diff5 < 1e-6f);

    std::vector<unsigned char> raw8(34 * 2);
    for (auto& v : raw8) {
        v = static_cast<unsigned char>(rng() & 0xff);
    }
    raw8[0] = 0x00; raw8[1] = 0x3c;   // d = 1
    std::vector<float> ours8(64);
    std::vector<float> ref8(64);
    iq::dequantize_cpu(8, raw8.data(), ours8.data(), 64);
    dequantize_row_q8_0(reinterpret_cast<const block_q8_0*>(raw8.data()), ref8.data(), 64);
    const float diff8 = max_diff(ours8, ref8);
    std::cout << "Q8_0 synthetic max_diff=" << diff8 << "\n";
    assert(diff8 < 1e-6f);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--synthetic") {
        test_synthetic_quant();
        std::cout << "iq synthetic test ok\n";
        return 0;
    }
    const std::string dir = argc > 1 ? argv[1] : kDefaultDir;
    const std::string model1 = dir + "/DeepSeek-V4.1-Flash-1017-Uncensored-2.67bpw-IQ1_M-00001-of-00006.gguf";
    gguf::Model model;
    const int shards = model.add_shards(model1);
    std::cout << "shards=" << shards << " tensors=" << model.tensors.size() << "\n";
    assert(shards == 6);

    const uint32_t types[] = {8, 13, 14, 16, 17, 18, 19, 20, 22};
    int tested = 0;
    for (uint32_t type : types) {
        const gguf::TensorInfo* tensor = nullptr;
        for (const gguf::TensorInfo* item : model.tensors) {
            if (item->type == type) {
                tensor = item;
                break;
            }
        }
        if (tensor == nullptr) {
            std::cout << gguf::type_name(type) << " absent\n";
            continue;
        }
        const int cols = static_cast<int>(tensor->dims[0]);
        const size_t bytes = iq::row_bytes(type, cols);
        std::vector<unsigned char> raw(bytes);
        model.read_tensor(*tensor, raw.data(), raw.size());
        std::cout << "check " << tensor->name << " type=" << gguf::type_name(type)
                  << " cols=" << cols << "\n";
        test_dequant(*tensor, raw, type, cols);
        test_gemv(*tensor, raw, type, cols);
        test_gemm(*tensor, raw, type, cols);
        ++tested;
    }
    assert(tested >= 5);
    std::cout << "iq test ok\n";
    return 0;
}
