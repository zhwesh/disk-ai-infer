/**
 * Q6_K与IQ1_S算子验证。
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

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(a[i] - b[i]));
    }
    return diff;
}

void dequant_ref(uint32_t type, const void* src, float* dst, int64_t count) {
    if (type == 14) {
        dequantize_row_q6_K(static_cast<const block_q6_K*>(src), dst, count);
    } else if (type == 19) {
        dequantize_row_iq1_s(static_cast<const block_iq1_s*>(src), dst, count);
    } else if (type == 16) {
        dequantize_row_iq2_xxs(static_cast<const block_iq2_xxs*>(src), dst, count);
    } else if (type == 17) {
        dequantize_row_iq2_xs(static_cast<const block_iq2_xs*>(src), dst, count);
    } else if (type == 18) {
        dequantize_row_iq3_xxs(static_cast<const block_iq3_xxs*>(src), dst, count);
    } else if (type == 22) {
        dequantize_row_iq2_s(static_cast<const block_iq2_s*>(src), dst, count);
    } else if (type == 21) {
        dequantize_row_iq3_s(static_cast<const block_iq3_s*>(src), dst, count);
    } else if (type == 39) {
        dequantize_row_mxfp4(static_cast<const block_mxfp4*>(src), dst, count);
    } else {
        throw std::runtime_error("bad dequant type");
    }
}

void test_dequant(const gguf::TensorInfo& tensor, const std::vector<unsigned char>& raw,
                  uint32_t type, int64_t count) {
    std::vector<float> ours(static_cast<size_t>(count));
    std::vector<float> ref(static_cast<size_t>(count));
    iq::dequantize_cpu(type, raw.data(), ours.data(), count);
    dequant_ref(type, raw.data(), ref.data(), count);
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
    const float tolerance = 1e-3f * std::max(1.0f, std::fabs(expect));
    assert(diff < tolerance);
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
    const float tolerance = 1e-3f * std::max(1.0f, std::fabs(expect[0]));
    assert(diff < tolerance);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--synthetic") {
        std::mt19937 rng(2026);
        gguf::TensorInfo q6;
        q6.name = "synthetic_q6";
        std::vector<unsigned char> raw14(210 * 2);
        for (auto& v : raw14) {
            v = static_cast<unsigned char>(rng() & 0xff);
        }
        reinterpret_cast<iq::BlockQ6K*>(raw14.data())->d = 0x3c00;
        test_dequant(q6, raw14, 14, 256 * 2);
        test_gemv(q6, raw14, 14, 256 * 2);
        test_gemm(q6, raw14, 14, 256 * 2);

        gguf::TensorInfo iq1;
        iq1.name = "synthetic_iq1s";
        std::vector<unsigned char> raw19(50 * 2);
        for (auto& v : raw19) {
            v = static_cast<unsigned char>(rng() & 0xff);
        }
        reinterpret_cast<iq::BlockIQ1S*>(raw19.data())->d = 0x3c00;
        test_dequant(iq1, raw19, 19, 256 * 2);
        test_gemv(iq1, raw19, 19, 256 * 2);
        test_gemm(iq1, raw19, 19, 256 * 2);
        std::cout << "iq new synthetic test ok\n";
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--file") {
        gguf::File file;
        file.open(argv[2]);
        const uint32_t wanted[8] = {14, 16, 17, 18, 19, 21, 22, 39};
        const int counts[8] = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 256};
        for (int k = 0; k < 8; ++k) {
            const uint32_t type = wanted[k];
            const gguf::TensorInfo* found = nullptr;
            for (const auto& t : file.tensors) {
                if (t.type == type && t.dims.size() >= 2 && t.dims[0] >= counts[k]) {
                    found = &t;
                    break;
                }
            }
            if (found == nullptr) {
                std::cout << "type " << type << " not found in shard\n";
                continue;
            }
            const size_t bytes = iq::block_bytes(type) * (counts[k] / iq::block_size(type));
            std::vector<unsigned char> raw(bytes);
            file.read_tensor(*found, raw.data(), bytes);
            test_dequant(*found, raw, type, counts[k]);
            test_gemv(*found, raw, type, counts[k]);
            test_gemm(*found, raw, type, counts[k]);
        }
        std::cout << "iq new file test ok\n";
        return 0;
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <first-shard>|--synthetic|--file <shard>\n", argv[0]);
        return 2;
    }
    gguf::Model model;
    model.add_shards(argv[1]);

    const gguf::TensorInfo* q6 = model.find("blk.0.attn_q_a.weight");
    assert(q6 != nullptr && q6->type == 14);
    std::vector<unsigned char> raw14(210 * 4);
    model.read_tensor(*q6, raw14.data(), raw14.size());
    test_dequant(*q6, raw14, 14, 256 * 4);
    test_gemv(*q6, raw14, 14, 256 * 4);

    const gguf::TensorInfo* iq1 = model.find("blk.0.ffn_gate_exps.weight");
    assert(iq1 != nullptr && iq1->type == 19);
    std::vector<unsigned char> raw19(50 * 4);
    model.read_tensor(*iq1, raw19.data(), raw19.size());
    test_dequant(*iq1, raw19, 19, 256 * 4);
    test_gemv(*iq1, raw19, 19, 256 * 4);

    std::cout << "iq new test ok\n";
    return 0;
}
