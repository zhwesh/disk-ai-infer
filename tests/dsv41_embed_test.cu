/**
 * V4.1 token嵌入查表验证。
 */
#include "models/deepseek v4.1 flash/embed.h"
#include "core/gguf.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

void put_u32(std::ofstream& out, uint32_t value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void put_u64(std::ofstream& out, uint64_t value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void put_str(std::ofstream& out, const std::string& value) {
    put_u64(out, value.size());
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
}

void write_test_gguf(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    assert(out);
    put_u32(out, 0x46554747u);   // GGUF
    put_u32(out, 3);             // version
    put_u64(out, 1);             // tensor count
    put_u64(out, 0);             // metadata count
    put_str(out, "token_embd.weight");
    put_u32(out, 2);             // n_dims
    put_u64(out, 4);             // cols
    put_u64(out, 3);             // rows
    put_u32(out, 0);             // F32
    put_u64(out, 0);             // offset
    const std::streamoff pos = out.tellp();
    const std::streamoff aligned = (pos + 31) & ~std::streamoff(31);
    for (std::streamoff i = pos; i < aligned; ++i) {
        out.put('\0');
    }
    for (int i = 0; i < 12; ++i) {
        const float value = static_cast<float>(i);
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        gguf::Model model;
        model.add_shards(argv[1]);
        std::vector<float> out;
        const int token = argc > 2 ? std::atoi(argv[2]) : 13;
        assert(dsv41::load_token_embedding(model, token, out));
        assert(out.size() == 5120);
        double sum = 0.0;
        for (float value : out) {
            sum += static_cast<double>(value) * value;
        }
        std::printf("dsv41 real embedding ok: token=%d dim=%zu norm=%.6f\n", token, out.size(), std::sqrt(sum));
        return 0;
    }
    const std::string path = "/tmp/dsv41_embed_test.gguf";
    write_test_gguf(path);
    gguf::File file;
    file.open(path);
    gguf::Model model;
    model.add_file(path);
    std::vector<float> out;
    assert(dsv41::load_token_embedding(model, 1, out));
    assert(out.size() == 4);
    for (int i = 0; i < 4; ++i) {
        assert(std::fabs(out[static_cast<size_t>(i)] - static_cast<float>(4 + i)) < 1e-6f);
    }
    std::remove(path.c_str());
    std::printf("dsv41 embed test ok\n");
    return 0;
}
