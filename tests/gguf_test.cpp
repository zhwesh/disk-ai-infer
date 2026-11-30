/**
 * GGUF解析与张量索引测试。
 */
#include "core/gguf.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

const char* kDefaultDir =
    "/media/zws/339A47C7422DA7261/model/deepseek v4.1 flash 1017";

void dump_tensor(const gguf::Model& model, const std::string& name) {
    const gguf::TensorInfo* tensor = model.find(name);
    assert(tensor != nullptr);
    std::cout << "tensor " << tensor->name << " type=" << gguf::type_name(tensor->type)
              << " dims=";
    for (size_t i = 0; i < tensor->dims.size(); ++i) {
        std::cout << (i == 0 ? "" : "x") << tensor->dims[i];
    }
    std::cout << " bytes=" << tensor->bytes << "\n";
    std::vector<unsigned char> head(64);
    model.read_tensor(*tensor, head.data(), head.size());
    std::cout << "  head:";
    for (size_t i = 0; i < 16; ++i) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), " %02x", head[i]);
        std::cout << buf;
    }
    std::cout << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : kDefaultDir;
    const std::string model1 = dir + "/DeepSeek-V4.1-Flash-1017-Uncensored-2.67bpw-IQ1_M-00001-of-00006.gguf";
    const std::string engramPath = dir + "/DeepSeek-V4.1-Flash-1017-Uncensored-2.67bpw-IQ1_M-00003-of-00006.gguf";
    gguf::File first;
    first.open(model1);
    std::cout << "file=" << first.path << "\n";
    std::cout << "metadata=" << first.nMetadata << " tensors=" << first.nTensors
              << " data_offset=" << first.dataOffset << " bytes=" << first.fileSize << "\n";
    std::cout << "architecture=" << first.get_string("general.architecture") << "\n";
    std::cout << "name=" << first.get_string("general.name") << "\n";
    std::cout << "file_type=" << first.get_uint("general.file_type") << "\n";
    std::cout << "split=" << first.get_uint("split.no") << "/" << first.get_uint("split.count") << "\n";
    assert(first.get_string("general.architecture") == "deepseek41");
    assert(first.get_uint("split.count") == 6);
    const auto tokens = first.get_strings("tokenizer.ggml.tokens");
    const auto merges = first.get_strings("tokenizer.ggml.merges");
    std::cout << "tokenizer tokens=" << tokens.size() << " merges=" << merges.size() << "\n";
    assert(tokens.size() == 129280);
    assert(merges.size() == 127741);

    std::cout << "part1 tensors=" << first.nTensors << "\n";
    assert(first.nTensors == 0);

    gguf::Model model;
    const int shards = model.add_shards(model1);
    std::cout << "model shards=" << shards << " tensors=" << model.tensors.size() << "\n";
    assert(shards == 6);
    assert(model.tensors.size() == 1043);
    dump_tensor(model, "blk.0.ffn_gate_exps.weight");
    dump_tensor(model, "blk.39.ffn_down_exps.weight");

    gguf::File engram;
    engram.open(engramPath);
    std::cout << "engram tensors=" << engram.nTensors
              << " split=" << engram.get_uint("split.no") << "/" << engram.get_uint("split.count")
              << "\n";
    const gguf::TensorInfo* table = engram.find("per_layer_token_embd.weight");
    assert(table != nullptr);
    std::cout << "engram table type=" << gguf::type_name(table->type)
              << " dims=" << table->dims[0] << "x" << table->dims[1]
              << " bytes=" << table->bytes << "\n";
    std::vector<unsigned char> head(64);
    engram.read_tensor(*table, head.data(), head.size());
    std::cout << "gguf test ok\n";
    return 0;
}
