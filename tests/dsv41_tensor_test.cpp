/**
 * V4.1张量索引测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/tensors.h"
#include "core/gguf.h"

#include <cassert>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] :
        "/media/zws/339A47C7422DA7261/model/deepseek v4.1 flash 1017";
    const std::string first = dir + "/DeepSeek-V4.1-Flash-1017-Uncensored-2.67bpw-IQ1_M-00001-of-00006.gguf";
    const std::string engramPath = dir + "/DeepSeek-V4.1-Flash-1017-Uncensored-2.67bpw-IQ1_M-00003-of-00006.gguf";
    gguf::Model model;
    model.add_shards(first);
    gguf::File engram;
    engram.open(engramPath);
    gguf::File firstFile;
    firstFile.open(first);
    const dsv41::Config config = dsv41::load_config(firstFile);
    const dsv41::TensorMap tensors = dsv41::load_tensors(model, &engram, config);
    dsv41::print_tensors(tensors);
    assert(tensors.layers.size() == 40);
    assert(tensors.layers[0].wqA != nullptr);
    assert(tensors.layers[2].attnCompKv != nullptr);
    assert(tensors.layers[1].engramWkv != nullptr);
    assert(tensors.layers[39].ffnDownExps != nullptr);
    std::cout << "dsv41 tensors ok\n";
    return 0;
}
