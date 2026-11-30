/**
 * V4.1配置读取测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "core/gguf.h"

#include <cassert>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] :
        "/media/zws/339A47C7422DA7261/model/deepseek v4.1 flash 1017/"
        "DeepSeek-V4.1-Flash-1017-Uncensored-2.67bpw-IQ1_M-00001-of-00006.gguf";
    gguf::File file;
    file.open(path);
    const dsv41::Config config = dsv41::load_config(file);
    dsv41::print_config(config);
    assert(config.nLayer == 40);
    assert(config.nEmbd == 5120);
    assert(config.nHead == 64);
    assert(config.nHeadKv == 1);
    assert(config.headDim == 512);
    assert(config.qLora == 1280);
    assert(config.oLora == 1024);
    assert(config.oGroups == 8);
    assert(config.hcMult == 4);
    assert(config.hcDim == 20480);
    assert(config.hcMixDim == 24);
    assert(config.nExpert == 384);
    assert(config.nExpertUsed == 6);
    assert(config.nExpertShared == 1);
    assert(config.nFfExp == 2304);
    assert(config.idxHead == 32);
    assert(config.idxDim == 128);
    assert(config.idxTopK == 512);
    assert(config.engramHeads == 8);
    assert(config.engramDim == 256);
    assert(config.engramNgram == 4);
    assert(config.kvSource.size() == 4);
    assert(config.indexSource.size() == 8);
    assert(config.compressRatios.size() == 40);
    std::cout << "dsv41 config ok\n";
    return 0;
}
