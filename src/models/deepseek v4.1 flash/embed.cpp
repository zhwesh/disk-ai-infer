/**
 * V4.1 token嵌入查表实现。
 */
#include "models/deepseek v4.1 flash/embed.h"

#include "ops/iq_quant.h"

#include <stdexcept>

namespace dsv41 {

bool load_token_embedding(const gguf::Model& model, int token, std::vector<float>& out) {
    const gguf::TensorInfo* tensor = model.find("token_embd.weight");
    if (tensor == nullptr || tensor->dims.size() != 2 || tensor->owner == nullptr) {
        return false;
    }
    const int64_t cols = static_cast<int64_t>(tensor->dims[0]);
    const int64_t rows = static_cast<int64_t>(tensor->dims[1]);
    if (token < 0 || token >= rows || cols <= 0) {
        return false;
    }
    const size_t rowBytes = static_cast<size_t>(tensor->bytes / static_cast<uint64_t>(rows));
    std::vector<unsigned char> raw(rowBytes);
    const uint64_t offset = tensor->owner->dataOffset + tensor->offset +
                            static_cast<uint64_t>(token) * rowBytes;
    tensor->owner->read_at(offset, raw.data(), raw.size());
    out.resize(static_cast<size_t>(cols));
    iq::dequantize_cpu(tensor->type, raw.data(), out.data(), cols);
    return true;
}

}  // namespace dsv41
