/**
 * V4.1单查询头注意力CUDA接口。
 */
#ifndef DSV41_ATTN_H
#define DSV41_ATTN_H

#include <cuda_runtime.h>

namespace dsv41 {

void attention_launch(const float* q, const float* keys, int nRaw,
                      const float* comp, int nComp, const float* sinks,
                      int heads, int headDim, float* out, cudaStream_t stream);

}  // namespace dsv41

#endif
