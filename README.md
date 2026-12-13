# disk-ai-infer

## 一、项目说明

本项目实现DeepSeek-V4.1-Flash-1017的磁盘—主机内存—显存三级推理框架。模型为8个GGUF分片，合计334.8GB，推理过程保持只读。当前聊天权重为`DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K`。项目已删除旧小模型相关代码、配置、权重与测试，仅保留V4.1路径。

当前实现覆盖GGUF加载、IQ量化算子、V4.1前向、默认GPU显存缓存、端到端文本生成、终端多轮对话与独立Python参考验证。推理入口为`bin/dsv41`，终端对话入口为`bin/dsv41-chat`。

### 快速开始

```bash
./chat.sh
```

脚本检查`bin/dsv41-chat`是否早于`src/`或`scripts/build.sh`；需要时先执行编译，随后启动对话。模型目录可用`DSV41_MODEL_DIR`覆盖，上下文上限用`DSV41_CHAT_CTX`设置。

## 二、当前状态

| 项目 | 内容 |
|---|---|
| 模型 | DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K，40层、384专家、top-6、q_lora1280、o_lora1024、CSA/indexer、PLE、YaRN |
| 权重 | 8个分片、1043个张量，合计334.8GB；Engram表为第3分片（Q5_K），形状256×768022850 |
| 量化类型 | Q8_0、Q6_K、IQ3_XXS、IQ3_S、IQ2_XS、IQ2_XXS、IQ2_S、MXFP4、Q5_K、BF16、F32 |
| 默认计算 | GPU；indexer与部分逐元素在CPU |
| 默认显存缓存 | 专家4736MB、attention4512MB、张量1536MB、output640MB、Engram256MB，合计11680MB（约11.41GB） |
| 生成 | 旧base：France→`Paris.`、Germany→`Berlin. It is`、Japan→` Tokyo. Tokyo`；3.58bpw-Q2_K在Engram关闭、RoPE修正后32 token输出`你好！很高兴认识你！😊\n\n我是 **DeepSeek**，一个由深度求索公司创造的 AI 助手。我支持处理文字和图片`。2026-12-10用`bin/llama-ids`把同一22个token直接输入llama.cpp，pos9–pos21的top-1与本实现逐位相同（pos21为`4374`即`Se`，logit 41.94）。2026-12-12按ggml复刻激活量化与16元素组整数累加后，Engram开启的贪心续写为`你好！很高兴认识你！😊\n\n我是 **DeepSeSeek**`（16 token、18分54秒、首token 7分04秒），生成位置pos9–pos21与llama.cpp argmax全部相同 |
| 终端对话 | `bin/dsv41-chat`、`chat.sh`与`configs/chat.conf`；Readline UTF-8、计时、token、tok/s与缓存统计 |
| 性能 | 旧base 1token 11.0–11.2s；新聊天权重France续写12token 775.911s（修复前）；对齐attention后GPU 12token Engram关12分27秒、首token 5分27秒，Engram开16分29秒、首token 6分42秒；2026-11-27扩大attention显存缓存并关闭内核预读后，12token Engram关10分22秒、首token 3分45秒（缓存86.6%、专家76.7%），I/O读取79.7GB、读写耗时125.3s；默认缓存重排后6token（10提示+6生成）7分56秒、首token4分26秒 |
| 正确性 | 4 token序列C++与独立Python参考一致（argmax 4146/223/314/39，logit最大差2.3e-5）；多块候选20位置对照argmax全同、logit最大差1.4e-5；详见`docs/validation.md`；新聊天权重12 token输出连贯中文 |
| 未完成 | 新聊天权重thinking质量、完整分层运行时、kernel与系统优化 |

## 三、功能

1. GGUF v3解析：文件头、metadata、字符串、数组、张量表、6分片合并、tokenizer与Engram表。
2. 量化算子：Q6_K、IQ1_S、IQ3_S、MXFP4、Q5_K、Q8_0、5类IQ的CPU反量化、CUDA GEMV与批量GEMM；BF16与F32的CPU反量化。
3. V4.1结构：超连接、Sinkhorn、q_lora、sink attention、grouped output_lora、NEOX RoPE、NEOX YaRN、源层压缩行、压缩注意力、indexer top-k、candidate块选择、MoE top-6、共享专家与Engram。
4. 显存缓存：路由专家切片、共享专家完整张量、attention张量、输出层与Engram投影；独立LRU缓存。
5. 文本生成：GPT2字节级BPE、BOS起始、自回归采样、EOS停止。
6. 终端对话：`bin/dsv41-chat`支持多轮上下文、推理计时、token计数、tok/s、缓存命中率与上下文统计。
7. 性能度量：GGUF读取时间与字节数、专家读取/H2D/计算时间、缓存命中/未命中/驱逐与显存占用。

## 四、架构

```text
USB HDD：8个分片（334.8GB，只读）
   │ gguf::File::read_at（O_RDONLY）
   ▼
主机内存：张量读取、反量化、CPU参考路径
   │ cudaMemcpyAsync H2D
   ▼
显存：GpuExpertCache + GpuTensorCache + 输出层 + Engram投影
   │ IQ/Q5_K/Q8_0 GEMV、attention、MoE、Engram
   ▼
logits → argmax → 下一token
```

默认GPU路径覆盖路由专家FFN、共享专家FFN、attention的q_a/q_b/kv/output_b与分组output_a、输出层与Engram投影。indexer、压缩机逐元素与部分权重在CPU。`DSV41_CPU=1`关闭全部显存缓存并回退CPU。

运行层由`infer::ModelRegistry`按GGUF的`general.architecture`选择模型实现：`infer::IModel`提供前向、重置与缓存统计，`infer::ITokenizer`与`infer::IChatTemplate`由模型提供，采样器位于`src/runtime/`。模型差异集中在`src/models/<arch>/`；新增架构需实现上述接口并在模型源文件中注册arch名。

缓存预算：

| 缓存 | 默认容量 | 环境变量 |
|---|---:|---|
| 路由专家 | 4736MB | `DSV41_GPU_MB` |
| attention | 4512MB | `DSV41_ATTN_MB` |
| 共享/输出张量 | 1536MB | `DSV41_TENSOR_MB` |
| output | 640MB | `DSV41_OUTPUT_MB` |
| Engram | 256MB | `DSV41_ENGRAM_MB` |

## 五、目录

```text
disk-ai-infer/
  bin/                      编译产物
  docs/                     设计与优化文档
  python/                   独立Python参考
  scripts/build.sh          编译脚本
  src/
    app/main.cpp            推理入口
    core/gguf.{h,cpp}       GGUF加载
    runtime/                IModel、ITokenizer、IChatTemplate、采样器与模型注册
    models/deepseek v4.1 flash/      V4.1配置、张量、前向、Engram、嵌入、线性、tokenizer、GPU缓存与attention
    ops/iq_quant.{h,cu}     IQ、Q5_K与Q8_0算子
    ops/iq_tables.h         量化码本
  tests/                    算子、模型与参考测试
  tools/dump_tokenizer.cpp  tokenizer导出
```

## 六、构建与运行

```bash
./scripts/build.sh
```

模型路径：

```bash
M="/media/zws/339A47C7422DA726/model/deepseek v4.1 flash 1017"
S="$M/DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K-00001-of-00008.gguf"
E="$M/DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K-00003-of-00008.gguf"
```

生成：

```bash
./bin/dsv41 "$S" "$E" 4 "The capital of France is"
./bin/dsv41 "$S" - 4 "The capital of France is"
```

`bin/dsv41`的CLI为`<first-shard> <engram|-> [tokens] [prompt]`。文本提示自动加BOS；生成遇EOS停止；默认启用GPU缓存。`DSV41_IGNORE_EOS=1`用于长序列流程验证。

终端对话：

```bash
./chat.sh
```

`./chat.sh`不接受命令行参数。模型路径、上下文上限、单轮生成长度、提示模式、采样参数与显存缓存容量由`configs/chat.conf`提供。修改配置后重新运行脚本。脚本检查`bin/dsv41-chat`是否早于`src/`或`scripts/build.sh`，需要时先执行`./scripts/build.sh`。

`bin/dsv41-chat`的CLI为`<first-shard> <engram|->`，由`chat.sh`按配置传入。默认上下文4096、单轮最多2048 token。交互命令为`/help`、`/reset`与`/exit`。行编辑由GNU Readline提供，退格、方向键与删除键按UTF-8码点处理，命令历史仅在当前进程内有效。

推理过程中在终端显示`推理中 xx分xx秒`；每轮结束输出总用时、首token用时、提示token数、生成token数、上下文占用、解码tok/s、总吞吐tok/s、总体缓存命中率与专家缓存命中率。缓存命中率按专家、attention、张量、output与Engram缓存的当轮增量计算。

对话默认使用`special`模式：BOS、`<｜System｜>`、`<｜User｜>`、`<｜Assistant｜>`与`<think>`/`</think>`按GGUF词表ID 0、128799、128803、128804、128821、128822拼接；默认关闭thinking。采样默认`temperature=0.0`（贪心），`top_p=1.0`；该量化档位在`temperature=1.0`下可能选中低概率token。2026-12-03修正RoPE配对方式（相邻元素成对）后，Engram关闭路径32 token输出`你好！很高兴认识你！😊\n\n我是 **DeepSeek**，一个由深度求索公司创造的 AI 助手。我支持处理文字和图片`（32分31秒、首token 7分28秒、缓存91.2%）；Engram开启时贪心续写为`你好！很高兴认识你！😊\n\n我是 **DeepSeSeek**`（`configs/chat.conf`已改为默认开启）。多轮两轮各8 token：第一轮`你好`→`你好！😊 又见面啦`（7分16秒、首token2分35秒、缓存79.1%），第二轮`介绍一下你自己`→`你好呀！😊 很高兴又`（6分59秒、首token2分25秒、缓存100%）；历史由持久KV状态携带，第二轮prompt ids为`128803 70979 36005 128804 128822`。thinking模式38 token提示、12 token输出`用户说：用中文自我介绍，简短，简短，100`（39分42秒、首token29分46秒、缓存87.6%，无NaN）。

验证：

```bash
./bin/gguf-test "$M"
LD_LIBRARY_PATH="/home/zws/program/ai infra/.toolchain/llama.cpp/build/bin" ./bin/iq-test
./bin/dsv41-config-test
./bin/dsv41-tensor-test
./bin/dsv41-tokenizer-test "$S"
./bin/dsv41-step-test "$S"
./bin/dsv41-seq-test "$S" "$E" 40
```

`bin/iq-test`链接llama.cpp的`libggml-base.so`，仅用于参考比对，不参与推理主路径。

## 七、正确性

旧base 40层两token与独立Python参考的对照：

| 路径 | 位置 | argmax C++/Python | logit C++/Python |
|---|---|---|---|
| 无Engram | 0 | 438/438 | 13.448790/13.448803 |
| 无Engram | 1 | 271/271 | 12.990137/12.990145 |
| 有Engram | 0 | 539/539 | 18.996096/18.996120 |
| 有Engram | 1 | 223/223 | 19.861910/19.861908 |

默认GPU四token有Engram：argmax `539/223/271/200`，logit `18.996096/19.861910/18.885078/22.304575`。pos0/1与Python一致，pos2/3的argmax与CPU参考一致。

第0层双token：pos0四路范数`3.083015/3.302830/2.414800/4.545298`，pos1为`3.869629/3.528348/2.657685/5.204424`；与`python/ref_layer0_seq.py`的最大范数差约1.3e-6。

2026-12-04用llama.cpp的`cb_eval`逐层导出attention/FFN张量对照：pos0至layer8余弦0.9993–0.99999，pos1起在压缩行路径上逐层放大并触发MoE专家近邻翻转；q8_0激活与f16 KV cache模拟对logits影响不超过0.006；Engram关闭的20 token对话输出`你好！很高兴认识你！😊\n\n我是 **DeepSeek**，一个由深度求`，Engram开启输出`**DeepSeSe`。2026-12-03修正RoPE配对后4 token序列（13/438/446/271）C++ argmax `12603/940/343/39`、logit `15.775618/18.997580/21.797394/17.878588`，Python参考`15.775593/18.997555/21.797398/17.878592`（最大差2.5e-5）；2026-11-30修正INT32元数据读取并强制触发indexer分支后，10位置对照argmax全同、logit最大差1.4e-5，4 token回归argmax不变、CPU logit `21.445530/21.778913/24.145496/20.067009`；Python参考argmax相同、logit `21.445507/21.778915/24.145512/20.067001`。对话首token logit Engram关30.7279、Engram开30.3621。新聊天权重第0层双token四路范数pos0为`3.339303/3.537133/2.562637/4.697248`，pos1为`3.733159/3.456595/2.653305/5.236941`，与参考最大差不超过5e-7。

130 token长序列流程已运行：130 token、1037.715s、读取134383.3MB；pos128/129/130的token为`77643/94606/94606`。该结果验证长序列流程可运行，不构成数值正确性证据。2026-11-29完成160位置长序列逐token对照：160/160位置argmax一致，logit最大差3.3e-5（pos113）、均值4.5e-6，窗口段pos128–159最大差8e-6。

## 八、性能

默认GPU路径，France提示：

| 生成token数 | 时间 | 备注 |
|---:|---:|---|
| 1 | 11.0–11.2s | 输出` Paris`，logit15.555462 |
| 4 | 25.8–27.2s | 输出` Paris.` |
| 130 | 1037.715s | 读取134383.3MB，忽略EOS |

新聊天权重对齐后GPU终端：Engram关12 token用时10分22秒、首token 3分45秒，缓存命中率86.6%；扩大attention缓存并关闭内核预读前为12分27秒、首token 5分27秒（缓存79.5%）。Engram开12分27秒档为16分29秒、首token 6分42秒（缓存80.8%）。GPU故障期间CPU回退Engram关为19分57秒、首token 9分43秒。修复前同提示12 token为17分41秒、首token 7分24秒。默认缓存重排后6token（10提示+6生成）7分56秒、首token4分26秒；热前向1.5–2.5s、冷态约19–21s，解码受专家切片磁盘读取约3GB/token限制。

2026-11-22 13:56至2026-11-23 11:13期间GPU处于NVRM Xid 154需重启状态，相关运行回退CPU；重启后GPU复验通过。

算子级对照：

| 算子 | CPU | GPU | 最大误差 |
|---|---:|---:|---:|
| output投影 | 719.329ms | 11.327ms | 2.98e-7 |
| attention | 5.837ms | 0.246ms | 1.02e-8 |

indexer端到端：CPU 11.171s，GPU 104.406s（热缓存）与109.279s（冷缓存）；默认保留CPU。共享专家CPU重叠路径16.151s，默认GPU为9.670s；重叠路径默认关闭。

模型盘为USB HDD；冷启动读取约49.1MB/s，热page cache路径与冷读路径不可直接比较。

## 九、已知限制

1. 长序列已对照至160位置（最大logit差3.3e-5）；更长上下文未覆盖。
2. 完整分层运行时未覆盖；indexer、压缩机逐元素与部分权重仍在CPU。
3. llama.cpp无法加载当前GGUF；参考路径为独立Python实现。
4. `iq_quant.cu`的GEMV为每行单线程实现，GEMM为批量GEMV；尚未进行吞吐优化。
5. BF16与F32仅完成CPU反量化。
6. tokenizer仅验证少量用例。
7. 当前不使用CUDA Graph。
8. 未实现多盘放置与NVMe/HDD分层。
9. 官方对激活模拟fp8/fp4量化，本项目未实现。
10. Engram关闭时3.58bpw-Q2_K可生成连贯中文（32 token：`你好！很高兴认识你！😊\n\n我是 **DeepSeek**，一个由深度求索公司创造的 AI 助手。我支持处理文字和图片`）；Engram开启时同一提示的贪心续写为`你好！很高兴认识你！😊\n\n我是 **DeepSeSeek**`（16 token），生成位置pos9–pos21与llama.cpp argmax全部相同。2026-12-12复刻ggml激活量化后，单块点积与ggml逐位一致、`output.weight`行级最大相对差3.7e-6、`blk.0.attn_q_a.weight`为1.0e-5（差异来自AVX2 vec_dot分道累加顺序）。`llama-cli`输出的`你好！我是DeepSeek，由深度求索公司创造的AI助手。`与该贪心轨迹不一致：pos11处`70037`（35.289）与`10805`（34.947）仅差0.34，`llama-cli`默认`temperature=0.8`采样约四成概率选择`我是`，该文本属采样结果。`configs/chat.conf`已恢复Engram开启。

## 十、后续计划

1. 扩展到≥512 token的长上下文逐token对照。
2. 完成完整分层运行时。
3. kernel优化：IQ GEMV/GEMM、Q5_K/Q8_0、attention、逐元素融合与CUDA Graph。
4. 系统优化：异步I/O与预取、缓存命中率、专家路由并集预取、多盘放置。
5. 度量TTFT、TPOT、tok/s、磁盘读取、H2D、缓存命中与显存占用。

详细设计见[docs/design.md](docs/design.md)，优化计划见[docs/optimization.md](docs/optimization.md)。

## 2026-12-02 模型切换

- 权重切换为`DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K`：8个分片、1043张量、334.8GB，Engram表为第3分片Q5_K 135.17GB。
- 新增IQ3_S（type 21，110字节/256）与MXFP4（type 39，17字节/32）的反量化、GEMV、GEMM与CPU反量化；反量化结果与ggml逐位一致。
- 数据完整性：00001/00002/00004/00005/00008分片SHA256与上游一致；稠密GEMV与CPU一致；token 671嵌入与gguf-py逐位一致。
- 端到端（France提示）：Engram开argmax输出` Paris. The capital of France`（512.3s、I/O 57.5GB），Engram关` Paris. Paris is the capital`（1251.5s、I/O 56.8GB）。
- 贪心对话（Engram开，10提示+12生成）：首token`你好`logit 31.14，输出`你好！我是DeepSe\nSeephemeral，一个`，17分11秒、首token 7分48秒、缓存87.5%。

## 终端输出

对话按 token 流式输出：prefill 结束前显示 `推理中 xx分xx秒`，结束后清行并打印 `助手> `，随后逐字出现。单轮生成上限由 `configs/chat.conf` 的 `CHAT_MAX_NEW` 控制（默认 2048），重复惩罚由 `CHAT_REP`/`CHAT_REP_WINDOW` 控制（默认 1.15/64）。

## 2026-12-13 确定性校验与CPU/GPU对照

- 新增`bin/gemv-det`：固定种子、显存预上传，连续两次gemv逐位相同；Q6_K/Q8_0/Q5_K按点积量级归一的40行最大相对误差为2.6e-9/1.4e-9/1.3e-9，IQ2_XS/MXFP4/IQ3_S为4.1e-2/5.4e-2/6.8e-2。
- 同一12个token的pos11分布：GPU 32.843/30.785，CPU 32.846/30.155，llama.cpp 35.289/34.947；两条独立数值路径一致而llama不同，剩余差异属前向语义层，分批prefill不改变数值，未实施。
- 当前提交`501f505`的4 token logit为`18.879578/20.580027/21.336163/18.207811`（Engram关）、`17.526142/18.577183/20.061926/21.363373`（Engram开），与Python参考的`15.775618`相差约3个logit，列为未对齐项。
- Engram开启的贪心续写为`你好！很高兴认识你！😊

我是 **DeepSeSeek**`。
