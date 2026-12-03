#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1017 GGUF独立参考前向。

读取6个分片(第3分片含Engram表), 按官方inference/model.py与项目C++实现的算术语义
执行多token序列前向。权重反量化由gguf-py完成, 脚本不调用项目C++二进制。
输出每token四路流范数与首值、最终logits与argmax, 并可解析bin/dsv41-layers-test与
bin/dsv41-seq-test的输出逐值比对。
"""

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from collections import OrderedDict

import numpy as np

GGUF_PY = '/home/zws/program/ai infra/.toolchain/llama.cpp/gguf-py'
if GGUF_PY not in sys.path:
    sys.path.insert(0, GGUF_PY)

from gguf import GGUFReader               # noqa: E402
import gguf.quants as gguf_quants         # noqa: E402


HIDDEN = 5120
HEADS = 64
HEAD_DIM = 512
HC = 4
GROUPS = 8
FFN = 2304
EXPERTS = 384
EXPERT_USED = 6
EXPERT_SCALE = 1.5
INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_TOP_K = 512
RAW_WINDOW = 128
ROPE_DIM = 64
CANDIDATE_BLOCK = 8
CANDIDATE_TOP_K_BLOCKS = 2048
SINKHORN_ITERATIONS = 20
EPS = 1e-6
SCORE_LIMIT = 20.0
UINT64_MASK = (1 << 64) - 1
DEFAULT_MODEL_DIR = ('/media/zws/339A47C7422DA726/model/'
                     'deepseek v4.1 flash 1017')


def sigmoid(x):
    """逻辑函数。"""
    return 1.0 / (1.0 + np.exp(-x))


def rms_scale(x, eps=EPS):
    """计算均方根缩放的倒数。"""
    xf = np.asarray(x, dtype=np.float32)
    square = np.dot(xf.astype(np.float64), xf.astype(np.float64))
    mean = np.float32(float(square) / xf.size)
    return np.float32(1.0 / math.sqrt(float(np.float32(mean + np.float32(eps)))))


def rms_norm(x, eps=EPS):
    """执行无权重的RMS缩放。"""
    xf = np.asarray(x, dtype=np.float32)
    return (xf * rms_scale(xf, eps)).astype(np.float32)


def rms_norm_weight(x, weight, eps=EPS):
    """执行带权重的RMS缩放。"""
    xf = np.asarray(x, dtype=np.float32)
    scaled = (xf * rms_scale(xf, eps)).astype(np.float32)
    return (scaled * np.asarray(weight, dtype=np.float32)).astype(np.float32)


def rope_corr_dims(dim, base, original_context, beta_fast, beta_slow):
    """计算YaRN修正区间的起止下标。"""
    low = math.floor(dim * math.log(original_context / (beta_fast * 2.0 * math.pi)) /
                     (2.0 * math.log(base)))
    high = math.ceil(dim * math.log(original_context / (beta_slow * 2.0 * math.pi)) /
                     (2.0 * math.log(base)))
    return max(0, int(low)), min(dim - 1, int(high))


class RopeParams:
    """旋转位置编码参数与三角值缓存。"""

    def __init__(self, base, yarn=False, freq_scale=1.0, original_context=65536,
                 beta_fast=32.0, beta_slow=1.0, dim=ROPE_DIM):
        self.base = float(base)
        self.yarn = bool(yarn)
        self.freqScale = float(freq_scale)
        self.dim = int(dim)
        self.low, self.high = (rope_corr_dims(dim, base, original_context, beta_fast, beta_slow)
                               if yarn else (0, -1))
        self.cache = {}

    def cos_sin(self, pos):
        """返回指定位置的余弦与正弦数组。"""
        cached = self.cache.get(pos)
        if cached is not None:
            return cached
        index = np.arange(self.dim // 2, dtype=np.float64)
        theta_extrap = float(pos) * np.power(self.base, -2.0 * index / self.dim)
        if self.yarn:
            theta_interp = self.freqScale * theta_extrap
            ramp = 1.0 - np.clip((index - self.low) / float(self.high - self.low), 0.0, 1.0)
            theta = theta_interp * (1.0 - ramp) + theta_extrap * ramp
        else:
            theta = theta_extrap
        result = (np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32))
        self.cache[pos] = result
        return result


def rope_apply(x, offset, pos, rope):
    """对x的指定区间按相邻元素成对执行旋转。"""
    cos, sin = rope.cos_sin(pos)
    a = x[offset:offset + rope.dim:2].copy()
    b = x[offset + 1:offset + rope.dim:2].copy()
    x[offset:offset + rope.dim:2] = a * cos - b * sin
    x[offset + 1:offset + rope.dim:2] = a * sin + b * cos


def rope_restore(x, offset, pos, rope):
    """对x的指定区间按相邻元素成对执行逆旋转。"""
    cos, sin = rope.cos_sin(pos)
    a = x[offset:offset + rope.dim:2].copy()
    b = x[offset + 1:offset + rope.dim:2].copy()
    x[offset:offset + rope.dim:2] = a * cos + b * sin
    x[offset + 1:offset + rope.dim:2] = -a * sin + b * cos


class CompRow:
    """压缩行, 保存压缩键值与indexer键。"""

    __slots__ = ('kv', 'ik', 'endPos')

    def __init__(self, kv, ik, end_pos):
        self.kv = kv
        self.ik = ik
        self.endPos = end_pos


class LayerState:
    """单层的注意力历史与压缩状态。"""

    def __init__(self):
        self.keys = []
        self.vals = []
        self.comp = []
        self.topk = []
        self.pendingKv = []
        self.pendingScore = []
        self.pendingStart = 0


class ForwardState:
    """整模型的序列状态。"""

    def __init__(self, layers):
        self.layers = [LayerState() for _ in range(layers)]
        self.candidateBlocks = []


class Config:
    """从GGUF metadata读取的V4.1超参与源层映射。"""

    def __init__(self, meta):
        def get_int(key, default):
            return int(meta.get(key, default))

        def get_float(key, default):
            return float(meta.get(key, default))

        def get_list(key, default):
            return [int(v) for v in meta.get(key, default)]

        self.layers = get_int('deepseek41.block_count', 40)
        self.heads = get_int('deepseek41.attention.head_count', HEADS)
        self.headDim = get_int('deepseek41.attention.key_length', HEAD_DIM)
        self.qLoraRank = get_int('deepseek41.attention.q_lora_rank', 1280)
        self.oloraRank = get_int('deepseek41.attention.output_lora_rank', 1024)
        self.outputGroups = get_int('deepseek41.attention.output_group_count', GROUPS)
        self.experts = get_int('deepseek41.expert_count', EXPERTS)
        self.expertUsed = get_int('deepseek41.expert_used_count', EXPERT_USED)
        self.ffn = get_int('deepseek41.expert_feed_forward_length', FFN)
        self.expertScale = get_float('deepseek41.expert_weights_scale', EXPERT_SCALE)
        self.slidingWindow = get_int('deepseek41.attention.sliding_window', RAW_WINDOW)
        self.idxHeads = get_int('deepseek41.attention.indexer.head_count', INDEX_HEADS)
        self.idxDim = get_int('deepseek41.attention.indexer.key_length', INDEX_DIM)
        self.idxTopK = get_int('deepseek41.attention.indexer.top_k', INDEX_TOP_K)
        self.idxTopK = int(os.environ.get('DSV41_IDX_TOPK', self.idxTopK))
        self.ropeDim = get_int('deepseek41.rope.dimension_count', ROPE_DIM)
        self.ropeBase = get_float('deepseek41.rope.freq_base', 10000.0)
        self.compressRopeBase = get_float('deepseek41.attention.compress_rope_freq_base', 160000.0)
        self.yarnFactor = get_float('deepseek41.rope.scaling.factor', 16.0)
        self.originalContext = get_int('deepseek41.rope.scaling.original_context_length', 65536)
        self.yarnBetaFast = get_float('deepseek41.rope.scaling.yarn_beta_fast', 32.0)
        self.yarnBetaSlow = get_float('deepseek41.rope.scaling.yarn_beta_slow', 1.0)
        self.engramLayers = get_list('deepseek41.ple.layers',
                                     get_list('deepseek41.engram.layer_ids', [1, 14]))
        self.engramHeads = get_int('deepseek41.ple.heads_per_ngram',
                                   get_int('deepseek41.engram_n_heads', 8))
        self.engramNgram = get_int('deepseek41.ple.ngram_size',
                                   get_int('deepseek41.engram_max_ngram_size', 4))
        self.engramDim = get_int('deepseek41.embedding_length_per_layer_input',
                                 get_int('deepseek41.engram_head_dim', 256))
        self.engramPad = get_int('deepseek41.engram.pad_token_id',
                                 get_int('deepseek41.engram_pad_token_id', 2))
        self.engramTokenMap = [int(v) for v in meta.get('deepseek41.engram.token_map', [])]
        self.engramPrimes = [int(v) for v in meta.get('deepseek41.ple.head_vocab_sizes', [])]
        self.engramOffsets = [int(v) for v in meta.get('deepseek41.ple.head_offsets', [])]
        self.engramMultipliers = [int(v) for v in meta.get('deepseek41.ple.layer_multipliers', [])]
        self.swigluExp = [float(v) for v in meta.get('deepseek41.swiglu_clamp_exp', [])]
        self.swigluShexp = [float(v) for v in meta.get('deepseek41.swiglu_clamp_shexp', [])]
        self.engramRows = [int(v) for v in meta.get('deepseek41.engram.num_embeddings', [])]
        columns = (self.engramNgram - 1) * self.engramHeads
        if (columns > 0 and len(self.engramPrimes) == columns * len(self.engramLayers) and
                len(self.engramOffsets) == len(self.engramPrimes)):
            self.engramRows = [sum(self.engramPrimes[e * columns:(e + 1) * columns])
                               for e in range(len(self.engramLayers))]
        self.candidateSource = get_int('deepseek41.attention.indexer.candidate_source_layer',
                                       get_int('deepseek41.attention.candidate_source_layer_id', 20))
        self.candidateBlock = get_int('deepseek41.attention.indexer.candidate_block_size',
                                      get_int('deepseek41.attention.candidate_block_size',
                                              CANDIDATE_BLOCK))
        self.candidateTopK = get_int('deepseek41.attention.indexer.candidate_top_k_blocks',
                                     get_int('deepseek41.attention.candidate_topk_blocks',
                                             CANDIDATE_TOP_K_BLOCKS))
        self.candidateTopK = int(os.environ.get('DSV41_CAND_BLOCKS', self.candidateTopK))
        self.compressRatios = get_list('deepseek41.attention.compress_ratios', [])[:self.layers]
        self.kvSourceLayer = [-1] * self.layers
        self.topkSourceLayer = [-1] * self.layers
        kv_source = get_list('deepseek41.attention.kv_source_layers',
                             get_list('deepseek41.kv_source_layer_ids', []))
        index_source = get_list('deepseek41.attention.indexer.source_layers',
                                get_list('deepseek41.index_source_layer_ids', []))
        last_kv = -1
        last_index = -1
        for layer in range(self.layers):
            if layer in kv_source:
                last_kv = layer
            if layer in index_source:
                last_index = layer
            if self.compressRatios[layer] == 0:
                continue
            self.kvSourceLayer[layer] = last_kv
            self.topkSourceLayer[layer] = last_index
        if os.environ.get('DSV41_REF_NOCOMP'):
            self.kvSourceLayer = [-1] * self.layers
            self.topkSourceLayer = [-1] * self.layers


class Weights:
    """GGUF分片索引与张量反量化。"""

    def __init__(self, model_dir):
        self.modelDir = model_dir
        pattern = os.environ.get('DSV41_REF_SHARDS',
                                 'DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K-*.gguf')
        self.shards = sorted(glob.glob(os.path.join(model_dir, pattern)))
        if not self.shards:
            raise RuntimeError('未找到主分片: ' + model_dir)
        self.readers = []
        self.tensors = {}
        self.meta = {}
        for path in self.shards:
            reader = GGUFReader(path)
            self.readers.append(reader)
            for tensor in reader.tensors:
                self.tensors[tensor.name] = tensor
        for name, field in self.readers[0].fields.items():
            try:
                self.meta[name] = field.contents()
            except (ValueError, TypeError):
                continue
        self.engramTensor = None
        self._dcache = OrderedDict()   # 反量化缓存
        self._dbytes = 0               # 缓存字节数
        self._dlimit = int(os.environ.get('DSV41_REF_DCACHE_MB', '8192')) * 1024 * 1024

    def open_engram(self, path):
        """打开Engram表文件。"""
        reader = GGUFReader(path)
        self.engramTensor = reader.tensors[0]

    def has(self, name):
        """判断张量是否存在于分片索引。"""
        return name in self.tensors

    def dequant(self, name, row=None):
        """反量化张量, row用于三维专家张量或按行选取。"""
        key = (name, row)
        if key in self._dcache:
            self._dcache.move_to_end(key)
            return self._dcache[key]
        tensor = self.tensors[name]
        data = tensor.data if row is None else tensor.data[row]
        value = gguf_quants.dequantize(np.ascontiguousarray(data), tensor.tensor_type)
        if row is None and value.nbytes <= self._dlimit and ('attn' in name or 'engram' in name):
            self._dcache[key] = value
            self._dbytes += value.nbytes
            while self._dbytes > self._dlimit and self._dcache:
                _, dropped = self._dcache.popitem(last=False)
                self._dbytes -= dropped.nbytes
        return value

    def ints(self, name, dtype):
        """按指定整数类型读取张量。"""
        return np.frombuffer(self.tensors[name].data.tobytes(), dtype=dtype).copy()


class Engine:
    """按C++算术语义执行V4.1前向。"""

    def __init__(self, weights, config, use_f64=False):
        self.w = weights
        self.cfg = config
        self.useF64 = use_f64
        self.plainRope = RopeParams(config.ropeBase)
        self.compressedRope = RopeParams(config.compressRopeBase,
                                         yarn=True,
                                         freq_scale=1.0 / config.yarnFactor,
                                         original_context=config.originalContext,
                                         beta_fast=config.yarnBetaFast,
                                         beta_slow=config.yarnBetaSlow)
        if config.engramTokenMap:
            self.tokenMap = np.asarray(config.engramTokenMap, np.int32)
            self.engramPrimes = np.asarray(config.engramPrimes, np.int64)
            self.engramOffsets = np.asarray(config.engramOffsets, np.int64)
            self.engramMult = np.asarray(config.engramMultipliers, np.int64)
        else:
            try:
                self.tokenMap = weights.ints('engram_token_map.weight', np.int32)
                self.engramPrimes = weights.ints('engram_primes.weight', np.int64)
                self.engramOffsets = weights.ints('engram_offsets.weight', np.int64)
                self.engramMult = weights.ints('engram_multipliers.weight', np.int64)
            except KeyError:
                self.tokenMap = np.zeros(129280, np.int32)
                cols = config.engramHeads * config.engramNgram
                self.engramPrimes = np.zeros(cols, np.int64)
                self.engramOffsets = np.zeros(cols, np.int64)
                self.engramMult = np.zeros(config.engramNgram, np.int64)
        self.state = ForwardState(config.layers)

    def matvec(self, name, x):
        """执行矩阵向量乘。"""
        weight = self.w.dequant(name)
        return self._dot(weight, x)

    def _dot(self, weight, x):
        if self.useF64:
            return (weight.astype(np.float64) @ np.asarray(x, np.float64)).astype(np.float32)
        return (weight @ np.asarray(x, np.float32)).astype(np.float32)

    def matvec_grouped(self, name, x, groups):
        """执行分组矩阵向量乘。"""
        weight = self.w.dequant(name)
        weight = weight.reshape(groups * (weight.size // (groups * weight.shape[-1])),
                                weight.shape[-1])
        rows = weight.shape[0] // groups
        cols = weight.shape[1]
        out = np.empty(rows * groups, np.float32)
        for group in range(groups):
            out[group * rows:(group + 1) * rows] = self._dot(
                weight[group * rows:(group + 1) * rows], x[group * cols:(group + 1) * cols])
        return out

    def expert_matvec(self, name, expert, x):
        """执行单专家矩阵向量乘。"""
        return self._dot(self.w.dequant(name, row=expert), x)

    def token_embedding(self, token):
        """读取token嵌入行。"""
        return self.w.dequant('token_embd.weight', row=token)

    def rope_for_layer(self, layer):
        """返回该层使用的旋转参数。"""
        if layer < len(self.cfg.compressRatios) and self.cfg.compressRatios[layer] != 0:
            return self.compressedRope
        return self.plainRope

    def hc_mixes(self, prefix, kind, streams):
        """计算超连接的门控与组合矩阵。"""
        flat = np.concatenate([np.asarray(s, np.float32) for s in streams])
        flat = rms_norm(flat)
        mixes = self.matvec(prefix + kind + '_fn.weight', flat)
        base = self.w.dequant(prefix + kind + '_base.weight')
        scale = self.w.dequant(prefix + kind + '_scale.weight')
        pre = np.empty(HC, np.float32)
        post = np.empty(HC, np.float32)
        for i in range(HC):
            pre[i] = np.float32(sigmoid(np.float32(mixes[i] * scale[0] + base[i]))) + np.float32(EPS)
            post[i] = np.float32(2.0) * np.float32(
                sigmoid(np.float32(mixes[HC + i] * scale[1] + base[HC + i])))
        comb = np.zeros((HC, HC), np.float32)
        for dst in range(HC):
            for src in range(HC):
                comb[dst, src] = np.float32(mixes[2 * HC + dst + src * HC] * scale[2] +
                                            base[2 * HC + dst + src * HC])
        for src in range(HC):
            column = comb[:, src]
            maximum = np.float32(column.max())
            expv = np.exp(column - maximum).astype(np.float32)
            total = np.float32(0.0)
            for dst in range(HC):
                total = np.float32(total + expv[dst])
            comb[:, src] = expv / total + np.float32(EPS)
        comb = comb / (comb.sum(axis=0, keepdims=True) + np.float32(EPS))
        for _ in range(SINKHORN_ITERATIONS - 1):
            comb = comb / (comb.sum(axis=1, keepdims=True) + np.float32(EPS))
            comb = comb / (comb.sum(axis=0, keepdims=True) + np.float32(EPS))
        return pre, post, comb.astype(np.float32)

    def attention(self, prefix, x, rope, pos, state, comp_rows, selected, raw_window):
        """执行带sink与压缩行的注意力。"""
        qa = self.matvec(prefix + 'attn_q_a.weight', x)
        qa = rms_norm_weight(qa, self.w.dequant(prefix + 'attn_q_a_norm.weight'))
        q = self.matvec(prefix + 'attn_q_b.weight', qa)
        kv = self.matvec(prefix + 'attn_kv.weight', x)
        kv = rms_norm_weight(kv, self.w.dequant(prefix + 'attn_kv_a_norm.weight'))
        sinks = self.w.dequant(prefix + 'attn_sinks.weight')
        for head in range(self.cfg.heads):
            rope_apply(q, head * HEAD_DIM + HEAD_DIM - ROPE_DIM, pos, rope)
        rope_apply(kv, HEAD_DIM - ROPE_DIM, pos, rope)
        state.keys.append(kv)
        state.vals.append(kv.copy())
        visible = []
        if comp_rows is not None:
            visible = visible_compressed(comp_rows, pos, raw_window, selected)
        if os.environ.get('DSV41_REF_DEBUG'):
            print('dbg', prefix, 'pos', pos, 'comp', 0 if comp_rows is None else len(comp_rows),
                  'selected', 0 if selected is None else len(selected), 'visible', len(visible),
                  'sel', selected, 'vis', visible)
        key_start = len(state.keys) - raw_window if raw_window > 0 and len(state.keys) > raw_window else 0
        keys = np.stack(state.keys[key_start:])
        values = np.stack(state.vals[key_start:])
        comp_keys = np.stack([row.kv for row in visible]) if visible else None
        attn = np.empty(self.cfg.heads * HEAD_DIM, np.float32)
        scale = 1.0 / math.sqrt(float(HEAD_DIM))
        keys64 = keys.astype(np.float64)
        values64 = values.astype(np.float64)
        comp64 = comp_keys.astype(np.float64) if comp_keys is not None else None
        for head in range(self.cfg.heads):
            qh = q[head * HEAD_DIM:(head + 1) * HEAD_DIM].astype(np.float64)
            score = (keys64 @ qh) * scale
            score_comp = (comp64 @ qh) * scale if comp64 is not None else None
            maximum = float(sinks[head])
            for value in score:
                if float(value) > maximum:
                    maximum = float(value)
            if score_comp is not None:
                for value in score_comp:
                    if float(value) > maximum:
                        maximum = float(value)
            weight = np.exp(score - maximum)
            den = math.exp(float(sinks[head]) - maximum)
            for value in weight:
                den += float(value)
            acc = weight @ values64
            if score_comp is not None:
                weight_comp = np.exp(score_comp - maximum)
                for value in weight_comp:
                    den += float(value)
                acc = acc + weight_comp @ comp64
            attn[head * HEAD_DIM:(head + 1) * HEAD_DIM] = (acc / den).astype(np.float32)
        for head in range(self.cfg.heads):
            rope_restore(attn, head * HEAD_DIM + HEAD_DIM - ROPE_DIM, pos, rope)
        oa = self.matvec_grouped(prefix + 'attn_output_a.weight', attn, self.cfg.outputGroups)
        return self.matvec(prefix + 'attn_output_b.weight', oa)

    def update_compressor(self, prefix, layer, pos, x, state):
        """在源层聚合压缩行。"""
        cfg = self.cfg
        if layer >= len(cfg.compressRatios) or cfg.kvSourceLayer[layer] != layer:
            return
        ratio = cfg.compressRatios[layer]
        if ratio <= 0:
            return
        state_kv = self.matvec(prefix + 'attn_compressor_kv.weight', x)
        state_score = np.zeros(HEAD_DIM, np.float32)
        if ratio > 1 and self.w.has(prefix + 'attn_compressor_gate.weight'):
            state_score = self.matvec(prefix + 'attn_compressor_gate.weight', x)
        if not state.pendingKv:
            state.pendingStart = pos
        state.pendingKv.append(state_kv)
        state.pendingScore.append(state_score)
        if len(state.pendingKv) < ratio:
            return
        score = np.stack(state.pendingScore[:ratio]).astype(np.float64)
        pending = np.stack(state.pendingKv[:ratio]).astype(np.float64)
        maximum = score.max(axis=0)
        expv = np.exp(score - maximum)
        den = expv.sum(axis=0)
        comp = (((expv / den) * pending).sum(axis=0)).astype(np.float32)
        comp = rms_norm_weight(comp, self.w.dequant(prefix + 'attn_compressor_norm.weight'))
        ik = self.matvec(prefix + 'indexer.attn_k.weight', comp)
        ik = rms_norm_weight(ik, self.w.dequant(prefix + 'indexer.k_norm.weight'))
        rope_apply(ik, cfg.idxDim - ROPE_DIM, state.pendingStart, self.compressedRope)
        rope_apply(comp, HEAD_DIM - ROPE_DIM, state.pendingStart, self.compressedRope)
        state.comp.append(CompRow(comp, ik, state.pendingStart + ratio - 1))
        state.pendingKv = []
        state.pendingScore = []

    def compute_indexer(self, prefix, x, pos, comp, selected, candidate_blocks, picked_blocks):
        """计算压缩行分数并选择可见行。"""
        cfg = self.cfg
        selected.clear()
        if cfg.idxTopK <= 0 or cfg.idxHeads <= 0 or cfg.idxDim <= 0 or not comp:
            return
        qa = self.matvec(prefix + 'attn_q_a.weight', x)
        qa = rms_norm_weight(qa, self.w.dequant(prefix + 'attn_q_a_norm.weight'))
        iq = self.matvec(prefix + 'indexer.attn_q_b.weight', qa)
        iw = self.matvec(prefix + 'indexer.proj.weight', x)
        for head in range(cfg.idxHeads):
            rope_apply(iq, head * cfg.idxDim + cfg.idxDim - ROPE_DIM, pos, self.compressedRope)
        scale = np.float32(1.0 / math.sqrt(float(cfg.idxDim * cfg.idxHeads)))
        heads = iq.reshape(cfg.idxHeads, cfg.idxDim).astype(np.float64)
        scored = []
        for index, row in enumerate(comp):
            if row.endPos > pos or row.ik.size != cfg.idxDim:
                continue
            dots = heads @ row.ik.astype(np.float64)
            score = 0.0
            for head in range(cfg.idxHeads):
                score += float(iw[head]) * max(0.0, float(dots[head]))
            scored.append((np.float32(score * float(scale)), index))
        block_size = max(1, cfg.candidateBlock)
        if picked_blocks is not None:
            picked_blocks.clear()
            block_count = (len(comp) + block_size - 1) // block_size
            if block_count > 0:
                block_score = [-math.inf] * block_count
                newest = -1
                for score, index in scored:
                    block = index // block_size
                    block_score[block] = max(block_score[block], float(score))
                    newest = max(newest, index)
                if newest >= 0:
                    block_score[newest // block_size] += 1e30
                blocks = [(block_score[b], b) for b in range(block_count)
                          if math.isfinite(block_score[b])]
                blocks.sort(key=lambda item: -item[0])
                keep = min(max(1, cfg.candidateTopK), len(blocks), block_count)
                picked_blocks.extend([blocks[i][1] for i in range(keep)])
                picked_blocks.sort()
        if candidate_blocks:
            allowed = set(candidate_blocks)
            scored = [item for item in scored if item[1] // block_size in allowed]
        scored.sort(key=lambda item: -float(item[0]))
        keep = min(cfg.idxTopK, len(scored))
        selected.extend([scored[i][1] for i in range(keep)])
        selected.sort()

    def swiglu_limit(self, prefix, shared):
        """返回该层专家SwiGLU截断上限，缺失时为0。"""
        limits = self.cfg.swigluShexp if shared else self.cfg.swigluExp
        layer = int(prefix.split('.')[1])
        return limits[layer] if layer < len(limits) else 0.0

    def swiglu(self, gate, up, limit):
        """计算带截断的SwiGLU激活。"""
        gate = np.asarray(gate, np.float32)
        up = np.asarray(up, np.float32)
        if limit > 0.0:
            gate = np.minimum(gate, np.float32(limit))
            up = np.clip(up, np.float32(-limit), np.float32(limit))
        return (gate * sigmoid(gate) * up).astype(np.float32)

    def moe_ffn(self, prefix, x):
        """执行路由专家与共享专家前馈。"""
        logits = self.matvec(prefix + 'ffn_gate_inp.weight', x)
        bias = self.w.dequant(prefix + 'exp_probs_b.bias')
        value = logits.astype(np.float32)
        probs = np.sqrt(np.where(value > np.float32(SCORE_LIMIT), value,
                                 np.log1p(np.exp(value)))).astype(np.float32)
        score = probs + bias
        order = np.argsort(-score, kind='stable')[:self.cfg.expertUsed]
        wsum = np.float32(0.0)
        for expert in order:
            wsum = np.float32(wsum + probs[expert])
        wsum = np.float32(wsum + np.float32(1e-20))
        acc = np.zeros(HIDDEN, np.float32)
        for expert in order:
            gate = self.expert_matvec(prefix + 'ffn_gate_exps.weight', expert, x)
            up = self.expert_matvec(prefix + 'ffn_up_exps.weight', expert, x)
            hidden = self.swiglu(gate, up, self.swiglu_limit(prefix, False))
            down = self.expert_matvec(prefix + 'ffn_down_exps.weight', expert, hidden)
            weight = np.float32(np.float32(probs[expert] / wsum) *
                                np.float32(self.cfg.expertScale))
            acc = acc + weight * down
        gate_shared = self.matvec(prefix + 'ffn_gate_shexp.weight', x)
        up_shared = self.matvec(prefix + 'ffn_up_shexp.weight', x)
        hidden_shared = self.swiglu(gate_shared, up_shared, self.swiglu_limit(prefix, True))
        down_shared = self.matvec(prefix + 'ffn_down_shexp.weight', hidden_shared)
        return (acc + down_shared).astype(np.float32)

    def engram_ids(self, layer, token, history):
        """计算Engram哈希行编号。"""
        cfg = self.cfg
        index = cfg.engramLayers.index(layer)
        columns = (cfg.engramNgram - 1) * cfg.engramHeads
        pad = int(self.tokenMap[cfg.engramPad])

        def cid(value):
            if value < 0 or value >= self.tokenMap.size:
                return -1
            return int(self.tokenMap[value])

        toks = [0] * cfg.engramNgram
        blocked = token < 0 or token >= self.tokenMap.size or cid(token) < 0
        toks[0] = pad if blocked else cid(token)
        for step in range(1, cfg.engramNgram):
            current = -1
            if not blocked and len(history) >= step:
                current = cid(history[len(history) - step])
            blocked = blocked or current < 0
            toks[step] = pad if blocked else current
        rolling = (toks[0] * int(self.engramMult[0 + index * cfg.engramNgram])) & UINT64_MASK
        ids = [0] * columns
        for order in range(1, cfg.engramNgram):
            rolling ^= ((toks[order] * int(self.engramMult[order + index * cfg.engramNgram]))
                        & UINT64_MASK)
            for head in range(cfg.engramHeads):
                column = (order - 1) * cfg.engramHeads + head
                prime = int(self.engramPrimes[column + index * columns])
                offset = int(self.engramOffsets[column + index * columns])
                ids[column] = int(rolling % prime + offset)
        return ids, index

    def apply_engram(self, layer, token, history, streams):
        """执行Engram查表与门控注入。"""
        cfg = self.cfg
        prefix = 'blk.%d.' % layer
        ids, index = self.engram_ids(layer, token, history)
        base = 0 if cfg.engramTokenMap else sum(cfg.engramRows[:index])
        table = self.w.engramTensor
        rows = [gguf_quants.dequantize(np.ascontiguousarray(table.data[base + row]),
                                       table.tensor_type) for row in ids]
        feat = np.concatenate(rows).astype(np.float32)
        if self.w.has(prefix + 'engram_kv.weight'):
            kv = self.matvec(prefix + 'engram_kv.weight', feat)
            gate = self.w.dequant(prefix + 'engram_gate.weight')
            gates = [np.asarray(gate[stream], np.float64) for stream in range(HC)]
        else:
            kv = self.matvec(prefix + 'engram_wkv.weight', feat)
            gate_q = self.w.dequant(prefix + 'engram_q.weight')
            gate_k = self.w.dequant(prefix + 'engram_k.weight')
            gates = [np.asarray(gate_q[stream], np.float64) *
                     np.asarray(gate_k[stream], np.float64) for stream in range(HC)]
        value = kv[HC * HIDDEN:]
        for stream in range(HC):
            nx = rms_norm(streams[stream]).astype(np.float64)
            nk = rms_norm(kv[stream * HIDDEN:(stream + 1) * HIDDEN]).astype(np.float64)
            product = nx * nk * gates[stream]
            dot = float(product.sum()) / math.sqrt(float(HIDDEN))
            magnitude = math.sqrt(max(abs(np.float32(dot)), 1e-6))
            sign = -1.0 if dot < 0.0 else 1.0
            gain = np.float32(1.0 / (1.0 + math.exp(-magnitude * sign)))
            streams[stream] = (streams[stream] + gain * value).astype(np.float32)

    def layer_forward(self, layer, token, history, streams, last_pre, pos, callback):
        """执行单层前向。"""
        cfg = self.cfg
        prefix = 'blk.%d.' % layer
        if layer == 0:
            embedding = self.token_embedding(token)
            streams = [embedding.copy() for _ in range(HC)]
        if self.w.engramTensor is not None and layer in cfg.engramLayers:
            self.apply_engram(layer, token, history, streams)
        attn_pre, attn_post, attn_comb = self.hc_mixes(prefix, 'hc_attn', streams)
        if layer == 0 or last_pre is None:
            cur = streams[0].copy()
        else:
            cur = hc_pre_apply(streams, last_pre)
        cur = rms_norm_weight(cur, self.w.dequant(prefix + 'attn_norm.weight'))
        rope = self.rope_for_layer(layer)
        source = cfg.kvSourceLayer[layer]
        topk_source = cfg.topkSourceLayer[layer]
        layer_state = self.state.layers[layer]
        source_state = self.state.layers[source] if source >= 0 else None
        topk_state = self.state.layers[topk_source] if topk_source >= 0 else None
        comp_rows = source_state.comp if source_state is not None else None
        comp_input = cur.copy()
        if source_state is not None:
            self.update_compressor(prefix, layer, pos, comp_input, source_state)
        if topk_source == layer and source_state is not None:
            picked = None
            if cfg.candidateSource == layer:
                picked = self.state.candidateBlocks
            candidate = None
            if (picked is None and cfg.candidateSource >= 0 and
                    layer > cfg.candidateSource and self.state.candidateBlocks):
                candidate = self.state.candidateBlocks
            self.compute_indexer(prefix, comp_input, pos, source_state.comp,
                                 layer_state.topk, candidate, picked)
        selected = topk_state.topk if topk_state is not None else None
        cur = self.attention(prefix, cur, rope, pos, layer_state, comp_rows, selected,
                             cfg.slidingWindow)
        streams = hc_post_apply(cur, streams, attn_post, attn_comb)
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(prefix, 'hc_ffn', streams)
        last_pre = ffn_pre
        residual = streams
        cur = hc_pre_apply(streams, attn_pre)
        cur = rms_norm_weight(cur, self.w.dequant(prefix + 'ffn_norm.weight'))
        cur = self.moe_ffn(prefix, cur)
        streams = hc_post_apply(cur, residual, ffn_post, ffn_comb)
        if callback is not None:
            callback(layer, streams)
        return streams, last_pre

    def output_logits(self, x):
        """分块反量化输出层并计算logits。"""
        tensor = self.w.tensors['output.weight']
        rows = tensor.data.shape[0]
        logits = np.empty(rows, np.float32)
        chunk = 8192
        for start in range(0, rows, chunk):
            end = min(start + chunk, rows)
            weight = gguf_quants.dequantize(np.ascontiguousarray(tensor.data[start:end]),
                                            tensor.tensor_type)
            logits[start:end] = self._dot(weight, x)
        return logits

    def step(self, token, history, pos, layers, trace=None):
        """执行一个token的完整前向并返回logits。"""
        streams = []
        last_pre = None
        for layer in range(layers):
            streams, last_pre = self.layer_forward(layer, token, history, streams, last_pre,
                                                   pos, trace)
        out = hc_pre_apply(streams, last_pre) if last_pre is not None else streams[0]
        out = rms_norm_weight(out, self.w.dequant('output_norm.weight'))
        return self.output_logits(out)


def hc_pre_apply(streams, pre):
    """按pre权重合并四路流。"""
    out = np.zeros(streams[0].size, np.float32)
    for stream in range(HC):
        out = out + np.float32(pre[stream]) * streams[stream]
    return out.astype(np.float32)


def hc_post_apply(x, residual, post, comb):
    """按post与comb把单路输出写回四路流。"""
    out = []
    for dst in range(HC):
        acc = np.float32(post[dst]) * x
        for src in range(HC):
            acc = acc + np.float32(comb[dst, src]) * residual[src]
        out.append(acc.astype(np.float32))
    return out


def visible_compressed(comp, pos, raw_window, selected):
    """返回当前token可见的压缩行。"""
    if selected is not None:
        return [comp[index] for index in selected if 0 <= index < len(comp) and comp[index].endPos <= pos]
    return [row for row in comp if row.endPos <= pos]


def stream_metrics(streams):
    """计算四路流的范数与首值。"""
    metrics = []
    for stream in streams:
        value = np.asarray(stream, np.float64)
        metrics.append((math.sqrt(float(np.dot(value, value))), float(stream[0])))
    return metrics


def synthetic_input(index):
    """构造bin/dsv41-comp-test使用的合成输入。"""
    axis = np.arange(HIDDEN, dtype=np.float32)
    if index == 0:
        return np.sin(np.float32(0.01) * axis) + np.float32(0.5) * np.cos(
            np.float32(0.02) * axis)
    return np.cos(np.float32(0.013) * axis) - np.float32(0.25) * np.sin(
        np.float32(0.007) * axis)


def probe_compressor(engine, layers):
    """按bin/dsv41-comp-test的合成输入打印压缩行。"""
    for layer in layers:
        state = LayerState()
        engine.update_compressor('blk.%d.' % layer, layer, 0, synthetic_input(0), state)
        if layer < 20:
            engine.update_compressor('blk.%d.' % layer, layer, 1, synthetic_input(1), state)
        print('layer=%d comp=%d pending=%d start=%d'
              % (layer, len(state.comp), len(state.pendingKv), state.pendingStart))
        for row in state.comp:
            values = np.asarray(row.kv, np.float64)
            print('  end=%d norm=%.9f first=%.9f %.9f %.9f %.9f'
                  % (row.endPos, math.sqrt(float(np.dot(values, values)) / values.size),
                     row.kv[0], row.kv[1], row.kv[2], row.kv[3]))


def parse_cpp_layers(path):
    """解析bin/dsv41-layers-test的输出。"""
    result = {}
    pattern = re.compile(r'^layer(\d+) stream(\d+) norm=(\S+) first=(\S+)$')
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            match = pattern.match(line.strip())
            if match:
                result[(int(match.group(1)), int(match.group(2)))] = (float(match.group(3)),
                                                                     float(match.group(4)))
    return result


def parse_cpp_seq(path):
    """解析bin/dsv41-seq-test的输出。"""
    result = {}
    pattern = re.compile(r'^pos=(\d+) token=(\d+) argmax=(\d+) logit=(\S+)$')
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            match = pattern.match(line.strip())
            if match:
                result[int(match.group(1))] = (int(match.group(2)), int(match.group(3)),
                                               float(match.group(4)))
    return result


def main(argv=None):
    """脚本入口。"""
    parser = argparse.ArgumentParser(description='V4.1 GGUF独立参考前向')
    parser.add_argument('--model-dir', default=DEFAULT_MODEL_DIR)
    parser.add_argument('--engram', default='-', help='Engram表路径, -表示不加载')
    parser.add_argument('--engram-auto', action='store_true', help='未指定表时自动挂载分片内Engram表')
    parser.add_argument('--tokens', type=int, nargs='+', default=[13, 438])
    parser.add_argument('--layers', type=int, default=40)
    parser.add_argument('--f64', action='store_true', help='矩阵向量乘使用双精度累加')
    parser.add_argument('--trace', action='store_true', help='逐层打印流范数')
    parser.add_argument('--comp-probe', action='store_true', help='打印压缩行范数与首值')
    parser.add_argument('--comp-synthetic', action='store_true',
                        help='以合成输入复现bin/dsv41-comp-test的压缩行')
    parser.add_argument('--json-out', default=None)
    parser.add_argument('--from-json', default=None, help='复用已有JSON结果, 跳过前向计算')
    parser.add_argument('--cpp-layers', default=None)
    parser.add_argument('--cpp-seq', default=None)
    args = parser.parse_args(argv)

    if args.from_json:
        records, logit_records = load_records(args.from_json)
        print('from_json=%s' % args.from_json)
        return compare_reports(args, records, logit_records)

    started = time.time()
    weights = Weights(args.model_dir)
    config = Config(weights.meta)
    if args.engram != '-':
        weights.open_engram(args.engram)
    elif args.engram_auto and 'per_layer_token_embd.weight' in weights.tensors:
        weights.engramTensor = weights.tensors['per_layer_token_embd.weight']
    engine = Engine(weights, config, use_f64=args.f64)
    if args.comp_synthetic:
        probe_compressor(engine, [2, 20])
        return 0
    layer_count = min(args.layers, config.layers)

    print('model_dir=%s shards=%d tensors=%d layers=%d tokens=%s engram=%s'
          % (args.model_dir, len(weights.shards), len(weights.tensors), layer_count,
             args.tokens, 'on' if weights.engramTensor is not None else 'off'))

    records = {}
    logit_records = {}
    for pos, token in enumerate(args.tokens):
        history = args.tokens[:pos]
        layer_records = {}

        def callback(layer, streams, store=layer_records):
            store[layer] = stream_metrics(streams)

        step_started = time.time()
        logits = engine.step(token, history, pos, layer_count, callback)
        elapsed = time.time() - step_started
        records[pos] = layer_records
        best = int(np.argmax(logits))
        order = np.argsort(-logits)[:5]
        logit_records[pos] = {
            'token': token,
            'argmax': best,
            'logit': float(logits[best]),
            'norm': math.sqrt(float(np.dot(logits.astype(np.float64),
                                           logits.astype(np.float64)))),
            'top5': [[int(index), float(logits[index])] for index in order],
        }
        print('pos=%d token=%d argmax=%d logit=%.6f logits_norm=%.6f elapsed=%.1fs'
              % (pos, token, best, logits[best], logit_records[pos]['norm'], elapsed))
        for stream in range(HC):
            norm, first = layer_records[layer_count - 1][stream]
            print('pos=%d token=%d layer=%d stream%d norm=%.9f first=%.9f'
                  % (pos, token, layer_count - 1, stream, norm, first))
        if args.trace:
            for layer in sorted(layer_records):
                parts = ['%.6f/%.6f' % item for item in layer_records[layer]]
                print('pos=%d layer=%02d streams %s' % (pos, layer, ' '.join(parts)))
        if args.comp_probe:
            for layer in range(layer_count):
                layer_state = engine.state.layers[layer]
                if not layer_state.comp:
                    continue
                row = layer_state.comp[-1]
                values = np.asarray(row.kv, np.float64)
                print('pos=%d layer=%d comp=%d pending=%d start=%d end=%d norm=%.9f '
                      'first=%.9f %.9f %.9f %.9f'
                      % (pos, layer, len(layer_state.comp), len(layer_state.pendingKv),
                         layer_state.pendingStart, row.endPos,
                         math.sqrt(float(np.dot(values, values))), row.kv[0], row.kv[1],
                         row.kv[2], row.kv[3]))

    total = time.time() - started
    print('elapsed=%.1fs' % total)

    if args.json_out:
        payload = {
            'model_dir': args.model_dir,
            'engram': args.engram,
            'layers': layer_count,
            'tokens': args.tokens,
            'logits': {str(k): v for k, v in logit_records.items()},
            'streams': {str(k): {str(layer): [list(item) for item in records[k][layer]]
                                 for layer in records[k]} for k in records},
        }
        with open(args.json_out, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
        print('json_out=%s' % args.json_out)

    return compare_reports(args, records, logit_records)


def load_records(path):
    """从JSON文件恢复范数与logits记录。"""
    with open(path, 'r', encoding='utf-8') as handle:
        payload = json.load(handle)
    records = {}
    for pos, layers in payload['streams'].items():
        records[int(pos)] = {int(layer): [tuple(value) for value in streams]
                             for layer, streams in layers.items()}
    logit_records = {int(pos): value for pos, value in payload['logits'].items()}
    return records, logit_records


def compare_reports(args, records, logit_records):
    """对照C++输出并打印最大绝对差。"""
    max_diff = 0.0
    if args.cpp_layers:
        reference = parse_cpp_layers(args.cpp_layers)
        print('[compare] layers file=%s entries=%d' % (args.cpp_layers, len(reference)))
        for (layer, stream), (norm, first) in sorted(reference.items()):
            if 0 not in records or layer not in records[0]:
                print('  layer%d stream%d missing in python' % (layer, stream))
                continue
            py_norm, py_first = records[0][layer][stream]
            diff_norm = abs(py_norm - norm)
            diff_first = abs(py_first - first)
            max_diff = max(max_diff, diff_norm, diff_first)
            print('  layer%d stream%d norm cpp=%.9f py=%.9f diff=%.3e | first cpp=%.9f '
                  'py=%.9f diff=%.3e'
                  % (layer, stream, norm, py_norm, diff_norm, first, py_first, diff_first))
    if args.cpp_seq:
        reference = parse_cpp_seq(args.cpp_seq)
        print('[compare] seq file=%s entries=%d' % (args.cpp_seq, len(reference)))
        for pos in sorted(reference):
            if pos not in logit_records:
                print('  pos=%d missing in python' % pos)
                continue
            token, argmax, logit = reference[pos]
            mine = logit_records[pos]
            diff_logit = abs(mine['logit'] - logit)
            max_diff = max(max_diff, diff_logit)
            print('  pos=%d token=%d argmax cpp=%d py=%d %s | logit cpp=%.6f py=%.6f diff=%.3e'
                  % (pos, token, argmax, mine['argmax'],
                     'match' if argmax == mine['argmax'] else 'MISMATCH', logit,
                     mine['logit'], diff_logit))
    if args.cpp_layers or args.cpp_seq:
        print('max_abs_diff=%.6e' % max_diff)
    return 0


if __name__ == '__main__':
    sys.exit(main())
