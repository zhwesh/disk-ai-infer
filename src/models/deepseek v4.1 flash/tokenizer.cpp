/**
 * DeepSeek-V4.1 GGUF分词器实现。
 */
#include "models/deepseek v4.1 flash/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace dsv41 {
namespace {

/**
 * UTF-8码点解码。
 * @param text 输入文本
 * @param offset 当前偏移
 * @param cp 输出码点
 * @returns 当前字符字节数
 */
size_t decode_utf8(const std::string& text, size_t offset, uint32_t& cp) {
    const unsigned char c = static_cast<unsigned char>(text[offset]);
    if (c < 0x80) {
        cp = c;
        return 1;
    }
    if ((c & 0xE0) == 0xC0 && offset + 1 < text.size()) {
        cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(text[offset + 1]) & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && offset + 2 < text.size()) {
        cp = ((c & 0x0F) << 12) |
             ((static_cast<unsigned char>(text[offset + 1]) & 0x3F) << 6) |
             (static_cast<unsigned char>(text[offset + 2]) & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && offset + 3 < text.size()) {
        cp = ((c & 0x07) << 18) |
             ((static_cast<unsigned char>(text[offset + 1]) & 0x3F) << 12) |
             ((static_cast<unsigned char>(text[offset + 2]) & 0x3F) << 6) |
             (static_cast<unsigned char>(text[offset + 3]) & 0x3F);
        return 4;
    }
    cp = c;
    return 1;
}

/**
 * UTF-8码点编码。
 * @param cp 码点
 * @returns UTF-8字符串
 */
std::string encode_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

/**
 * 判断码点是否为空白。
 */
bool is_space(uint32_t cp) {
    return cp == ' ' || cp == '\n' || cp == '\r' || cp == '\t';
}

/**
 * 判断码点是否为ASCII字母或数字。
 */
bool is_ascii_alpha(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool is_ascii_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

/**
 * 判断非ASCII码点是否为标点。
 */
bool is_unicode_punct(uint32_t cp) {
    return (cp >= 0x3000 && cp <= 0x303F) ||
           (cp >= 0xFF00 && cp <= 0xFFEF) ||
           (cp >= 0x2000 && cp <= 0x206F) ||
           (cp >= 0x2E00 && cp <= 0x2E7F);
}

/**
 * 将原始字节串转换为字节级Unicode符号。
 */
std::vector<std::string> bytes_to_symbols(const std::string& bytes,
                                          const std::unordered_map<uint32_t, uint32_t>& map) {
    std::vector<std::string> out;
    out.reserve(bytes.size());
    for (unsigned char c : bytes) {
        auto it = map.find(c);
        if (it == map.end()) {
            throw std::runtime_error("字节映射缺失");
        }
        out.push_back(encode_utf8(it->second));
    }
    return out;
}

}  // namespace

bool Tokenizer::load(const gguf::File& file) {
    tokens_ = file.get_strings("tokenizer.ggml.tokens");
    const auto merges = file.get_strings("tokenizer.ggml.merges");
    if (tokens_.empty()) {
        return false;
    }
    vocab_.clear();
    ranks_.clear();
    for (size_t i = 0; i < tokens_.size(); ++i) {
        vocab_[tokens_[i]] = static_cast<int>(i);
    }
    for (size_t i = 0; i < merges.size(); ++i) {
        const std::string& merge = merges[i];
        const size_t pos = merge.find(' ');
        if (pos == std::string::npos) {
            return false;
        }
        ranks_[merge.substr(0, pos) + "\n" + merge.substr(pos + 1)] = static_cast<int>(i);
    }
    byteToChar_.clear();
    charToByte_.clear();
    std::vector<uint32_t> bytes;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (printable) {
            bytes.push_back(b);
        }
    }
    std::vector<uint32_t> chars = bytes;
    uint32_t extra = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        if (std::find(bytes.begin(), bytes.end(), b) == bytes.end()) {
            bytes.push_back(b);
            chars.push_back(256 + extra);
            ++extra;
        }
    }
    for (size_t i = 0; i < bytes.size(); ++i) {
        byteToChar_[bytes[i]] = chars[i];
        charToByte_[chars[i]] = static_cast<uint8_t>(bytes[i]);
    }
    return true;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    size_t offset = 0;
    while (offset < text.size()) {
        const size_t start = offset;
        uint32_t cp = 0;
        size_t len = decode_utf8(text, offset, cp);
        bool leadingSpace = false;
        if (cp == ' ') {
            leadingSpace = true;
            offset += len;
            if (offset >= text.size()) {
                break;
            }
            len = decode_utf8(text, offset, cp);
        }
        size_t end = offset + len;
        int kind = 0;
        if (is_space(cp)) {
            kind = 1;
        } else if (is_ascii_alpha(cp) || (cp >= 0x80 && !is_unicode_punct(cp))) {
            kind = 2;
        } else if (is_ascii_digit(cp)) {
            kind = 3;
        } else {
            kind = 4;
        }
        while (end < text.size()) {
            uint32_t next = 0;
            const size_t nlen = decode_utf8(text, end, next);
            int nkind = 0;
            if (is_space(next)) {
                nkind = 1;
            } else if (is_ascii_alpha(next) || (next >= 0x80 && !is_unicode_punct(next))) {
                nkind = 2;
            } else if (is_ascii_digit(next)) {
                nkind = 3;
            } else {
                nkind = 4;
            }
            if (nkind != kind || (kind == 1 && nlen > 0)) {
                break;
            }
            end += nlen;
        }
        std::string chunk = text.substr(start, end - start);
        if (leadingSpace) {
            chunk = " " + text.substr(offset, end - offset);
        }
        const std::string bytes = chunk;
        std::vector<std::string> symbols = bytes_to_symbols(bytes, byteToChar_);
        while (symbols.size() > 1) {
            int bestRank = INT32_MAX;
            size_t best = 0;
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                auto it = ranks_.find(symbols[i] + "\n" + symbols[i + 1]);
                if (it != ranks_.end() && it->second < bestRank) {
                    bestRank = it->second;
                    best = i;
                }
            }
            if (bestRank == INT32_MAX) {
                break;
            }
            symbols[best] += symbols[best + 1];
            symbols.erase(symbols.begin() + best + 1);
        }
        for (const auto& sym : symbols) {
            auto it = vocab_.find(sym);
            if (it == vocab_.end()) {
                throw std::runtime_error("词表缺少token");
            }
            ids.push_back(it->second);
        }
        offset = end;
    }
    return ids;
}

std::string Tokenizer::token_text(int id) const {
    if (id < 0 || id >= static_cast<int>(tokens_.size())) {
        return {};
    }
    return tokens_[id];
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string bytes;
    for (int id : ids) {
        if (id < 0 || id >= static_cast<int>(tokens_.size())) {
            throw std::runtime_error("token编号越界");
        }
        const std::string& token = tokens_[id];
        size_t offset = 0;
        while (offset < token.size()) {
            uint32_t cp = 0;
            const size_t len = decode_utf8(token, offset, cp);
            auto it = charToByte_.find(cp);
            if (it != charToByte_.end()) {
                bytes.push_back(static_cast<char>(it->second));
            } else {
                bytes.append(token, offset, len);
            }
            offset += len;
        }
    }
    return bytes;
}

}  // namespace dsv41
