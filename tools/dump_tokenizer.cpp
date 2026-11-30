/**
 * 导出GGUF分词器词表与合并表。
 */
#include "core/gguf.h"

#include <cstdio>
#include <fstream>
#include <string>

namespace {

void write_json_string(std::ofstream& out, const std::string& value) {
    out.put('"');
    for (unsigned char c : value) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out << buf;
                } else {
                    out.put(static_cast<char>(c));
                }
        }
    }
    out.put('"');
}

void write_array(std::ofstream& out, const std::vector<std::string>& values) {
    out.put('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.put(',');
        write_json_string(out, values[i]);
    }
    out.put(']');
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: dump_tokenizer <model.gguf> <out.json>\n");
        return 1;
    }
    gguf::File file;
    file.open(argv[1]);
    const auto tokens = file.get_strings("tokenizer.ggml.tokens");
    const auto merges = file.get_strings("tokenizer.ggml.merges");
    std::ofstream out(argv[2], std::ios::binary);
    out << "{\"tokens\":";
    write_array(out, tokens);
    out << ",\"merges\":";
    write_array(out, merges);
    out << "}\n";
    std::printf("tokens=%zu merges=%zu\n", tokens.size(), merges.size());
    return 0;
}
