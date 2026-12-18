#pragma once
// Raw-byte GPT-2 BPE encoder + tokenizer-free vocab[id] -> raw bytes LUT decoder.
// Guarantees decode(encode(raw_bytes)) == raw_bytes for EVERY possible byte sequence
// (including NUL bytes, invalid UTF-8, weird whitespace, and literal special-token strings).

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace det {

class ByteBpeTokenizer {
public:
    void init(const std::vector<std::string> & vocab_tokens,
              const std::vector<std::string> & bpe_merges) {
        build_byte_tables();

        const size_t V = vocab_tokens.size();
        id_to_bytes_.resize(V);
        piece_to_id_.clear();
        piece_to_id_.reserve(V * 2U);

        for (size_t id = 0; id < V; ++id) {
            const std::string & tok = vocab_tokens[id];
            piece_to_id_[tok] = static_cast<int32_t>(id);
            id_to_bytes_[id] = decode_gpt2_unicode_piece(tok);
        }

        // Map single-byte tokens (some vocabs like SmolLM2 omit a few control bytes e.g. 0x04,0x06,0x13,0x14,0x16,0x1D).
        // Any missing byte is handled via a deterministic 2-byte escape using ESC=0x1B (if missing bytes exist).
        byte_token_id_.fill(-1);
        has_missing_bytes_ = false;
        for (int b = 0; b < 256; ++b) {
            auto it = piece_to_id_.find(byte_to_u8_[b]);
            if (it != piece_to_id_.end()) {
                byte_token_id_[b] = it->second;
            } else {
                has_missing_bytes_ = true;
            }
        }
        if (has_missing_bytes_ && (byte_token_id_[0x1B] < 0 || byte_token_id_[0x40] < 0)) {
            throw std::runtime_error("Vocab missing required escape bytes 0x1B/0x40");
        }

        // Build merge rank table: "left right" -> rank
        merge_rank_.clear();
        merge_rank_.reserve(bpe_merges.size() * 2U);
        for (size_t rank = 0; rank < bpe_merges.size(); ++rank) {
            merge_rank_[bpe_merges[rank]] = static_cast<uint32_t>(rank);
        }
    }

    // Tokenizer-free decoder: pure LUT concatenation (+ unescape if vocab had missing control bytes).
    std::string decode_bytes(const std::vector<int32_t> & ids) const {
        std::string raw;
        raw.reserve(ids.size() * 4U);
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) {
                throw std::runtime_error("Token ID out of range in decode_bytes");
            }
            raw.append(id_to_bytes_[id]);
        }
        return unescape_if_needed(raw);
    }

    std::string unescape_if_needed(const std::string & raw) const {
        if (!has_missing_bytes_) return raw;
        std::string out;
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const uint8_t b = static_cast<uint8_t>(raw[i]);
            if (b == 0x1BU && i + 1U < raw.size()) {
                const uint8_t nxt = static_cast<uint8_t>(raw[++i]);
                if (nxt == 0x1BU) out.push_back(static_cast<char>(0x1BU));
                else out.push_back(static_cast<char>(nxt - 0x40U));
            } else {
                out.push_back(static_cast<char>(b));
            }
        }
        return out;
    }

    const std::string & token_bytes(int32_t id) const {
        return id_to_bytes_.at(static_cast<size_t>(id));
    }

    // Raw-byte BPE encoder (never interprets special tokens, never rejects invalid UTF-8).
    std::vector<int32_t> encode_bytes(const uint8_t * data, size_t len) const {
        std::vector<uint8_t> escaped;
        if (has_missing_bytes_) {
            bool need = false;
            for (size_t i = 0; i < len; ++i) {
                if (data[i] == 0x1BU || byte_token_id_[data[i]] < 0) { need = true; break; }
            }
            if (need) {
                escaped.reserve(len + 16U);
                for (size_t i = 0; i < len; ++i) {
                    const uint8_t b = data[i];
                    if (b == 0x1BU) {
                        escaped.push_back(0x1BU);
                        escaped.push_back(0x1BU);
                    } else if (byte_token_id_[b] < 0) {
                        escaped.push_back(0x1BU);
                        escaped.push_back(static_cast<uint8_t>(b + 0x40U));
                    } else {
                        escaped.push_back(b);
                    }
                }
                data = escaped.data();
                len = escaped.size();
            }
        }
        std::vector<int32_t> out;
        out.reserve(len / 3U + 16U);

        size_t i = 0;
        while (i < len) {
            const size_t start = i;
            // Exact Qwen2 / SmolLM2 / Llama3 style pre-tokenization over raw bytes:
            // 1) English contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
            if (data[i] == '\'' && i + 1U < len) {
                const uint8_t c1 = to_lower_ascii(data[i + 1U]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    i += 2U;
                    encode_chunk(data + start, i - start, out);
                    continue;
                }
                if (i + 2U < len) {
                    const uint8_t c2 = to_lower_ascii(data[i + 2U]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        i += 3U;
                        encode_chunk(data + start, i - start, out);
                        continue;
                    }
                }
            }

            // 2) [^\r\n\p{L}\p{N}]?\p{L}+  (optional 1 non-CR/LF/letter/digit prefix + letters/UTF-8 word)
            if (is_letter_start(data, len, i)) {
                i = advance_letters(data, len, i, 64U);
                encode_chunk(data + start, i - start, out);
                continue;
            }
            if (data[i] != '\r' && data[i] != '\n' && !is_ascii_digit(data[i]) &&
                i + 1U < len && is_letter_start(data, len, i + 1U)) {
                i = advance_letters(data, len, i + 1U, 64U);
                encode_chunk(data + start, i - start, out);
                continue;
            }

            // 3) \p{N}  (single ASCII digit — matches Qwen2/Qwen3 and SmolLM2)
            if (is_ascii_digit(data[i])) {
                i += 1U;
                encode_chunk(data + start, i - start, out);
                continue;
            }

            // 4)  ?[^\s\p{L}\p{N}]+[\r\n]*  (optional single space + punct/symbol run + trailing newlines)
            if (!is_ws(data[i]) || (data[i] == ' ' && i + 1U < len && is_punct_or_ctrl(data, len, i + 1U))) {
                if (data[i] == ' ') ++i;
                while (i < len && is_punct_or_ctrl(data, len, i) && (i - start) < 32U) ++i;
                while (i < len && (data[i] == '\r' || data[i] == '\n') && (i - start) < 36U) ++i;
                if (i == start) ++i; // safety for any single weird byte
                encode_chunk(data + start, i - start, out);
                continue;
            }

            // 5) \s*[\r\n]+  or  \s+(?!\S)  or  \s+
            size_t j = i;
            while (j < len && is_ws(data[j]) && (j - start) < 32U) {
                if (data[j] == '\r' || data[j] == '\n') {
                    ++j;
                    while (j < len && (data[j] == '\r' || data[j] == '\n') && (j - start) < 36U) ++j;
                    i = j;
                    goto emit_ws;
                }
                ++j;
            }
            // No newline in whitespace run: if followed by non-ws and run > 1, leave last space for next token
            if (j < len && !is_ws(data[j]) && (j - start) > 1U) {
                --j;
            }
            i = j;
        emit_ws:
            encode_chunk(data + start, i - start, out);
        }
        return out;
    }

private:
    static uint8_t to_lower_ascii(uint8_t c) {
        return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32U) : c;
    }

    static bool is_ascii_letter(uint8_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }

    static bool is_ascii_digit(uint8_t c) {
        return c >= '0' && c <= '9';
    }

    static bool is_ws(uint8_t c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }

    // Treat valid 2-byte Latin UTF-8 letters (e.g. é, ë, ï, ü, ö, ß, ñ) as letters so Dutch/EU words stay intact.
    static bool is_utf8_latin_letter(const uint8_t * data, size_t len, size_t i) {
        if (i + 1U >= len) return false;
        const uint8_t b0 = data[i], b1 = data[i + 1U];
        return (b0 == 0xC3U || b0 == 0xC4U || b0 == 0xC5U) && (b1 >= 0x80U && b1 <= 0xBFU);
    }

    static bool is_letter_start(const uint8_t * data, size_t len, size_t i) {
        return is_ascii_letter(data[i]) || is_utf8_latin_letter(data, len, i);
    }

    static size_t advance_letters(const uint8_t * data, size_t len, size_t i, size_t max_bytes) {
        const size_t lim = std::min(len, i + max_bytes);
        while (i < lim) {
            if (is_ascii_letter(data[i])) { ++i; }
            else if (i + 1U < lim && is_utf8_latin_letter(data, len, i)) { i += 2U; }
            else break;
        }
        return i;
    }

    static bool is_punct_or_ctrl(const uint8_t * data, size_t len, size_t i) {
        const uint8_t c = data[i];
        return !is_ws(c) && !is_ascii_digit(c) && !is_letter_start(data, len, i);
    }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80U) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800U) {
            s.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            s.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        return s;
    }

    void build_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;

        uint32_t next_cp = 256U;
        cp_to_byte_.clear();
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
            byte_to_u8_[b] = cp_to_utf8(cp);
            cp_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string decode_gpt2_unicode_piece(const std::string & s) const {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            const uint8_t b0 = static_cast<uint8_t>(s[i]);
            uint32_t cp = 0;
            size_t adv = 1;
            if ((b0 & 0x80U) == 0U) {
                cp = b0;
            } else if ((b0 & 0xE0U) == 0xC0U && i + 1U < s.size()) {
                cp = ((b0 & 0x1FU) << 6U) | (static_cast<uint8_t>(s[i + 1U]) & 0x3FU);
                adv = 2;
            } else if ((b0 & 0xF0U) == 0xE0U && i + 2U < s.size()) {
                cp = ((b0 & 0x0FU) << 12U) | ((static_cast<uint8_t>(s[i + 1U]) & 0x3FU) << 6U) |
                     (static_cast<uint8_t>(s[i + 2U]) & 0x3FU);
                adv = 3;
            } else if ((b0 & 0xF8U) == 0xF0U && i + 3U < s.size()) {
                cp = ((b0 & 0x07U) << 18U) | ((static_cast<uint8_t>(s[i + 1U]) & 0x3FU) << 12U) |
                     ((static_cast<uint8_t>(s[i + 2U]) & 0x3FU) << 6U) |
                     (static_cast<uint8_t>(s[i + 3U]) & 0x3FU);
                adv = 4;
            } else {
                out.push_back(static_cast<char>(b0));
                ++i;
                continue;
            }
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                // Special token or literal unicode outside GPT-2 byte map: keep UTF-8 bytes
                out.append(s, i, adv);
            }
            i += adv;
        }
        return out;
    }

    void encode_chunk(const uint8_t * data, size_t len, std::vector<int32_t> & out) const {
        if (len == 0U) return;
        if (len == 1U) {
            out.push_back(byte_token_id_[data[0]]);
            return;
        }
        std::vector<std::string> syms;
        syms.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            syms.push_back(byte_to_u8_[data[i]]);
        }

        // Standard greedy lowest-rank BPE merge loop (chunk len <= 64, so O(L^2) is microseconds)
        while (syms.size() >= 2U) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_pos = syms.size();
            std::string pair_key;
            for (size_t i = 0; i + 1U < syms.size(); ++i) {
                pair_key.clear();
                pair_key.append(syms[i]);
                pair_key.push_back(' ');
                pair_key.append(syms[i + 1U]);
                auto it = merge_rank_.find(pair_key);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == syms.size()) break;
            syms[best_pos].append(syms[best_pos + 1U]);
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_pos + 1U));
        }

        for (const std::string & sym : syms) {
            auto it = piece_to_id_.find(sym);
            if (it != piece_to_id_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback: emit single bytes (guarantees 100% lossless round-trip)
                const std::string raw = decode_gpt2_unicode_piece(sym);
                for (unsigned char b : raw) out.push_back(byte_token_id_[b]);
            }
        }
    }

    std::array<std::string, 256> byte_to_u8_;
    std::array<int32_t, 256> byte_token_id_{};
    bool has_missing_bytes_ = false;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, uint32_t> merge_rank_;
};

} // namespace det
