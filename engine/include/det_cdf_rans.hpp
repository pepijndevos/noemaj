#pragma once
// Exact 24-bit integer CDF builder (TOTAL = 1 << 24, MIN_PROB = 1, remainder -> lowest-index argmax)
// + 256-bucket lookup + 64-bit state / 32-bit renorm rANS encoder (LIFO) & decoder (forward).

#include "det_math.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace det {

constexpr uint32_t CDF_BITS = 24U;
constexpr uint32_t CDF_TOTAL = 1U << CDF_BITS; // 16,777,216
constexpr uint32_t CDF_MASK = CDF_TOTAL - 1U;
constexpr uint32_t CDF_BUCKETS = 256U;

struct Cdf24 {
    int32_t vocab_size = 0;
    std::vector<uint32_t> freq;       // [V], freq[v] >= 1, sum == CDF_TOTAL
    std::vector<uint32_t> cdf;        // [V + 1], cdf[0] == 0, cdf[V] == CDF_TOTAL
    std::vector<float> probs_buf;     // reusable scratch [V] (zero heap churn per token)
    uint32_t bucket_start[CDF_BUCKETS + 1]{}; // token index boundaries for 256 coarse buckets

    void build_from_logits(const float * logits, int32_t V) {
        if (V <= 0 || static_cast<uint32_t>(V) >= CDF_TOTAL) {
            throw std::runtime_error("Invalid vocab size for 24-bit CDF");
        }
        vocab_size = V;
        freq.resize(V);
        cdf.resize(static_cast<size_t>(V) + 1U);
        probs_buf.resize(V);

        // 1. Find max logit & lowest-index argmax (strict >)
        float max_v = logits[0];
        int32_t argmax = 0;
        for (int32_t v = 1; v < V; ++v) {
            if (logits[v] > max_v) {
                max_v = logits[v];
                argmax = v;
            }
        }

        // 2. Pure-integer declared_exp_q32 + deterministic 256-chunk tree sum (0-bit identical on CPU & GPU!)
        float * probs = probs_buf.data();
        float chunk_sums[CDF_BUCKETS];
        for (uint32_t b = 0; b < CDF_BUCKETS; ++b) {
            const int32_t v0 = static_cast<int32_t>((uint64_t(b) * uint64_t(V)) / CDF_BUCKETS);
            const int32_t v1 = static_cast<int32_t>((uint64_t(b + 1U) * uint64_t(V)) / CDF_BUCKETS);
            float cs = 0.0f;
            for (int32_t v = v0; v < v1; ++v) {
                const float p = declared_exp_q32(logits[v] - max_v);
                probs[v] = p;
                cs = cs + p;
            }
            chunk_sums[b] = cs;
        }
        float sum_p = 0.0f;
        for (uint32_t b = 0; b < CDF_BUCKETS; ++b) {
            sum_p = sum_p + chunk_sums[b];
        }

        // 3. Scale into avail = CDF_TOTAL - V, floor to uint32 + 1
        const uint32_t avail = CDF_TOTAL - static_cast<uint32_t>(V);
        const float avail_f = static_cast<float>(avail);
        uint64_t sum_freq = 0;
        for (int32_t v = 0; v < V; ++v) {
            const float scaled = (probs[v] / sum_p) * avail_f;
            uint32_t extra = 0;
            if (scaled > 0.0f) {
                const uint32_t fl = static_cast<uint32_t>(scaled);
                extra = fl > avail ? avail : fl;
            }
            const uint32_t f = 1U + extra;
            freq[v] = f;
            sum_freq += f;
        }

        // 4. Absorb exact remainder into lowest-index argmax
        if (sum_freq <= CDF_TOTAL) {
            freq[argmax] += static_cast<uint32_t>(CDF_TOTAL - sum_freq);
        } else {
            uint64_t excess = sum_freq - CDF_TOTAL;
            if (freq[argmax] > 1U + excess) {
                freq[argmax] -= static_cast<uint32_t>(excess);
            } else {
                // Fallback deterministic trim from lowest index with freq > 1
                for (int32_t v = 0; v < V && excess > 0; ++v) {
                    if (freq[v] > 1U) {
                        const uint64_t take = std::min<uint64_t>(excess, freq[v] - 1U);
                        freq[v] -= static_cast<uint32_t>(take);
                        excess -= take;
                    }
                }
            }
        }

        // 5. Prefix sums + 256 coarse bucket boundaries
        uint32_t acc = 0;
        for (int32_t v = 0; v < V; ++v) {
            cdf[v] = acc;
            acc += freq[v];
        }
        cdf[V] = acc; // == CDF_TOTAL

        for (uint32_t b = 0; b <= CDF_BUCKETS; ++b) {
            bucket_start[b] = static_cast<uint32_t>((uint64_t(b) * uint64_t(V)) / CDF_BUCKETS);
        }
    }

    // Locate symbol with cdf[sym] <= slot < cdf[sym + 1] via 2-level coarse bucket + binary search.
    int32_t lookup(uint32_t slot) const {
        // Binary search 256 buckets (8 steps)
        uint32_t blo = 0, bhi = CDF_BUCKETS;
        while (blo + 1U < bhi) {
            const uint32_t mid = (blo + bhi) >> 1U;
            if (cdf[bucket_start[mid]] <= slot) blo = mid;
            else bhi = mid;
        }
        // Binary search within bucket [lo, hi) (~125..600 elements -> 7..9 steps)
        uint32_t lo = bucket_start[blo];
        uint32_t hi = bucket_start[blo + 1U];
        while (lo + 1U < hi) {
            const uint32_t mid = (lo + hi) >> 1U;
            if (cdf[mid] <= slot) lo = mid;
            else hi = mid;
        }
        return static_cast<int32_t>(lo);
    }
};

struct RansSymbol {
    uint32_t low;
    uint32_t freq;
};

// 64-bit state, 32-bit renorm rANS for 24-bit CDFs.
class Rans24 {
public:
    static constexpr uint64_t RANS_L = 1ULL << 31U;

    // Encode a block of (low, freq) symbols in reverse (LIFO) so decode runs strictly forward.
    // Returns serialized little-endian bytes: [final_state: 8 bytes] [words in decode order: 4*N bytes].
    static std::vector<uint8_t> encode_block(const std::vector<RansSymbol> & syms) {
        uint64_t x = RANS_L;
        std::vector<uint32_t> rev_words;
        rev_words.reserve(syms.size());

        for (size_t i = syms.size(); i > 0; --i) {
            const uint32_t low = syms[i - 1].low;
            const uint32_t freq = syms[i - 1].freq;
            const uint64_t x_max = (uint64_t(freq) << (31U - CDF_BITS + 32U)); // freq * 2^39
            if (x >= x_max) {
                rev_words.push_back(static_cast<uint32_t>(x & 0xFFFFFFFFULL));
                x >>= 32U;
            }
            x = ((x / freq) << CDF_BITS) + (x % freq) + low;
        }

        std::vector<uint8_t> out;
        out.resize(8U + rev_words.size() * 4U);
        // Write 64-bit final state (little-endian)
        for (int b = 0; b < 8; ++b) {
            out[b] = static_cast<uint8_t>((x >> (8 * b)) & 0xFFU);
        }
        // Write renorm words reversed so decoder reads forward
        size_t off = 8U;
        for (size_t i = rev_words.size(); i > 0; --i) {
            const uint32_t w = rev_words[i - 1];
            out[off + 0] = static_cast<uint8_t>(w & 0xFFU);
            out[off + 1] = static_cast<uint8_t>((w >> 8U) & 0xFFU);
            out[off + 2] = static_cast<uint8_t>((w >> 16U) & 0xFFU);
            out[off + 3] = static_cast<uint8_t>((w >> 24U) & 0xFFU);
            off += 4U;
        }
        return out;
    }

    struct Decoder {
        uint64_t x = 0;
        const uint8_t * ptr = nullptr;
        const uint8_t * end = nullptr;

        void init(const uint8_t * data, size_t len) {
            if (len < 8U) throw std::runtime_error("rANS stream truncated");
            x = 0;
            for (int b = 0; b < 8; ++b) {
                x |= uint64_t(data[b]) << (8 * b);
            }
            ptr = data + 8U;
            end = data + len;
        }

        uint32_t peek_slot() const {
            return static_cast<uint32_t>(x & CDF_MASK);
        }

        void advance(uint32_t low, uint32_t freq) {
            const uint32_t slot = static_cast<uint32_t>(x & CDF_MASK);
            x = uint64_t(freq) * (x >> CDF_BITS) + (slot - low);
            if (x < RANS_L && ptr + 4U <= end) {
                const uint32_t w = uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8U) |
                                   (uint32_t(ptr[2]) << 16U) | (uint32_t(ptr[3]) << 24U);
                ptr += 4U;
                x = (x << 32U) | w;
            }
        }
    };
};

} // namespace det
