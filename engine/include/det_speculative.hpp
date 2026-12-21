#pragma once
// Exact speculative decompression proposer (L1-resident n-gram suffix copy proposer).
// Proposes up to K draft tokens from already-decoded history in O(1) time.
// Verification against the deterministic LLM is 100% bit-exact (zero format change).

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace det {

class SuffixCopyProposer {
public:
    static constexpr uint32_t kTableSize = 4096;
    static constexpr uint32_t kTableMask = kTableSize - 1U;
    static constexpr uint32_t kEmpty = 0xFFFFFFFFU;

    void reset(size_t reserve_tokens = 1024) {
        hist_.clear();
        hist_.reserve(reserve_tokens);
        h4_.fill(kEmpty);
        h3_.fill(kEmpty);
        h2_.fill(kEmpty);
    }

    void push(int32_t tok) {
        const uint32_t n = static_cast<uint32_t>(hist_.size());
        // Record that the context ending at index (n - 1) was followed by token at index n.
        if (n >= 2) h2_[hash2(hist_[n - 2], hist_[n - 1])] = n;
        if (n >= 3) h3_[hash3(hist_[n - 3], hist_[n - 2], hist_[n - 1])] = n;
        if (n >= 4) h4_[hash4(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1])] = n;
        hist_.push_back(tok);
    }

    // Propose up to `max_k` draft tokens following the current history.
    // Returns the number of proposed tokens (0 if no suffix match exists).
    int32_t propose(int32_t * draft_out, int32_t max_k) const {
        if (max_k <= 0) return 0;
        const uint32_t n = static_cast<uint32_t>(hist_.size());
        if (n == 0) return 0;

        uint32_t match_pos = kEmpty;
        int32_t cap_k = 0;

        if (n >= 4) {
            const uint32_t p = h4_[hash4(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1])];
            if (p != kEmpty && p >= 4 && p < n &&
                hist_[p - 4] == hist_[n - 4] && hist_[p - 3] == hist_[n - 3] &&
                hist_[p - 2] == hist_[n - 2] && hist_[p - 1] == hist_[n - 1]) {
                match_pos = p;
                cap_k = max_k;
            }
        }
        if (match_pos == kEmpty && n >= 3) {
            const uint32_t p = h3_[hash3(hist_[n - 3], hist_[n - 2], hist_[n - 1])];
            if (p != kEmpty && p >= 3 && p < n &&
                hist_[p - 3] == hist_[n - 3] && hist_[p - 2] == hist_[n - 2] &&
                hist_[p - 1] == hist_[n - 1]) {
                match_pos = p;
                cap_k = std::min<int32_t>(max_k, 7);
            }
        }
        if (match_pos == kEmpty && n >= 2) {
            const uint32_t p = h2_[hash2(hist_[n - 2], hist_[n - 1])];
            if (p != kEmpty && p >= 2 && p < n &&
                hist_[p - 2] == hist_[n - 2] && hist_[p - 1] == hist_[n - 1]) {
                match_pos = p;
                cap_k = std::min<int32_t>(max_k, 3);
            }
        }

        if (match_pos == kEmpty || cap_k <= 0) return 0;

        // Copy up to cap_k tokens starting at match_pos (wrapping period if match_pos + j >= n)
        const uint32_t period = n - match_pos;
        for (int32_t j = 0; j < cap_k; ++j) {
            const uint32_t idx = match_pos + (static_cast<uint32_t>(j) % period);
            draft_out[j] = hist_[idx];
        }
        return cap_k;
    }

private:
    static inline uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7FEB352DU;
        x ^= x >> 15;
        x *= 0x846CA68BU;
        x ^= x >> 16;
        return x;
    }

    static inline uint32_t hash1(int32_t a) {
        return mix32(static_cast<uint32_t>(a)) & kTableMask;
    }
    static inline uint32_t hash2(int32_t a, int32_t b) {
        return mix32(static_cast<uint32_t>(a) ^ (mix32(static_cast<uint32_t>(b)) * 0x9E3779B1U)) & kTableMask;
    }
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t h = mix32(static_cast<uint32_t>(a));
        h = mix32(h ^ static_cast<uint32_t>(b));
        h = mix32(h ^ static_cast<uint32_t>(c));
        return h & kTableMask;
    }
    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint32_t h = mix32(static_cast<uint32_t>(a));
        h = mix32(h ^ static_cast<uint32_t>(b));
        h = mix32(h ^ static_cast<uint32_t>(c));
        h = mix32(h ^ static_cast<uint32_t>(d));
        return h & kTableMask;
    }

    std::vector<int32_t> hist_;
    std::array<uint32_t, kTableSize> h4_{};
    std::array<uint32_t, kTableSize> h3_{};
    std::array<uint32_t, kTableSize> h2_{};
};

} // namespace det
