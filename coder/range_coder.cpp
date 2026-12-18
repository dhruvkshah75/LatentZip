#include "range_coder.h"

#include <algorithm>

static constexpr uint32_t kTop = 1u << 24;  // renormalise when range < 2^24; with total <= 2^16, range / total >= 256

void RangeEncoder::encode(uint32_t cum_lo, uint32_t freq, uint32_t total) {
    uint32_t r = range_ / total;
    low_ += uint64_t(r) * cum_lo;
    range_ = r * freq;
    while (range_ < kTop) {
        range_ <<= 8;
        shift_low();
    }
}

void RangeEncoder::shift_low() {
    // Top byte of the 32-bit window is final unless it is 0xFF (a later carry could still bump it).
    if (uint32_t(low_) < 0xFF000000u || (low_ >> 32) != 0) {
        uint8_t carry = uint8_t(low_ >> 32), byte = cache_;
        do {
            out_.push_back(uint8_t(byte + carry));
            byte = 0xFF;
        } while (--cache_size_ != 0);
        cache_ = uint8_t(uint32_t(low_) >> 24);
    }
    cache_size_++;
    low_ = (low_ & 0x00FFFFFFu) << 8;
}

std::vector<uint8_t> RangeEncoder::finish() {
    for (int i = 0; i < 5; i++) shift_low();
    return std::move(out_);
}

RangeDecoder::RangeDecoder(const uint8_t* data, size_t size) : data_(data), size_(size) {
    for (int i = 0; i < 5; i++) code_ = (code_ << 8) | next_byte();  // first byte is the encoder's initial cache (0)
}

uint32_t RangeDecoder::target(uint32_t total) {
    r_ = range_ / total;
    return std::min(code_ / r_, total - 1);
}

void RangeDecoder::decode(uint32_t cum_lo, uint32_t freq) {
    code_ -= r_ * cum_lo;
    range_ = r_ * freq;
    while (range_ < kTop) {
        code_ = (code_ << 8) | next_byte();
        range_ <<= 8;
    }
}

// ---- Day 10: many tables, one chosen per value ----

// Bypass code for an escaped value: d >= 0 is how far it lies outside the table (odd: below, even: above).
// d + 1 has m bits (1..33); send m - 1 as one of 64 equally likely symbols, then the m - 1 bits under the
// leading 1 in chunks of at most 16 bits, each chunk equally likely. Cost: 6 + m - 1 bits.
static void encode_bypass(RangeEncoder& enc, uint64_t d) {
    uint64_t x = d + 1;
    int m = 64 - __builtin_clzll(x);
    enc.encode(m - 1, 1, 64);
    for (int left = m - 1; left > 0;) {
        int k = std::min(left, 16);
        left -= k;
        enc.encode(uint32_t((x >> left) & ((1u << k) - 1)), 1, 1u << k);
    }
}

static uint64_t decode_bypass(RangeDecoder& dec) {
    int m = int(dec.target(64)) + 1;
    dec.decode(m - 1, 1);
    uint64_t x = 1;
    for (int left = m - 1; left > 0;) {
        int k = std::min(left, 16);
        left -= k;
        uint32_t bits = dec.target(1u << k);
        dec.decode(bits, 1);
        x = (x << k) | bits;
    }
    return x - 1;
}

std::vector<uint8_t> encode_with_tables(const std::vector<int32_t>& values, const std::vector<int32_t>& indexes,
                                        const std::vector<CdfTable>& tables) {
    RangeEncoder enc;
    for (size_t i = 0; i < values.size(); i++) {
        const CdfTable& t = tables.at(indexes.at(i));
        int64_t n = int64_t(t.cdf.size()) - 2, j = int64_t(values[i]) - t.offset;
        uint32_t total = t.cdf.back();
        if (j >= 0 && j < n) {
            enc.encode(t.cdf[j], t.cdf[j + 1] - t.cdf[j], total);
        } else {
            enc.encode(t.cdf[n], t.cdf[n + 1] - t.cdf[n], total);  // escape slot
            encode_bypass(enc, j < 0 ? uint64_t(-j) * 2 - 1 : uint64_t(j - n) * 2);
        }
    }
    return enc.finish();
}

std::vector<int32_t> decode_with_tables(const std::vector<uint8_t>& bytes, const std::vector<int32_t>& indexes,
                                        const std::vector<CdfTable>& tables) {
    RangeDecoder dec(bytes.data(), bytes.size());
    std::vector<int32_t> values(indexes.size());
    for (size_t i = 0; i < indexes.size(); i++) {
        const CdfTable& t = tables.at(indexes[i]);
        int64_t n = int64_t(t.cdf.size()) - 2;
        uint32_t target = dec.target(t.cdf.back());
        int64_t j = std::upper_bound(t.cdf.begin(), t.cdf.end(), target) - t.cdf.begin() - 1;  // slot holding target
        dec.decode(t.cdf[j], t.cdf[j + 1] - t.cdf[j]);
        if (j < n) {
            values[i] = int32_t(t.offset + j);
        } else {
            uint64_t d = decode_bypass(dec);
            values[i] = int32_t(d % 2 ? int64_t(t.offset) - int64_t((d + 1) / 2) : int64_t(t.offset) + n + int64_t(d / 2));
        }
    }
    return values;
}
