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
