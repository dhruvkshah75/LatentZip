// Range coder: turns symbols plus their probabilities into bytes, close to -log2(p) bits per symbol.
//
// Each symbol is given as (cum_lo, freq, total): the symbol owns the slice [cum_lo, cum_lo + freq) of a
// table that sums to total. total must be <= 2^16 and every freq >= 1. The decoder must be given the
// same table for each symbol as the encoder had.
//
// State: low (where the current interval starts) and range (its width), 32-bit. Each symbol narrows the
// interval to its slice; whenever range drops below 2^24 the top byte of low is final, so it is written
// out and both are shifted left by 8 (byte-wise renormalisation). low is kept in 64 bits so a carry
// out of the 32-bit window can still reach bytes already decided (cache + pending 0xFF bytes).
#pragma once
#include <cstdint>
#include <vector>

class RangeEncoder {
public:
    void encode(uint32_t cum_lo, uint32_t freq, uint32_t total);
    std::vector<uint8_t> finish();  // flush the last bytes and return the whole stream

private:
    void shift_low();
    uint64_t low_ = 0;
    uint32_t range_ = 0xFFFFFFFFu;
    uint8_t cache_ = 0;           // last byte not yet written: a carry may still add 1 to it
    uint64_t cache_size_ = 1;     // cache_ plus the 0xFF bytes behind it that a carry would turn to 0x00
    std::vector<uint8_t> out_;
};

class RangeDecoder {
public:
    RangeDecoder(const uint8_t* data, size_t size);
    uint32_t target(uint32_t total);                 // value in [0, total): find the symbol whose slice holds it
    void decode(uint32_t cum_lo, uint32_t freq);     // then remove that symbol (same table as target())

private:
    uint8_t next_byte() { return pos_ < size_ ? data_[pos_++] : 0; }
    const uint8_t* data_;
    size_t size_, pos_ = 0;
    uint32_t code_ = 0, range_ = 0xFFFFFFFFu, r_ = 0;
};
