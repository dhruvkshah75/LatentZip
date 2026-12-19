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
#include <cstddef>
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

// ---- Day 10: many tables, one chosen per value ----
//
// A table codes the integers offset .. offset + n - 1 plus one escape slot. cdf has n + 2 entries:
// cdf[0] = 0, slot j (value offset + j, or escape when j = n) owns [cdf[j], cdf[j + 1]), cdf[n + 1] = total
// (<= 2^16), and every slot has width >= 1. A value outside the table is coded as escape followed by
// its distance from the table in a bypass code (fixed cost, no table), so any int32 can be stored.
struct CdfTable {
    std::vector<uint32_t> cdf;
    int32_t offset;
};

// values[i] is coded with tables[indexes[i]]. The decoder needs the same indexes and tables.
std::vector<uint8_t> encode_with_tables(const std::vector<int32_t>& values, const std::vector<int32_t>& indexes,
                                        const std::vector<CdfTable>& tables);
std::vector<int32_t> decode_with_tables(const std::vector<uint8_t>& bytes, const std::vector<int32_t>& indexes,
                                        const std::vector<CdfTable>& tables);
