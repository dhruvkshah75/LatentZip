// Round-trip test for the range coder. Build and run:
//   g++ -O2 -std=c++17 coder/range_coder.cpp coder/test_range_coder.cpp -o build/test_range_coder && build/test_range_coder
// Exit code 0 = every case decodes exactly and the skewed table's size is within 1% of its entropy.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "range_coder.h"

// Encode n symbols drawn from freqs, decode them back. Returns false on any mismatch.
static bool round_trip(const char* name, const std::vector<uint32_t>& freqs, size_t n, bool check_size) {
    std::vector<uint32_t> cum{0};
    for (uint32_t f : freqs) cum.push_back(cum.back() + f);
    uint32_t total = cum.back();

    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> pick(0, total - 1);
    std::vector<uint32_t> symbols(n);
    for (auto& s : symbols) s = uint32_t(std::upper_bound(cum.begin(), cum.end(), pick(rng)) - cum.begin() - 1);

    RangeEncoder enc;
    for (uint32_t s : symbols) enc.encode(cum[s], freqs[s], total);
    std::vector<uint8_t> bytes = enc.finish();

    RangeDecoder dec(bytes.data(), bytes.size());
    for (size_t i = 0; i < n; i++) {
        uint32_t t = dec.target(total);
        uint32_t s = uint32_t(std::upper_bound(cum.begin(), cum.end(), t) - cum.begin() - 1);
        if (s != symbols[i]) {
            std::printf("%s: FAIL, symbol %zu decoded as %u, expected %u\n", name, i, s, symbols[i]);
            return false;
        }
        dec.decode(cum[s], freqs[s]);
    }

    double entropy_bits = 0;  // entropy of the table, times n
    for (uint32_t f : freqs) entropy_bits -= double(f) / total * std::log2(double(f) / total);
    entropy_bits *= n;
    double ratio = bytes.size() * 8 / entropy_bits;
    bool ok = !check_size || ratio <= 1.01;
    std::printf("%s: %zu symbols -> %zu bytes, entropy %.0f bytes, size / entropy = %.4f %s\n", name, n,
                bytes.size(), entropy_bits / 8, ratio, ok ? "OK" : "FAIL (over 1%)");
    return ok;
}

int main() {
    bool ok = true;

    std::vector<uint32_t> skewed(32);  // geometric: each symbol about 0.7x as likely as the one before, total 2^16
    uint32_t sum = 0;
    for (int i = 0; i < 32; i++) sum += skewed[i] = std::max(1.0, 20000 * std::pow(0.7, i));
    skewed[0] += 65536 - sum;
    ok &= round_trip("skewed (32 symbols)", skewed, 1000000, true);

    std::vector<uint32_t> extreme{65535, 1};  // long runs of the likely symbol: many 0xFF bytes and carries
    ok &= round_trip("extreme (65535 : 1)", extreme, 1000000, false);

    ok &= round_trip("uniform bytes", std::vector<uint32_t>(256, 1), 100000, true);
    ok &= round_trip("single symbol", skewed, 1, false);

    std::printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}
