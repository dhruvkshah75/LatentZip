// LatentZip as one program: no Python, no PyTorch. It reads and writes the same .lz files as latentzip/codec.py.
//
// standalone/build.py appends the ONNX Runtime library and the models to the compiled program:
//     [program][entry data ...][index: u32 count, then (u16 name length, name, u64 offset, u64 size)][u64 index offset]"LZPK"
//
// g_a, h_a and g_s run in ONNX Runtime. h_s is written out below in double precision: encoder and decoder must get
// the same result on every machine (codec.py, "Determinism"), so it must be built without -ffast-math and with
// -ffp-contract=off, and every output channel is summed in one fixed order.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#define ORT_API_MANUAL_INIT  // the library is inside this file, so it is loaded at run time
#include <onnxruntime_cxx_api.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_ONLY_PNG  // only what the messages promise: less code to parse untrusted files
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include <stb_image.h>
#include <stb_image_write.h>

#include "range_coder.h"

namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;

constexpr int M = 192, N = 128;                  // channels of y and of z
constexpr uint64_t MAX_PIXELS = 178'956'970;     // Pillow's decompression bomb limit
constexpr size_t HEADER_BYTES = 26;

static std::string text(const fs::path& p) {
    auto u = p.u8string();
    return {u.begin(), u.end()};
}

static Bytes read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + text(p));
    Bytes data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(data.data()), data.size());
    if (!f) throw std::runtime_error("cannot read " + text(p));
    return data;
}

static void write_file(const fs::path& p, const Bytes& data) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
    f.close();
    if (!f) throw std::runtime_error("cannot write " + text(p));
}

static uint64_t little(const uint8_t* p, int bytes) {
    uint64_t v = 0;
    for (int i = bytes - 1; i >= 0; i--) v = v << 8 | p[i];
    return v;
}

static void put32(Bytes& out, uint32_t v) {
    for (int i = 0; i < 4; i++) out.push_back(uint8_t(v >> (8 * i)));
}

static uint32_t crc32(uint32_t crc, const uint8_t* p, size_t n) {  // the same CRC as zlib.crc32
    crc = ~crc;
    for (size_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (int k = 0; k < 8; k++) crc = crc >> 1 ^ (0xEDB88320u & (0u - (crc & 1)));
    }
    return ~crc;
}

// ---- what is appended to the program ----

static fs::path program_path() {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    buf.resize(GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size())));
    return buf;
#elif defined(__APPLE__)
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::string buf(n, '\0');
    _NSGetExecutablePath(buf.data(), &n);
    return fs::canonical(buf.c_str());
#else
    return "/proc/self/exe";
#endif
}

class Package {
public:
    Package() : f_(program_path(), std::ios::binary) {
        f_.seekg(-12, std::ios::end);
        uint8_t tail[12];
        if (!f_.read(reinterpret_cast<char*>(tail), 12) || std::memcmp(tail + 8, "LZPK", 4) != 0)
            throw std::runtime_error("this program has no models attached: build it with standalone/build.py");
        f_.seekg(little(tail, 8));
        for (uint64_t i = number(4); i > 0; i--) {
            std::string name(number(2), '\0');
            f_.read(name.data(), name.size());
            uint64_t offset = number(8), size = number(8);
            index_[name] = {offset, size};
        }
    }

    Bytes get(const std::string& name) {
        auto [offset, size] = index_.at(name);
        Bytes data(size);
        f_.seekg(offset);
        if (!f_.read(reinterpret_cast<char*>(data.data()), size)) throw std::runtime_error("the program file is damaged");
        return data;
    }

private:
    uint64_t number(int bytes) {
        uint8_t b[8] = {};
        f_.read(reinterpret_cast<char*>(b), bytes);
        return little(b, bytes);
    }
    std::ifstream f_;
    std::map<std::string, std::pair<uint64_t, uint64_t>> index_;
};

// An operating system loads a library only from a file, so ONNX Runtime is unpacked into the user's cache once.
static void load_runtime(Package& package) {
#ifdef _WIN32
    const wchar_t* home = _wgetenv(L"LOCALAPPDATA");
    const char* ext = ".dll";
    fs::path cache = home ? fs::path(home) : fs::path();
    auto pid = GetCurrentProcessId();
#else
    const char* home = std::getenv("HOME");
    const char* ext = ".so";
    fs::path cache = home ? fs::path(home) / ".cache" : fs::path();
    auto pid = getpid();
#endif
    if (cache.empty()) throw std::runtime_error("no home folder to unpack ONNX Runtime into");
    Bytes library = package.get("onnxruntime");
    fs::path dir = cache / "latentzip", path = dir / ("onnxruntime-" + std::to_string(library.size()) + ext);
    fs::create_directories(dir);
    if (!fs::exists(path) || read_file(path) != library) {  // compared whole: never load a changed or half-written file
        fs::path part = path;
        part += ".part" + std::to_string(pid);
        write_file(part, library);
        fs::rename(part, path);
    }
#ifdef _WIN32
    HMODULE handle = LoadLibraryW(path.c_str());
    void* symbol = handle ? reinterpret_cast<void*>(GetProcAddress(handle, "OrtGetApiBase")) : nullptr;
#else
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    void* symbol = handle ? dlsym(handle, "OrtGetApiBase") : nullptr;
#endif
    if (!symbol) throw std::runtime_error("cannot load ONNX Runtime from " + text(path));
    auto base = reinterpret_cast<const OrtApiBase* (*)()>(symbol)();
    Ort::InitApi(base->GetApi(ORT_API_VERSION));
}

// ---- tensors and networks ----

template <class T>
struct Tensor {
    int c = 0, h = 0, w = 0;
    std::vector<T> v;
    Tensor() = default;
    Tensor(int c, int h, int w) : c(c), h(h), w(w), v(size_t(c) * h * w) {}
    T* channel(int i) { return v.data() + size_t(i) * h * w; }
    const T* channel(int i) const { return v.data() + size_t(i) * h * w; }
};

class Network {
public:
    Network(Ort::Env& env, const Bytes& model) : session_(env, model.data(), model.size(), options()) {}

    Tensor<float> operator()(const Tensor<float>& x) {
        int64_t shape[4] = {1, x.c, x.h, x.w};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(x.v.data()), x.v.size(), shape, 4);
        const char *in = "x", *out = "y";
        auto result = session_.Run(Ort::RunOptions{nullptr}, &in, &input, 1, &out, 1);
        auto s = result[0].GetTensorTypeAndShapeInfo().GetShape();
        Tensor<float> y{int(s[1]), int(s[2]), int(s[3])};
        std::memcpy(y.v.data(), result[0].GetTensorData<float>(), y.v.size() * sizeof(float));
        return y;
    }

private:
    static Ort::SessionOptions options() {  // without ONNX Runtime's memory pool: large photos need much less memory
        Ort::SessionOptions o;
        o.DisableCpuMemArena();
        o.DisableMemPattern();
        return o;
    }
    Ort::Session session_;
};

struct Layer {
    int a = 0, b = 0, k = 0;  // the first two dimensions of the weight and the kernel size
    std::vector<double> weight, bias;
    const double* kernel(int i, int j) const { return weight.data() + (size_t(i) * b + j) * k * k; }
};

static void parallel(int n, const std::function<void(int)>& work) {
    int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([=, &work] {
            for (int i = t; i < n; i += threads) work(i);
        });
    for (auto& t : pool) t.join();
}

// nn.ConvTranspose2d(5x5, stride 2, padding 2, output_padding 1), weight (in, out, 5, 5): doubles height and width
static Tensor<double> deconv(const Tensor<double>& x, const Layer& l) {
    Tensor<double> y(l.b, 2 * x.h, 2 * x.w);
    parallel(y.c, [&](int o) {
        double* out = y.channel(o);
        std::fill(out, out + size_t(y.h) * y.w, l.bias[o]);
        for (int c = 0; c < x.c; c++)
            for (int ky = 0; ky < 5; ky++)
                for (int kx = 0; kx < 5; kx++) {
                    double w = l.kernel(c, o)[ky * 5 + kx];
                    for (int i = 0; i < x.h; i++) {
                        int oi = 2 * i + ky - 2;
                        if (oi < 0 || oi >= y.h) continue;
                        const double* in = x.channel(c) + size_t(i) * x.w;
                        for (int j = 0; j < x.w; j++) {
                            int oj = 2 * j + kx - 2;
                            if (oj >= 0 && oj < y.w) out[size_t(oi) * y.w + oj] += w * in[j];
                        }
                    }
                }
    });
    return y;
}

// nn.Conv2d(3x3, padding 1), weight (out, in, 3, 3)
static Tensor<double> conv3(const Tensor<double>& x, const Layer& l) {
    Tensor<double> y(l.a, x.h, x.w);
    parallel(y.c, [&](int o) {
        double* out = y.channel(o);
        std::fill(out, out + size_t(y.h) * y.w, l.bias[o]);
        for (int c = 0; c < x.c; c++)
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++) {
                    double w = l.kernel(o, c)[ky * 3 + kx];
                    int left = std::max(0, 1 - kx), right = std::min(x.w, x.w + 1 - kx);
                    for (int i = std::max(0, 1 - ky); i < std::min(x.h, x.h + 1 - ky); i++) {
                        const double* in = x.channel(c) + size_t(i + ky - 1) * x.w + (kx - 1);
                        double* row = out + size_t(i) * x.w;
                        for (int j = left; j < right; j++) row[j] += w * in[j];
                    }
                }
    });
    return y;
}

static void leaky_relu(Tensor<double>& x) {
    for (double& v : x.v)
        if (v < 0) v *= 0.01;
}

// ---- one quality level ----

struct Model {
    std::vector<double> scales;  // the 64 table sigmas
    std::vector<CdfTable> y_tables, z_tables;
    Layer h_s[3];
    std::unique_ptr<Network> g_a, h_a, g_s;

    // z_hat -> (scales, means), 192 channels each, one after the other
    Tensor<double> predict(const Tensor<int32_t>& z) const {
        Tensor<double> x(z.c, z.h, z.w);
        std::copy(z.v.begin(), z.v.end(), x.v.begin());
        x = deconv(x, h_s[0]);
        leaky_relu(x);
        x = deconv(x, h_s[1]);
        leaky_relu(x);
        return conv3(x, h_s[2]);
    }

    int32_t table_of(double scale) const {  // codec.py's scale_index
        auto i = std::lower_bound(scales.begin(), scales.end(), scale) - scales.begin();
        return int32_t(std::min<ptrdiff_t>(i, scales.size() - 1));
    }
};

static Model load_model(Package& package, Ort::Env& env, int quality, bool encoder) {
    std::string prefix = "q" + std::to_string(quality) + "/";
    Bytes side = package.get(prefix + "side");  // written by build.py's side_bytes()
    size_t at = 0;
    auto u32 = [&] {
        uint32_t v = uint32_t(little(&side.at(at), 4));
        at += 4;
        return v;
    };
    auto f32 = [&] {
        uint32_t bits = u32();
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    Model m;
    for (int i = 0; i < 64; i++) m.scales.push_back(f32());
    for (auto* tables : {&m.y_tables, &m.z_tables}) {
        tables->resize(u32());
        for (auto& t : *tables) {
            t.offset = int32_t(u32());
            t.cdf.resize(u32());
            for (auto& v : t.cdf) v = u32();
        }
    }
    for (auto& l : m.h_s) {
        l.a = u32(), l.b = u32(), l.k = u32();
        l.weight.resize(size_t(l.a) * l.b * l.k * l.k);
        for (auto& v : l.weight) v = f32();
        l.bias.resize(u32());
        for (auto& v : l.bias) v = f32();
    }
    auto network = [&](const char* name) { return std::make_unique<Network>(env, package.get(prefix + name)); };
    if (encoder) m.g_a = network("g_a"), m.h_a = network("h_a");
    else m.g_s = network("g_s");
    return m;
}

// ---- images ----

// The EXIF orientation of a JPEG (1 to 8), 1 if it has none. Phone photos are often stored sideways.
static int orientation(const Bytes& d) {
    if (d.size() < 4 || d[0] != 0xFF || d[1] != 0xD8) return 1;
    for (size_t at = 2; at + 4 <= d.size() && d[at] == 0xFF && d[at + 1] != 0xDA;) {
        size_t length = size_t(d[at + 2]) << 8 | d[at + 3], end = at + 2 + length;
        if (length < 2 || end > d.size()) break;
        if (d[at + 1] == 0xE1 && length >= 16 && std::memcmp(&d[at + 4], "Exif\0\0", 6) == 0) {
            const uint8_t* t = &d[at + 10];
            size_t n = end - (at + 10);
            bool le = t[0] == 'I';
            auto get = [&](size_t o, int bytes) -> uint32_t {
                if (o + bytes > n) return 0;
                uint32_t v = 0;
                for (int i = 0; i < bytes; i++) v = v << 8 | t[o + (le ? bytes - 1 - i : i)];
                return v;
            };
            size_t ifd = get(4, 4);
            for (uint32_t i = 0, count = get(ifd, 2); i < count; i++) {
                size_t entry = ifd + 2 + 12 * size_t(i);
                if (get(entry, 2) == 0x0112) {
                    uint32_t o = get(entry + 8, 2);
                    return o >= 1 && o <= 8 ? int(o) : 1;
                }
            }
        }
        at = end;
    }
    return 1;
}

struct Image {
    int w = 0, h = 0;
    Bytes rgb;
};

static Image load_image(const fs::path& path) {
    Bytes file = read_file(path);
    int w, h, channels;
    if (file.size() > INT32_MAX || !stbi_info_from_memory(file.data(), int(file.size()), &w, &h, &channels))
        throw std::runtime_error(text(path) + " is not an image this program can read (use PNG, JPEG or BMP)");
    if (uint64_t(w) * h > MAX_PIXELS) throw std::runtime_error(text(path) + " is too large");
    std::unique_ptr<uint8_t, void (*)(void*)> pixels(
        stbi_load_from_memory(file.data(), int(file.size()), &w, &h, &channels, 3), stbi_image_free);
    if (!pixels) throw std::runtime_error(text(path) + " is damaged or not supported");
    int o = orientation(file);
    Image img{o > 4 ? h : w, o > 4 ? w : h, Bytes(size_t(w) * h * 3)};
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            int sx = x, sy = y;
            switch (o) {  // as PIL's ImageOps.exif_transpose
                case 2: sx = w - 1 - x; break;
                case 3: sx = w - 1 - x, sy = h - 1 - y; break;
                case 4: sy = h - 1 - y; break;
                case 5: sx = y, sy = x; break;
                case 6: sx = y, sy = h - 1 - x; break;
                case 7: sx = w - 1 - y, sy = h - 1 - x; break;
                case 8: sx = w - 1 - y, sy = x; break;
            }
            std::memcpy(&img.rgb[(size_t(y) * img.w + x) * 3], pixels.get() + (size_t(sy) * w + sx) * 3, 3);
        }
    return img;
}

static void save_png(const fs::path& path, const Image& img) {
    Bytes png;
    auto append = [](void* out, void* data, int size) {
        auto* p = static_cast<uint8_t*>(data);
        static_cast<Bytes*>(out)->insert(static_cast<Bytes*>(out)->end(), p, p + size);
    };
    if (!stbi_write_png_to_func(append, &png, img.w, img.h, 3, img.rgb.data(), img.w * 3))
        throw std::runtime_error("cannot make a PNG of " + text(path));
    write_file(path, png);
}

// ---- the codec ----

static std::vector<int32_t> channel_index(const Tensor<int32_t>& z) {
    std::vector<int32_t> index;
    index.reserve(z.v.size());
    for (int c = 0; c < z.c; c++) index.insert(index.end(), size_t(z.h) * z.w, c);
    return index;
}

static Bytes compress(const Image& img, Model& m, int quality) {
    int ph = (img.h + 63) / 64 * 64, pw = (img.w + 63) / 64 * 64;
    Tensor<float> x(3, ph, pw);
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < ph; i++)
            for (int j = 0; j < pw; j++)  // pad by repeating the edge pixels
                x.channel(c)[size_t(i) * pw + j] =
                    img.rgb[(size_t(std::min(i, img.h - 1)) * img.w + std::min(j, img.w - 1)) * 3 + c] / 255.0f;
    Tensor<float> y = (*m.g_a)(x);
    Tensor<float> raw_z = (*m.h_a)(y);
    Tensor<int32_t> z(raw_z.c, raw_z.h, raw_z.w);
    for (size_t i = 0; i < z.v.size(); i++) z.v[i] = int32_t(std::nearbyint(raw_z.v[i]));
    Tensor<double> params = m.predict(z);  // from the rounded z: the decoder only has that

    std::vector<int32_t> k(y.v.size()), index(y.v.size());
    for (size_t i = 0; i < k.size(); i++) {
        index[i] = m.table_of(params.v[i]);
        k[i] = int32_t(std::nearbyint(double(y.v[i]) - params.v[k.size() + i]));
    }
    Bytes zs = encode_with_tables(z.v, channel_index(z), m.z_tables);
    Bytes ys = encode_with_tables(k, index, m.y_tables);

    Bytes out = {'L', 'Z', '0', '1', 1, uint8_t(quality)};
    put32(out, img.h), put32(out, img.w), put32(out, uint32_t(zs.size())), put32(out, uint32_t(ys.size()));
    uint32_t crc = crc32(0, out.data(), out.size());
    crc = crc32(crc32(crc, zs.data(), zs.size()), ys.data(), ys.size());
    put32(out, crc);
    out.insert(out.end(), zs.begin(), zs.end());
    out.insert(out.end(), ys.begin(), ys.end());
    return out;
}

struct Header {
    int quality, h, w;
    uint32_t z_bytes;
};

static Header read_header(const Bytes& d) {  // codec.py's read_header
    if (d.size() < 4 || std::memcmp(d.data(), "LZ01", 4) != 0)
        throw std::runtime_error("not a LatentZip file (it does not start with LZ01)");
    if (d.size() < HEADER_BYTES) throw std::runtime_error("the .lz file is cut short");
    if (d[4] != 1) throw std::runtime_error("unknown .lz format version");
    uint64_t h = little(&d[6], 4), w = little(&d[10], 4), nz = little(&d[14], 4), ny = little(&d[18], 4);
    uint32_t crc = crc32(crc32(0, d.data(), 22), d.data() + HEADER_BYTES, d.size() - HEADER_BYTES);
    if (d.size() != HEADER_BYTES + nz + ny || little(&d[22], 4) != crc)
        throw std::runtime_error("the .lz file is damaged (its checksum does not match)");
    if (h < 1 || w < 1) throw std::runtime_error("the .lz file has no pixels");
    if (h > MAX_PIXELS || w > MAX_PIXELS || h * w > MAX_PIXELS) throw std::runtime_error("the image in the .lz file is too large");
    if (d[5] < 1 || d[5] > 4) throw std::runtime_error("the .lz file needs a quality this program does not have");
    return {d[5], int(h), int(w), uint32_t(nz)};
}

static Image decompress(const Bytes& data, const Header& head, Model& m) {
    Bytes zs(data.begin() + HEADER_BYTES, data.begin() + HEADER_BYTES + head.z_bytes);
    Bytes ys(data.begin() + HEADER_BYTES + head.z_bytes, data.end());
    Tensor<int32_t> z(N, (head.h + 63) / 64, (head.w + 63) / 64);
    z.v = decode_with_tables(zs, channel_index(z), m.z_tables);
    Tensor<double> params = m.predict(z);
    Tensor<float> y(M, params.h, params.w);
    std::vector<int32_t> index(y.v.size());
    for (size_t i = 0; i < index.size(); i++) index[i] = m.table_of(params.v[i]);
    std::vector<int32_t> k = decode_with_tables(ys, index, m.y_tables);
    for (size_t i = 0; i < k.size(); i++) y.v[i] = float(k[i] + params.v[k.size() + i]);

    Tensor<float> x = (*m.g_s)(y);
    Image img{head.w, head.h, Bytes(size_t(head.w) * head.h * 3)};
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < head.h; i++)
            for (int j = 0; j < head.w; j++) {
                float v = std::clamp(x.channel(c)[size_t(i) * x.w + j], 0.0f, 1.0f);
                img.rgb[(size_t(i) * head.w + j) * 3 + c] = uint8_t(std::nearbyint(v * 255.0f));
            }
    return img;
}

// ---- command line ----

static const char* USAGE =
    "LatentZip: photos to .lz files and back.\n\n"
    "  latentzip FILE...                          a photo is compressed, a .lz file is turned back into a PNG\n"
    "  latentzip compress photo.png [-q 1-4] [-o photo.lz]\n"
    "  latentzip decompress photo.lz [-o photo.png]\n\n"
    "Quality 1 is the smallest file, 4 the best picture (default 3). Without a terminal: drag a file onto the program.\n";

// a name that is not taken yet, so that nothing is overwritten unless -o names it
static fs::path free_name(const fs::path& input, const std::string& ending) {
    fs::path base = input.parent_path() / input.stem();
    fs::path out = base;
    out += ending;
    for (int n = 2; fs::exists(out); n++) {
        out = base;
        out += "-" + std::to_string(n) + ending;
    }
    return out;
}

static void run(const std::vector<fs::path>& args) {
    std::string command = args.empty() ? "" : text(args[0]);
    if (command.empty() || command == "-h" || command == "--help") {
        std::fputs(USAGE, stdout);
        return;
    }
    bool automatic = command != "compress" && command != "decompress";
    std::vector<fs::path> inputs;
    fs::path output;
    int quality = 3;
    for (size_t i = automatic ? 0 : 1; i < args.size(); i++) {
        std::string a = text(args[i]);
        if ((a == "-q" || a == "--quality") && i + 1 < args.size()) {
            std::string q = text(args[++i]);
            if (q.size() != 1 || q[0] < '1' || q[0] > '4') throw std::runtime_error("quality must be 1 to 4");
            quality = q[0] - '0';
        } else if ((a == "-o" || a == "--output") && i + 1 < args.size()) {
            output = args[++i];
        } else if (a.size() > 1 && a[0] == '-') {
            throw std::runtime_error("unknown option " + a);
        } else {
            inputs.push_back(args[i]);
        }
    }
    if (inputs.empty()) throw std::runtime_error("no input file");
    if (inputs.size() > 1 && !output.empty()) throw std::runtime_error("-o works with one input file only");

    Package package;
    load_runtime(package);
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "latentzip");
    for (const fs::path& input : inputs) {
        Bytes start(4);
        std::ifstream(input, std::ios::binary).read(reinterpret_cast<char*>(start.data()), 4);
        bool decode = automatic ? std::memcmp(start.data(), "LZ01", 4) == 0 : command == "decompress";
        fs::path out = output;
        if (decode) {
            Bytes data = read_file(input);
            Header head = read_header(data);
            Model m = load_model(package, env, head.quality, false);
            if (out.empty()) out = free_name(input, ".png");
            save_png(out, decompress(data, head, m));
            std::printf("%s -> %s: %d x %d, quality %d\n", text(input).c_str(), text(out).c_str(), head.w, head.h, head.quality);
        } else {
            Image img = load_image(input);
            Model m = load_model(package, env, quality, true);
            Bytes data = compress(img, m, quality);
            if (out.empty()) out = free_name(input, ".lz");
            write_file(out, data);
            std::printf("%s -> %s: %zu bytes, %.3f bits per pixel\n", text(input).c_str(), text(out).c_str(), data.size(),
                        data.size() * 8.0 / (double(img.w) * img.h));
        }
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    int status = 0;
    try {
        run(std::vector<fs::path>(argv + 1, argv + argc));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "latentzip: %s\n", e.what());
        status = 1;
    }
#ifdef _WIN32
    DWORD processes[2];
    if (GetConsoleProcessList(processes, 2) == 1) {  // started by a double click or a drop: keep the window open
        std::printf("Press Enter to close.");
        std::getchar();
    }
#endif
    return status;
}
