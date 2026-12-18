// Python module latentzip._coder: the range coder on NumPy arrays.
//
//   tables = Tables(cdfs, offsets)             # as returned by gaussian_tables(): built once, reused
//   data = tables.encode(values, indexes)      # int32 arrays of the same length -> bytes
//   values = tables.decode(data, indexes)      # bytes + the same indexes -> int32 array
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "range_coder.h"

namespace py = pybind11;
using Int32Array = py::array_t<int32_t, py::array::c_style>;

static std::vector<int32_t> to_vector(const Int32Array& a) { return {a.data(), a.data() + a.size()}; }

class Tables {
public:
    Tables(std::vector<std::vector<uint32_t>> cdfs, const std::vector<int32_t>& offsets) {
        if (cdfs.size() != offsets.size()) throw std::invalid_argument("need one offset per CDF table");
        for (size_t i = 0; i < cdfs.size(); i++) {
            // a malformed table would divide by zero or read out of bounds inside the coder
            const auto& c = cdfs[i];
            bool ok = c.size() >= 2 && c[0] == 0 && c.back() <= (1u << 16);
            for (size_t j = 1; ok && j < c.size(); j++) ok = c[j] > c[j - 1];
            if (!ok) throw std::invalid_argument("CDF table " + std::to_string(i) + " must rise from 0 to at most 65536");
            tables_.push_back({std::move(cdfs[i]), offsets[i]});
        }
    }

    py::bytes encode(const Int32Array& values, const Int32Array& indexes) const {
        if (values.size() != indexes.size()) throw std::invalid_argument("values and indexes differ in length");
        auto v = to_vector(values), idx = to_vector(indexes);
        std::vector<uint8_t> out;
        {
            py::gil_scoped_release release;
            out = encode_with_tables(v, idx, tables_);
        }
        return py::bytes(reinterpret_cast<const char*>(out.data()), out.size());
    }

    Int32Array decode(const py::bytes& data, const Int32Array& indexes) const {
        std::string_view s = data;
        std::vector<uint8_t> bytes(s.begin(), s.end());
        auto idx = to_vector(indexes);
        std::vector<int32_t> out;
        {
            py::gil_scoped_release release;
            out = decode_with_tables(bytes, idx, tables_);
        }
        return Int32Array(out.size(), out.data());
    }

private:
    std::vector<CdfTable> tables_;
};

PYBIND11_MODULE(_coder, m) {
    m.doc() = "Range coder with one CDF table per value (C++)";
    py::class_<Tables>(m, "Tables", "CDF tables shared by encoder and decoder. Each ends in an escape slot.")
        .def(py::init<std::vector<std::vector<uint32_t>>, std::vector<int32_t>>(), py::arg("cdfs"), py::arg("offsets"))
        .def("encode", &Tables::encode, py::arg("values"), py::arg("indexes"),
             "values[i] is coded with table indexes[i]. Any int32 can be stored. Returns bytes.")
        .def("decode", &Tables::decode, py::arg("data"), py::arg("indexes"),
             "Inverse of encode: needs the same tables and indexes. Returns a 1-D int32 array.");
}
