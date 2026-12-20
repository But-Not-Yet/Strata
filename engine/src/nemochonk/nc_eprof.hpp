// engine/src/nemochonk/nc_eprof.hpp - Expert hotness profile file I/O.
//
// File layout (little-endian as written by the host):
//   magic[8]    "NCEPROF1" (trunk rows only) or "NCEPROF2" (trunk rows + one MTP row)
//   uint32 nl   number of rows: num_moe_layers, or num_moe_layers + 1 when the MTP row is present
//   uint32 ne   num_experts
//   uint64 data[nl * ne] row-major: trunk MoE layers first (rows 0..num_moe_layers-1), MTP row last
//
// Backward compatibility: readers accept both magics and both row counts, so an old NCEPROF1 file
// with num_moe_layers rows loads as trunk-only, while a new NCEPROF2 file with num_moe_layers+1
// rows loads the trunk rows unchanged plus the optional MTP frequency row.
#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace strata::nemochonk {

inline bool nc_eprof_read(const std::string& path, int n_layers, int n_exp,
                          std::vector<uint64_t>& out_trunk,
                          std::vector<uint64_t>* out_mtp = nullptr,
                          bool* had_mtp_row = nullptr) {
    if (had_mtp_row) *had_mtp_row = false;
    if (path.empty() || n_layers <= 0 || n_exp <= 0) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    uint32_t nl = 0, ne = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&nl), 4);
    f.read(reinterpret_cast<char*>(&ne), 4);
    const bool magic_ok = std::memcmp(magic, "NCEPROF1", 8) == 0 || std::memcmp(magic, "NCEPROF2", 8) == 0;
    if (!f || !magic_ok || (int)ne != n_exp || ((int)nl != n_layers && (int)nl != n_layers + 1)) return false;
    const bool has_mtp = ((int)nl == n_layers + 1);
    std::vector<uint64_t> trunk((size_t)n_layers * (size_t)n_exp);
    f.read(reinterpret_cast<char*>(trunk.data()), (std::streamsize)(trunk.size() * sizeof(uint64_t)));
    if (!f) return false;
    if (has_mtp) {
        std::vector<uint64_t> mtp((size_t)n_exp);
        f.read(reinterpret_cast<char*>(mtp.data()), (std::streamsize)(mtp.size() * sizeof(uint64_t)));
        if (!f) return false;
        if (out_mtp) *out_mtp = std::move(mtp);
    } else if (out_mtp) {
        out_mtp->clear();
    }
    out_trunk = std::move(trunk);
    if (had_mtp_row) *had_mtp_row = has_mtp;
    return true;
}

// Passing mtp_row != nullptr writes NCEPROF2 (n_layers + 1 rows); nullptr writes the legacy
// NCEPROF1 trunk-only layout so tools built against the old 28-row format keep reading it.
inline bool nc_eprof_write(const std::string& path, int n_layers, int n_exp,
                           const std::vector<uint64_t>& trunk,
                           const uint64_t* mtp_row = nullptr) {
    if (path.empty() || n_layers <= 0 || n_exp <= 0) return false;
    if (trunk.size() != (size_t)n_layers * (size_t)n_exp) return false;
    const bool has_mtp = (mtp_row != nullptr);
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const char* magic = has_mtp ? "NCEPROF2" : "NCEPROF1";
        uint32_t nl = (uint32_t)(n_layers + (has_mtp ? 1 : 0));
        uint32_t ne = (uint32_t)n_exp;
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&nl), 4);
        f.write(reinterpret_cast<const char*>(&ne), 4);
        f.write(reinterpret_cast<const char*>(trunk.data()), (std::streamsize)(trunk.size() * sizeof(uint64_t)));
        if (has_mtp) f.write(reinterpret_cast<const char*>(mtp_row), (std::streamsize)((size_t)n_exp * sizeof(uint64_t)));
        if (!f) {
            f.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp, ec2);
        return false;
    }
    return true;
}

}  // namespace strata::nemochonk
