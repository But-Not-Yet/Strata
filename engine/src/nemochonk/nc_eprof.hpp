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


// Learned ranked profile sidecar (Qwen4 rank_learned_profile semantics):
//   magic[8] "NCLEARN1"
//   uint32 nl_total (nl + optional MTP row), uint32 ne, uint32 n_ranked
//   n_ranked pairs of uint16 (row, expert), ordered best-first
// The sidecar is independent of NCEPROF2 so old count readers stay compatible. On load its ranking
// is converted to per-layer weights (rank r -> n_ranked - r) for the existing slot allocator/hot placement.
struct NcLearnedProfile {
    int n_layers = 0;      // trunk layers
    int n_experts = 0;
    bool has_mtp = false;
    std::vector<std::pair<uint16_t, uint16_t>> ranked;  // (row: trunk or MTP last, expert)
};

inline bool nc_learned_read(const std::string& path, int n_layers, int n_exp,
                            std::vector<uint64_t>& out_trunk,
                            std::vector<uint64_t>* out_mtp = nullptr,
                            bool* had_mtp = nullptr) {
    if (had_mtp) *had_mtp = false;
    if (path.empty() || n_layers <= 0 || n_exp <= 0) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    uint32_t nl = 0, ne = 0, nr = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&nl), 4);
    f.read(reinterpret_cast<char*>(&ne), 4);
    f.read(reinterpret_cast<char*>(&nr), 4);
    if (!f || std::memcmp(magic, "NCLEARN1", 8) != 0 || (int)ne != n_exp) return false;
    if ((int)nl != n_layers && (int)nl != n_layers + 1) return false;
    if (nr != (uint32_t)((size_t)nl * (size_t)ne)) return false;
    const bool has_mtp = ((int)nl == n_layers + 1);
    std::vector<uint16_t> raw((size_t)nr * 2);
    f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)(raw.size() * sizeof(uint16_t)));
    if (!f) return false;
    std::vector<uint64_t> trunk((size_t)n_layers * (size_t)n_exp, 0);
    std::vector<uint64_t> mtp(has_mtp ? (size_t)n_exp : 0, 0);
    const uint64_t total = (uint64_t)nr;
    for (uint32_t r = 0; r < nr; ++r) {
        const int layer = (int)raw[(size_t)r * 2];
        const int expert = (int)raw[(size_t)r * 2 + 1];
        if (layer < 0 || layer >= (int)nl || expert < 0 || expert >= n_exp) return false;
        const uint64_t w = total - (uint64_t)r;
        if (layer < n_layers) trunk[(size_t)layer * (size_t)n_exp + (size_t)expert] = w;
        else mtp[(size_t)expert] = w;
    }
    out_trunk = std::move(trunk);
    if (out_mtp) *out_mtp = std::move(mtp);
    if (had_mtp) *had_mtp = has_mtp;
    return true;
}

inline bool nc_learned_write(const std::string& path, int n_layers, int n_exp, bool has_mtp,
                             const std::vector<std::pair<uint16_t, uint16_t>>& ranked) {
    if (path.empty() || n_layers <= 0 || n_exp <= 0) return false;
    const uint32_t nl = (uint32_t)(n_layers + (has_mtp ? 1 : 0));
    if (ranked.size() != (size_t)nl * (size_t)n_exp) return false;
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write("NCLEARN1", 8);
        f.write(reinterpret_cast<const char*>(&nl), 4);
        uint32_t ne = (uint32_t)n_exp;
        f.write(reinterpret_cast<const char*>(&ne), 4);
        uint32_t nr = (uint32_t)ranked.size();
        f.write(reinterpret_cast<const char*>(&nr), 4);
        std::vector<uint16_t> raw(ranked.size() * 2);
        for (size_t i = 0; i < ranked.size(); ++i) {
            raw[i * 2] = ranked[i].first;
            raw[i * 2 + 1] = ranked[i].second;
        }
        f.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize)(raw.size() * sizeof(uint16_t)));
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
