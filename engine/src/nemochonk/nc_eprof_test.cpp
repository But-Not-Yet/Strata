// engine/src/nemochonk/nc_eprof_test.cpp - Pure-host unit test for eprof 28-layer/29-layer I/O.
#include "nc_eprof.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::nemochonk;

int main() {
    const int nl = 28;
    const int E = 512;
    std::filesystem::path dir = std::filesystem::temp_directory_path() / "nc_eprof_test_tmp";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string p28 = (dir / "trunk28.eprof").string();
    const std::string p29 = (dir / "trunk_plus_mtp29.eprof").string();
    const std::string pbad = (dir / "bad.eprof").string();

    std::vector<uint64_t> trunk((size_t)nl * E);
    for (size_t i = 0; i < trunk.size(); ++i) trunk[i] = (uint64_t)(i * 13u + 7u);
    std::vector<uint64_t> mtp((size_t)E);
    for (int e = 0; e < E; ++e) mtp[(size_t)e] = (uint64_t)((E - e) * 1000u + 3u);

    bool ok = true;

    // 1) Legacy NCEPROF1 28-row file: write without MTP row and read back as trunk-only.
    if (!nc_eprof_write(p28, nl, E, trunk, nullptr)) {
        std::printf("[FAIL] write 28-row legacy file\n");
        ok = false;
    }
    {
        std::ifstream f(p28, std::ios::binary);
        char magic[8] = {};
        uint32_t h_nl = 0, h_ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&h_nl), 4);
        f.read(reinterpret_cast<char*>(&h_ne), 4);
        if (!f || std::string(magic, 8) != "NCEPROF1" || h_nl != (uint32_t)nl || h_ne != (uint32_t)E) {
            std::printf("[FAIL] legacy 28-row header layout\n");
            ok = false;
        }
        const auto sz = std::filesystem::file_size(p28, ec);
        if (sz != (uintmax_t)(16 + trunk.size() * sizeof(uint64_t))) {
            std::printf("[FAIL] legacy 28-row file size %llu\n", (unsigned long long)sz);
            ok = false;
        }
    }
    {
        std::vector<uint64_t> r_trunk, r_mtp;
        bool had_mtp = true;
        if (!nc_eprof_read(p28, nl, E, r_trunk, &r_mtp, &had_mtp) ||
            r_trunk != trunk || !r_mtp.empty() || had_mtp) {
            std::printf("[FAIL] read legacy 28-row file\n");
            ok = false;
        }
    }

    // 2) New NCEPROF2 29-row file: read back both trunk and MTP rows unchanged.
    if (!nc_eprof_write(p29, nl, E, trunk, mtp.data())) {
        std::printf("[FAIL] write 29-row file\n");
        ok = false;
    }
    {
        std::ifstream f(p29, std::ios::binary);
        char magic[8] = {};
        uint32_t h_nl = 0, h_ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&h_nl), 4);
        f.read(reinterpret_cast<char*>(&h_ne), 4);
        if (!f || std::string(magic, 8) != "NCEPROF2" || h_nl != (uint32_t)(nl + 1) || h_ne != (uint32_t)E) {
            std::printf("[FAIL] 29-row header layout\n");
            ok = false;
        }
        const auto sz = std::filesystem::file_size(p29, ec);
        if (sz != (uintmax_t)(16 + (trunk.size() + mtp.size()) * sizeof(uint64_t))) {
            std::printf("[FAIL] 29-row file size %llu\n", (unsigned long long)sz);
            ok = false;
        }
    }
    {
        std::vector<uint64_t> r_trunk, r_mtp;
        bool had_mtp = false;
        if (!nc_eprof_read(p29, nl, E, r_trunk, &r_mtp, &had_mtp) ||
            r_trunk != trunk || r_mtp != mtp || !had_mtp) {
            std::printf("[FAIL] read 29-row file\n");
            ok = false;
        }
    }

    // 3) Reading a 29-row file without asking for the MTP row still returns the trunk rows.
    {
        std::vector<uint64_t> r_trunk;
        bool had_mtp = false;
        if (!nc_eprof_read(p29, nl, E, r_trunk, nullptr, &had_mtp) || r_trunk != trunk || !had_mtp) {
            std::printf("[FAIL] read 29-row file trunk-only\n");
            ok = false;
        }
    }

    // 4) Wrong expert count / layer count is rejected.
    {
        std::vector<uint64_t> r_trunk;
        if (nc_eprof_read(p29, nl, E + 1, r_trunk, nullptr, nullptr)) {
            std::printf("[FAIL] accepted mismatched num_experts\n");
            ok = false;
        }
        if (nc_eprof_read(p29, nl + 2, E, r_trunk, nullptr, nullptr)) {
            std::printf("[FAIL] accepted mismatched num_moe_layers\n");
            ok = false;
        }
        // Truncated file must fail cleanly.
        std::ofstream tf(pbad, std::ios::binary | std::ios::trunc);
        tf.write("NCEPROF2", 8);
        uint32_t bad_nl = (uint32_t)(nl + 1), bad_ne = (uint32_t)E;
        tf.write(reinterpret_cast<const char*>(&bad_nl), 4);
        tf.write(reinterpret_cast<const char*>(&bad_ne), 4);
        tf.close();
        if (nc_eprof_read(pbad, nl, E, r_trunk, nullptr, nullptr)) {
            std::printf("[FAIL] accepted truncated eprof file\n");
            ok = false;
        }
    }

    std::filesystem::remove_all(dir, ec);
    std::printf("[%s] eprof 28/29-row I/O and backward compatibility: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
