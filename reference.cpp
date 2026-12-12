#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include <cstdint>
#include <fstream>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    std::ifstream weights(argv[1], std::ios::binary);
    if (!weights.seekg(141312))
        return 2;
    std::vector<uint8_t> raw(34 * 64), q4(18 * 64);
    std::vector<float> row(2048);
    std::ofstream out("runtime.q4", std::ios::binary);
    for (int i = 0; i < 2048; ++i) {
        if (!weights.read(reinterpret_cast<char *>(raw.data()), raw.size()))
            return 3;
        if (!strata::quant::dequant_row(strata::quant::Type::Q8_0, raw.data(), row.data(),
                                        2048))
            return 4;
        strata::quant::quantize_q4_0_ref(row.data(), q4.data(), 2048);
        if (!out.write(reinterpret_cast<const char *>(q4.data()), q4.size()))
            return 5;
    }
    return 0;
}
