// Linux, measured single-file native layout. The original loader handles other packs.
static LoadStats read_blocks(const std::string& path, uint8_t* data, int threads, bool direct) {
    using Wall = std::chrono::steady_clock;
    const auto start = Wall::now();
    constexpr uint64_t size = 18119557120ull;
    constexpr uint64_t block = 16ull << 20;
    constexpr size_t count = (size + block - 1) / block;
    static constexpr uint8_t expected[][32] = {
#include "blocks.inc"
    };
    static_assert(std::size(expected) == count);
    LoadStats result;
    result.ok = false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
    if (fd < 0) {
        result.error = "expert file open failed";
        return result;
    }
    std::atomic<size_t> next{0};
    std::atomic<int> error{0};
    std::atomic<uint64_t> read_ns{0};
    auto worker = [&] {
        for (size_t i = next.fetch_add(1); i < count && !error.load(); i = next.fetch_add(1)) {
            const uint64_t offset = i * block;
            const auto length = std::min<uint64_t>(block, size - offset);
            const auto before = Wall::now();
            const auto got = ::pread(fd, data + offset, length, offset);
            read_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Wall::now() - before).count());
            if (got != static_cast<ssize_t>(length)) {
                error.store(1);
                break;
            }
            uint8_t hash[32];
            unsigned int n = 0;
            if (EVP_Digest(data + offset, length, hash, &n, EVP_sha256(), nullptr) != 1 ||
                n != sizeof(hash) || std::memcmp(hash, expected[i], sizeof(hash)) != 0) {
                error.store(2);
                break;
            }
        }
    };
    {
        std::vector<std::jthread> pool;
        for (int i = 1; i < std::clamp(threads, 1, 24); ++i) pool.emplace_back(worker);
        worker();
    }
    ::close(fd);
    if (error.load()) {
        result.error = error.load() == 1 ? "short or failed block read" : "expert SHA-256 mismatch";
        return result;
    }
    result.ok = true;
    result.layers = 40;
    result.bytes = size;
    result.seconds = std::chrono::duration<double>(Wall::now() - start).count();
    result.read_seconds = read_ns.load() / 1e9;
    std::fprintf(stderr, "blocks: checked %zu SHA-256 digests via %s in %.4f s\n", count,
                 direct ? "direct" : "buffered", result.seconds);
    return result;
}
