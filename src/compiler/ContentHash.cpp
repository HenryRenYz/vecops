// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "ContentHash.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>

#include <dirent.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vecops::compiler::internal {
namespace {

using ReadBuffer = std::array<unsigned char, 64 << 10>;
using Digest = std::array<unsigned char, 32>;
using DigestContext = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
constexpr off_t block_bytes = 8 << 20;

DigestContext make_context() {
    DigestContext context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!context)
        throw std::runtime_error("cannot allocate SHA-256 context");
    return context;
}

Digest finish_digest(EVP_MD_CTX* context) {
    Digest digest{};
    unsigned int length = 0;
    if (!EVP_DigestFinal_ex(context, digest.data(), &length) || length != digest.size())
        throw std::runtime_error("cannot calculate SHA-256");
    return digest;
}

std::string hex_digest(const Digest& digest) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result(2 * digest.size(), '0');
    for (std::size_t index = 0; index < digest.size(); ++index) {
        result[2 * index] = hex[digest[index] >> 4];
        result[2 * index + 1] = hex[digest[index] & 15];
    }
    return result;
}

std::string file_error(int error) {
    if (error == ENOENT)
        return "missing";
    return "unreadable:open:" + std::to_string(error);
}

std::string hash_file(const std::string& path, EVP_MD_CTX* context,
                      ReadBuffer& buffer) {
    if (!EVP_DigestInit_ex(context, EVP_sha256(), nullptr))
        throw std::runtime_error("cannot initialize SHA-256");
    int fd;
    do {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0)
        return file_error(errno);

    int error = 0;
    bool hashed = true;
    for (;;) {
        const auto length = read(fd, buffer.data(), buffer.size());
        if (length < 0 && errno == EINTR)
            continue;
        if (length <= 0) {
            if (length < 0)
                error = errno;
            break;
        }
        if (!EVP_DigestUpdate(context, buffer.data(), static_cast<std::size_t>(length))) {
            hashed = false;
            break;
        }
    }
    if (close(fd) < 0)
        error = errno;
    if (error)
        return file_error(error);

    if (!hashed)
        throw std::runtime_error("cannot calculate SHA-256");
    return hex_digest(finish_digest(context));
}

void bind_reader(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE)
        throw std::runtime_error("hash reader CPU cannot be represented by cpu_set_t");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) < 0)
        throw std::system_error(errno, std::generic_category(), "bind content hash reader");
}

template<class Read>
void run_readers(std::span<const int> cpu_list, std::size_t count, const Read& read) {
    std::atomic<std::size_t> next{0};
    if (cpu_list.empty()) {
        read(next);
        return;
    }
    std::vector<std::exception_ptr> errors(cpu_list.size());
    {
        std::vector<std::jthread> readers;
        readers.reserve(cpu_list.size());
        for (std::size_t worker = 0; worker < cpu_list.size(); ++worker) {
            readers.emplace_back([&, worker] {
                try {
                    bind_reader(cpu_list[worker]);
                    read(next);
                } catch (...) {
                    errors[worker] = std::current_exception();
                    next.store(count, std::memory_order_relaxed);
                }
            });
        }
    }
    for (const auto& error : errors) {
        if (error)
            std::rethrow_exception(error);
    }
}

struct File {
    int descriptor;
    ~File() { if (descriptor >= 0) close(descriptor); }
};

off_t regular_size(int descriptor) {
    struct stat info{};
    if (fstat(descriptor, &info) < 0)
        throw std::system_error(errno, std::generic_category(), "stat content hash input");
    if (!S_ISREG(info.st_mode) || info.st_size < 0)
        throw std::runtime_error("block content hash requires a regular file");
    return info.st_size;
}

void update_digest(EVP_MD_CTX* context, const void* data, std::size_t size) {
    if (!EVP_DigestUpdate(context, data, size))
        throw std::runtime_error("cannot update SHA-256");
}

// Directory entries can be ordered while other readers hash the contents.
// Only the final inventory depends on lexical order, never the read queue.
using Inventory = std::vector<std::size_t>;

std::vector<std::string> read_files(std::span<const std::string> paths, std::span<const int> cpu_list,
                                    std::span<Inventory> inventories) {
    std::vector<std::string> records(paths.size());
    if (paths.empty())
        return records;
    const auto tasks = paths.size() + inventories.size();
    run_readers(cpu_list, tasks, [&](auto& next) {
        auto context = make_context();
        ReadBuffer buffer;
        for (;;) {
            const auto index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= tasks)
                break;
            if (index < inventories.size()) {
                auto& order = inventories[index];
                std::sort(order.begin(), order.end(), [&](auto i, auto j) { return paths[i] < paths[j]; });
            } else {
                const auto file = index - inventories.size();
                records[file] = hash_file(paths[file], context.get(), buffer);
            }
        }
    });
    return records;
}

} // namespace

std::vector<std::string> hash_file_contents(std::span<const std::string> paths,
                                           std::span<const int> cpu_list) {
    return read_files(paths, cpu_list, {});
}

std::vector<std::string> regular_files(const std::string& root, const std::string& omit,
                                       const std::string& extension) {
    std::vector<std::string> pending{root}, paths;
    const auto close = [](DIR* directory) { closedir(directory); };
    while (!pending.empty()) {
        auto parent = std::move(pending.back());
        pending.pop_back();
        std::unique_ptr<DIR, decltype(close)> directory(opendir(parent.c_str()), close);
        if (!directory)
            throw std::system_error(errno, std::generic_category(), "open inventory directory");
        if (!parent.ends_with('/'))
            parent += '/';
        for (;;) {
            errno = 0;
            const auto* entry = readdir(directory.get());
            if (!entry) {
                if (errno)
                    throw std::system_error(errno, std::generic_category(), "read inventory directory");
                break;
            }
            const std::string_view name(entry->d_name);
            if (name == "." || name == ".." || name == omit)
                continue;
            auto type = entry->d_type;
            if (type == DT_UNKNOWN || type == DT_LNK) {
                struct stat info {};
                const auto status = [&](int flags) {
                    if (fstatat(dirfd(directory.get()), entry->d_name, &info, flags) != 0)
                        throw std::system_error(errno, std::generic_category(), "stat inventory entry");
                };
                if (type == DT_UNKNOWN) {
                    status(AT_SYMLINK_NOFOLLOW);
                    if (S_ISLNK(info.st_mode))
                        type = DT_LNK;
                }
                if (type == DT_LNK)
                    status(0);
                if (S_ISREG(info.st_mode))
                    type = DT_REG;
                else if (type != DT_LNK && S_ISDIR(info.st_mode))
                    type = DT_DIR;
            }
            if (type == DT_DIR)
                pending.push_back(parent + entry->d_name);
            else if (type == DT_REG && name.size() > extension.size() && name.ends_with(extension))
                paths.push_back(parent + entry->d_name);
        }
    }
    return paths;
}

std::vector<std::string> hash_inventories(std::span<const std::string> roots,
                                          const std::string& omit, std::span<const int> cpu_list) {
    std::vector<std::string> paths;
    std::unordered_map<std::string, std::size_t> unique;
    std::vector<Inventory> inventories;
    for (const auto& root : roots) {
        auto files = regular_files(root, omit, "");
        unique.reserve(unique.size() + files.size());
        auto& indices = inventories.emplace_back();
        indices.reserve(files.size());
        for (auto& file : files) {
            auto [it, inserted] = unique.try_emplace(file, paths.size());
            if (inserted)
                paths.push_back(std::move(file));
            indices.push_back(it->second);
        }
    }
    const auto hashes = read_files(paths, cpu_list, inventories);
    auto context = make_context();
    std::vector<std::string> result;
    for (const auto& indices : inventories) {
        if (!EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr))
            throw std::runtime_error("cannot initialize inventory SHA-256");
        for (auto i : indices) {
            if (hashes[i].size() != 64)
                throw std::runtime_error("incomplete directory inventory");
            update_digest(context.get(), paths[i].c_str(), paths[i].size() + 1);
            update_digest(context.get(), hashes[i].c_str(), hashes[i].size() + 1);
        }
        result.push_back(hex_digest(finish_digest(context.get())));
    }
    return result;
}

std::string hash_file_blocks(const std::string& path, std::span<const int> cpu_list) {
    File file{-1};
    do {
        file.descriptor = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    } while (file.descriptor < 0 && errno == EINTR);
    if (file.descriptor < 0)
        return file_error(errno);
    const auto size = regular_size(file.descriptor);
    const auto count = static_cast<std::size_t>(size / block_bytes + (size % block_bytes != 0));
    std::vector<Digest> blocks(count);
    if (count) {
        run_readers(cpu_list.first(std::min(cpu_list.size(), count)), count, [&](auto& next) {
            auto context = make_context();
            std::vector<unsigned char> buffer(1 << 20);
            for (;;) {
                const auto index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= count)
                    break;
                auto offset = static_cast<off_t>(index) * block_bytes;
                const auto end = offset + std::min(block_bytes, size - offset);
                if (!EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr))
                    throw std::runtime_error("cannot initialize SHA-256");
                while (offset < end) {
                    const auto wanted = std::min(static_cast<off_t>(buffer.size()), end - offset);
                    const auto length = pread(file.descriptor, buffer.data(), wanted, offset);
                    if (length < 0 && errno == EINTR)
                        continue;
                    if (length < 0)
                        throw std::system_error(errno, std::generic_category(), "read content hash block");
                    if (length == 0)
                        throw std::runtime_error("file shrank while hashing content");
                    update_digest(context.get(), buffer.data(), length);
                    offset += length;
                }
                blocks[index] = finish_digest(context.get());
            }
        });
    }
    if (regular_size(file.descriptor) != size)
        throw std::runtime_error("file size changed while hashing content");

    auto context = make_context();
    if (!EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr))
        throw std::runtime_error("cannot initialize SHA-256");
    constexpr char tag[] = "vecops-sha256-blocks-v1";
    update_digest(context.get(), tag, sizeof(tag));
    std::array<unsigned char, 8> bytes{};
    for (std::size_t index = 0; index < bytes.size(); ++index)
        bytes[index] = (static_cast<std::uint64_t>(size) >> (index * 8)) & 255;
    update_digest(context.get(), bytes.data(), bytes.size());
    for (const auto& block : blocks)
        update_digest(context.get(), block.data(), block.size());
    return hex_digest(finish_digest(context.get()));
}

} // namespace vecops::compiler::internal
