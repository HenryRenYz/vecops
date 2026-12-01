// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/AllToAll.h"
#include "vecops/memory/Model.h"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace vecops::comm::detail {
namespace mm = vecops::memory::model;

struct AllToAllMember {
    std::string agent, pool;
    unsigned width;
};

inline std::string encode(const AllToAllMember& member) {
    std::ostringstream out;
    out << std::quoted(member.agent) << ' ' << std::quoted(member.pool) << ' ' << member.width;
    return out.str();
}

inline AllToAllMember decode_all_to_all_member(const std::string& text) {
    std::istringstream in(text);
    AllToAllMember member{};
    if (!(in >> std::quoted(member.agent) >> std::quoted(member.pool) >> member.width) ||
        !member.width || member.pool.empty() || !(in >> std::ws).eof())
        throw std::invalid_argument("invalid AllToAll peer placement");
    return member;
}

inline std::string encode(const AllToAllCalibration& tune) {
    if (!tune.min_remote_peers || !tune.min_lane_pressure ||
        !tune.pull_lane_numerator || tune.pull_lane_numerator > tune.pull_lane_denominator ||
        tune.pull_lane_denominator > std::numeric_limits<unsigned>::max() ||
        (tune.push_wave_peers && (!tune.push_min_bytes || tune.push_max_bytes < tune.push_min_bytes)) ||
        (tune.pull_lane_numerator != tune.pull_lane_denominator && !tune.pull_min_bytes))
        throw std::invalid_argument("invalid AllToAll calibration dimensions");
    std::ostringstream out;
    out << std::quoted(tune.fabric_rule) << ' ' << tune.partition << ' '
        << tune.min_remote_peers << ' ' << tune.min_lane_pressure << ' '
        << tune.push_min_bytes << ' ' << tune.push_max_bytes << ' ' << tune.push_wave_peers << ' '
        << tune.pull_min_bytes << ' ' << tune.pull_lane_numerator << ' ' << tune.pull_lane_denominator
        << ' ' << tune.staged << ' ' << std::quoted(tune.payload_service_rule);
    return out.str();
}

/** Address-free preparation. Empty directed counts mean the graph cannot
 * establish the requested calibrated cut. A phase remains fully concurrent. */
class AllToAllPlanner {
public:
    AllToAllPlanner() = default;
    AllToAllPlanner(const AllToAllCalibration& tune, const std::vector<AllToAllMember>& members,
                    const std::vector<std::vector<int>>& partitions, const mm::ResourceGraph& graph)
        : tune_(tune), members_(members) {
        order_.resize(members.size());
        std::iota(order_.begin(), order_.end(), 0);
        std::stable_sort(order_.begin(),order_.end(),[&](unsigned a,unsigned b) {
            for (const auto& level:partitions)
                if (level[a]!=level[b]) return level[a]<level[b];
            return members[a].agent<members[b].agent;
        });
        if (!tune.payload_service_rule.empty()) {
            const auto qualified=[&](const auto& service) {
                return service && std::ranges::any_of(graph.resources,[&](const auto& resource) {
                    return resource.id==*service && resource.rule==tune.payload_service_rule;
                });
            };
            for (const auto& member:members) {
                const auto pool=std::ranges::find(graph.pools,member.pool,&mm::MemoryPool::id);
                if (pool==graph.pools.end() || !qualified(pool->read_service) || !qualified(pool->write_service))
                    return;
            }
        }
        if (tune.fabric_rule.empty()) {
            if (tune.partition>=partitions.size()) return;
            const auto& cut=partitions[tune.partition];
            for (auto group:cut)
                writes_.push_back(std::ranges::count_if(cut,[group](int other){return other!=group;}));
            reads_=writes_;
        } else {
            std::vector<std::string> fabric;
            for (const auto& resource:graph.resources)
                if (resource.rule==tune.fabric_rule) fabric.push_back(resource.id);
            if (fabric.empty()) return;
            reads_.resize(members.size());
            writes_.resize(members.size());
            const auto traverses=[&](const auto& path) {
                return std::ranges::any_of(path,[&](const auto& resource) {
                    return std::ranges::find(fabric,resource)!=fabric.end();
                });
            };
            bool known_reads=true,known_writes=true;
            for (std::size_t a=0;a<members.size();++a)
                for (std::size_t b=0;b<members.size();++b) {
                    const auto directed=[&](mm::AccessMode mode, auto path) -> std::optional<bool> {
                        std::optional<bool> crosses;
                        for (const auto& edge:graph.access) {
                            if (edge.agent!=members[a].agent || edge.pool!=members[b].pool ||
                                std::ranges::find(edge.access,mode)==edge.access.end()) continue;
                            const auto current=traverses(edge.*path);
                            if (crosses && *crosses!=current) return std::nullopt;
                            crosses=current;
                        }
                        return crosses;
                    };
                    const auto read=directed(mm::AccessMode::read,&mm::AccessConnection::read_fabric);
                    const auto write=directed(mm::AccessMode::write,&mm::AccessConnection::write_fabric);
                    known_reads &= read.has_value();
                    known_writes &= write.has_value();
                    reads_[a]+=read.value_or(false);
                    writes_[a]+=write.value_or(false);
                }
            if (!known_reads) reads_.clear();
            if (!known_writes) writes_.clear();
        }
    }

    struct Schedule {
        std::vector<std::vector<unsigned>> push_waves;
        unsigned pull_lanes{}; // zero uses all resident lanes
    };

    std::string fingerprint() const {
        std::ostringstream out;
        for (const auto* values:{&reads_,&writes_}) {
            for (auto value:*values) out << value << ',';
            out << ';';
        }
        for (auto rank:order_) out << rank << ',';
        return out.str();
    }

    Schedule prepare(unsigned rank, std::size_t bytes, bool push, bool pull, bool staged=false) const {
        Schedule result;
        if (members_.empty() || (staged && !tune_.staged)) return result;
        const auto pressured=[&](auto peers, unsigned lane_rank) {
            return peers>=tune_.min_remote_peers &&
                std::uint64_t(peers)*members_[lane_rank].width>=tune_.min_lane_pressure;
        };
        if (pull && !reads_.empty() && bytes>=tune_.pull_min_bytes && pressured(reads_[rank],rank) &&
            tune_.pull_lane_numerator<tune_.pull_lane_denominator) {
            result.pull_lanes=std::max<std::uint64_t>(1,
                std::uint64_t(members_[rank].width)*tune_.pull_lane_numerator/tune_.pull_lane_denominator);
        }
        if (!push || writes_.empty() || !tune_.push_wave_peers || tune_.push_wave_peers>=order_.size() ||
            bytes<tune_.push_min_bytes || bytes>tune_.push_max_bytes) return result;
        bool limit=false;
        for (unsigned i=0;i<writes_.size();++i) limit|=pressured(writes_[i],i);
        if (!limit) return result;

        // Each offset covers each sender and receiver once. Bit reversal
        // interleaves cut distances without depending on power-of-two sizes.
        std::vector<unsigned> offsets(order_.size());
        std::iota(offsets.begin(),offsets.end(),0);
        std::ranges::sort(offsets,{},[](unsigned input) {
            unsigned reversed=0;
            for (unsigned bit=0;bit<std::numeric_limits<unsigned>::digits;++bit,input>>=1)
                reversed=(reversed<<1)|(input&1);
            return reversed;
        });
        const auto local=std::ranges::find(order_,rank)-order_.begin();
        for (std::size_t i=0;i<offsets.size();++i) {
            if (i%tune_.push_wave_peers==0) result.push_waves.emplace_back();
            result.push_waves.back().push_back(order_[(local+offsets[i])%order_.size()]);
        }
        return result;
    }

private:
    AllToAllCalibration tune_;
    std::vector<AllToAllMember> members_;
    std::vector<unsigned> order_;
    std::vector<std::size_t> reads_,writes_;
};
} // namespace vecops::comm::detail
