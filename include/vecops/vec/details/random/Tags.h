// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_TAGS_H
#define VECOPS_VEC_DETAILS_RANDOM_TAGS_H

#include <concepts>

#include "vecops/vec/VecBase.h"

namespace vecops::vec::details::random {

template <typename Tag>
concept CounterTag = VectorTag<Tag> &&
    (std::same_as<ElementOf<Tag>, uint32_t> || std::same_as<ElementOf<Tag>, uint64_t>);

template <typename ToTag, typename FromTag>
concept UniformTags = FloatingTag<ToTag> && VectorTag<FromTag> &&
    std::unsigned_integral<ElementOf<FromTag>> &&
    std::same_as<ToTag, Rebind<ElementOf<ToTag>, FromTag>>;

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_TAGS_H
