// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <utility>

namespace vecops::execution::details {

/** Unique lexical frame token. The owner supplies depth validation and release.
 * Move assignment closes the previous frame first. Moved-from and explicitly
 * closed tokens are inert. The owner must outlive every active token.
 */
template <class Owner>
class LexicalScope {
public:
  LexicalScope() = default;
  LexicalScope(const LexicalScope&) = delete;
  LexicalScope& operator=(const LexicalScope&) = delete;

  LexicalScope(LexicalScope&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), depth_(other.depth_) {}

  LexicalScope& operator=(LexicalScope&& other) noexcept {
    if (this != &other) {
      close();
      owner_ = std::exchange(other.owner_, nullptr);
      depth_ = other.depth_;
    }
    return *this;
  }

  ~LexicalScope() { close(); }

  void close() {
    if (owner_) {
      owner_->close_scope(depth_);
      owner_ = nullptr;
    }
  }

private:
  friend Owner;
  LexicalScope(Owner* owner, std::size_t depth) : owner_(owner), depth_(depth) {}

  Owner* owner_ = nullptr;
  std::size_t depth_ = 0;
};

} // namespace vecops::execution::details
