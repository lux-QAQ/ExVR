#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace exvr::maxine {

class ExpressionRenderer {
 public:
  ExpressionRenderer(std::string model_path, int width, int height);
  ~ExpressionRenderer();

  ExpressionRenderer(const ExpressionRenderer&) = delete;
  ExpressionRenderer& operator=(const ExpressionRenderer&) = delete;
  ExpressionRenderer(ExpressionRenderer&&) noexcept;
  ExpressionRenderer& operator=(ExpressionRenderer&&) noexcept;

  [[nodiscard]] std::vector<std::uint8_t> render_rgba(
      const std::vector<float>& expressions,
      const std::array<float, 4>& rotation_xyzw = {0.0f, 0.0f, 0.0f, 1.0f},
      const std::optional<std::array<float, 3>>& translation_xyz = std::nullopt);

  void close() noexcept;
  [[nodiscard]] bool closed() const noexcept;
  [[nodiscard]] int width() const noexcept;
  [[nodiscard]] int height() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace exvr::maxine
