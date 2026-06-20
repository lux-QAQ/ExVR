#include "exvr_maxine/expression_renderer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "meshRenderer.h"
#include "nvCVImage.h"
#include "opencv2/core.hpp"

namespace exvr::maxine {
namespace {

void check_status(NvCV_Status status, const char* action) {
  if (status == NVCV_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string(action) + ": " + NvCV_GetErrorStringFromCode(status));
}

}  // namespace

struct ExpressionRenderer::Impl {
  Impl(std::string model, int render_width, int render_height)
      : model_path(std::move(model)), width_value(render_width), height_value(render_height) {
    if (model_path.empty()) {
      throw std::invalid_argument("ExpressionRenderer model_path must not be empty");
    }
    if (width_value <= 0 || height_value <= 0) {
      throw std::invalid_argument("ExpressionRenderer width and height must be positive");
    }

    std::vector<std::string> renderer_list;
    check_status(broker.getMeshRendererList(renderer_list), "MeshRendererBroker::getMeshRendererList");
    if (renderer_list.empty()) {
      throw std::runtime_error("No ExpressionApp mesh renderers are available");
    }

    check_status(broker.create(renderer_list[0].c_str(), &renderer), "MeshRendererBroker::create");
    check_status(renderer->read(model_path.c_str()), "MeshRenderer::read");
    check_status(renderer->init(static_cast<unsigned>(width_value), static_cast<unsigned>(height_value),
                                "ExVR Expression Renderer", false),
                 "MeshRenderer::init");
    check_status(renderer->setCamera(nullptr, nullptr, nullptr, 0.0f), "MeshRenderer::setCamera");
    check_status(NvCVImage_Alloc(&render_image, width_value, height_value, NVCV_RGBA, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 0),
                 "NvCVImage_Alloc(expression render image)");
  }

  ~Impl() {
    close();
  }

  std::vector<std::uint8_t> render_rgba(const std::vector<float>& expressions,
                                        const std::array<float, 4>& rotation_xyzw,
                                        const std::optional<std::array<float, 3>>& translation_xyz) {
    if (is_closed || renderer == nullptr) {
      throw std::runtime_error("ExpressionRenderer is closed");
    }
    if (expressions.size() < 53) {
      throw std::invalid_argument("ExpressionRenderer requires at least 53 expression coefficients");
    }

    std::array<float, 53> expr{};
    std::copy_n(expressions.begin(), expr.size(), expr.begin());
    const float* trans = translation_xyz.has_value() ? translation_xyz->data() : nullptr;
    check_status(renderer->render(expr.data(), rotation_xyzw.data(), trans, &render_image), "MeshRenderer::render");

    const auto stride = static_cast<std::size_t>(render_image.pitch);
    const auto row_bytes = static_cast<std::size_t>(width_value) * 4;
    const auto* pixels = static_cast<const std::uint8_t*>(render_image.pixels);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(width_value) * static_cast<std::size_t>(height_value) * 4);
    for (int y = 0; y < height_value; ++y) {
      const auto src_y = height_value - 1 - y;
      std::memcpy(output.data() + static_cast<std::size_t>(y) * row_bytes, pixels + static_cast<std::size_t>(src_y) * stride,
                  row_bytes);
    }
    return output;
  }

  void close() noexcept {
    if (is_closed) {
      return;
    }
    is_closed = true;
    NvCVImage_Dealloc(&render_image);
    if (renderer != nullptr) {
      renderer->destroy();
      renderer = nullptr;
    }
  }

  std::string model_path;
  int width_value{0};
  int height_value{0};
  MeshRendererBroker broker;
  MeshRenderer* renderer{nullptr};
  NvCVImage render_image{};
  bool is_closed{false};
};

ExpressionRenderer::ExpressionRenderer(std::string model_path, int width, int height)
    : impl_(std::make_unique<Impl>(std::move(model_path), width, height)) {}

ExpressionRenderer::~ExpressionRenderer() = default;

ExpressionRenderer::ExpressionRenderer(ExpressionRenderer&&) noexcept = default;

ExpressionRenderer& ExpressionRenderer::operator=(ExpressionRenderer&&) noexcept = default;

std::vector<std::uint8_t> ExpressionRenderer::render_rgba(
    const std::vector<float>& expressions,
    const std::array<float, 4>& rotation_xyzw,
    const std::optional<std::array<float, 3>>& translation_xyz) {
  return impl_->render_rgba(expressions, rotation_xyzw, translation_xyz);
}

void ExpressionRenderer::close() noexcept {
  if (impl_) {
    impl_->close();
  }
}

bool ExpressionRenderer::closed() const noexcept {
  return !impl_ || impl_->is_closed;
}

int ExpressionRenderer::width() const noexcept {
  return impl_ ? impl_->width_value : 0;
}

int ExpressionRenderer::height() const noexcept {
  return impl_ ? impl_->height_value : 0;
}

}  // namespace exvr::maxine
