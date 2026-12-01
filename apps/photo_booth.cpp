#include <chrono>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>

#include "photo_booth/AppConfig.hpp"
#include "photo_booth/ImageCapture.hpp"
#include "photo_booth/ImageProcessing.hpp"
#include "photo_booth/PlotDisplay.hpp"

namespace {

constexpr char kHistogramWindowName[] = "Photo Booth - Histogram";
constexpr char kLogPolarWindowName[] = "Photo Booth - Log-Polar";

constexpr double kFpsUpdateIntervalSeconds = 1.0;
constexpr int kHistogramUpdateInterval = 10;

// Uniform and IGS are alternative algorithms for the same step, so they
// share one mode instead of two separate enable flags.
enum class QuantizationMode { kNone, kUniform, kIgs };

// Same idea for the Week 10 choices: only one geometric transform, one
// spatial filter, and one frequency filter can be active at a time.
enum class GeometryMode { kNone, kAffine, kPerspective };

enum class SpatialFilterMode {
  kNone,
  kBoxBlur,
  kGaussianBlur,
  kSharpen,
  kEdgeDetect,
  kEmboss,
  kUserDefined
};

enum class FrequencyFilterMode { kNone, kLowpass, kHighpass };

// Only one corner detector and one classifier can be on at a time.
enum class CornerMode { kNone, kHarris, kFast };

enum class ClassifierMode { kNone, kMinimumDistance, kCosine };

struct ProcessingState {
  bool inversion_enabled{false};
  bool histogram_enabled{false};
  bool performance_overlay_enabled{false};
  bool log_polar_enabled{false};

  QuantizationMode quantization_mode{QuantizationMode::kNone};
  int quantization_levels{16};

  bool histogram_equalization_enabled{false};

  // Geometric transforms.
  GeometryMode geometry_mode{GeometryMode::kNone};
  photo_booth::Interpolation interpolation{photo_booth::Interpolation::kBilinear};
  double rotation_degrees{0.0};
  double scale{1.0};
  double shift_x{0.0};
  double shift_y{0.0};
  double keystone{0.2};

  // Spatial filtering.
  SpatialFilterMode spatial_filter_mode{SpatialFilterMode::kNone};
  cv::Mat user_kernel;  // empty until the user enters one

  // Frequency-domain filtering.
  FrequencyFilterMode frequency_filter_mode{FrequencyFilterMode::kNone};
  photo_booth::FrequencyFilterShape frequency_filter_shape{
      photo_booth::FrequencyFilterShape::kGaussian};
  double frequency_cutoff{40.0};
  
  // Corner detection.
  CornerMode corner_mode{CornerMode::kNone};
  double harris_threshold{0.01};
  int fast_threshold{20};

  // Color classification.
  ClassifierMode classifier_mode{ClassifierMode::kNone};
};

cv::Mat kernelForMode(const ProcessingState& state) {
  switch (state.spatial_filter_mode) {
    case SpatialFilterMode::kBoxBlur:
      return photo_booth::presetKernel(
          photo_booth::SpatialFilterPreset::kBoxBlur);
    case SpatialFilterMode::kGaussianBlur:
      return photo_booth::presetKernel(
          photo_booth::SpatialFilterPreset::kGaussianBlur);
    case SpatialFilterMode::kSharpen:
      return photo_booth::presetKernel(
          photo_booth::SpatialFilterPreset::kSharpen);
    case SpatialFilterMode::kEdgeDetect:
      return photo_booth::presetKernel(
          photo_booth::SpatialFilterPreset::kEdgeDetect);
    case SpatialFilterMode::kEmboss:
      return photo_booth::presetKernel(
          photo_booth::SpatialFilterPreset::kEmboss);
    case SpatialFilterMode::kUserDefined:
      return state.user_kernel;
    case SpatialFilterMode::kNone:
      break;
  }

  return cv::Mat();
}

const char* spatialFilterName(const SpatialFilterMode mode) {
  switch (mode) {
    case SpatialFilterMode::kBoxBlur: return "box blur";
    case SpatialFilterMode::kGaussianBlur: return "Gaussian blur";
    case SpatialFilterMode::kSharpen: return "sharpen";
    case SpatialFilterMode::kEdgeDetect: return "edge detect";
    case SpatialFilterMode::kEmboss: return "emboss";
    case SpatialFilterMode::kUserDefined: return "user-defined kernel";
    case SpatialFilterMode::kNone: break;
  }

  return "OFF";
}

const char* frequencyShapeName(const photo_booth::FrequencyFilterShape shape) {
  switch (shape) {
    case photo_booth::FrequencyFilterShape::kIdeal: return "ideal";
    case photo_booth::FrequencyFilterShape::kButterworth: return "Butterworth";
    case photo_booth::FrequencyFilterShape::kGaussian: return "Gaussian";
  }

  return "";
}

cv::Mat processFrame(const cv::Mat& frame,
                     const photo_booth::ProcessingConfig& config,
                     const ProcessingState& state) {
  cv::Mat processed_frame = frame.clone();

  /**
   * Image-processing operations
   *
   * Operations are placed in the pipeline according to the image
   * representation they expect and the desired processing order, not according
   * to whether they are controlled by configuration or interactively.
   */

  // Geometry first (it moves pixels), then spatial and frequency filters
  // on the repositioned image, then the point operations below.
  switch (state.geometry_mode) {
    case GeometryMode::kAffine:
      processed_frame = photo_booth::affineTransformImage(
          processed_frame, state.rotation_degrees, state.scale, state.shift_x,
          state.shift_y, state.interpolation);
      break;

    case GeometryMode::kPerspective:
      processed_frame = photo_booth::perspectiveTransformImage(
          processed_frame, state.keystone, state.interpolation);
      break;

    case GeometryMode::kNone:
      break;
  }

  if (state.spatial_filter_mode != SpatialFilterMode::kNone) {
    processed_frame =
        photo_booth::spatialFilter(processed_frame, kernelForMode(state));
  }

  if (state.frequency_filter_mode != FrequencyFilterMode::kNone) {
    const auto type = (state.frequency_filter_mode ==
                       FrequencyFilterMode::kLowpass)
                          ? photo_booth::FrequencyFilterType::kLowpass
                          : photo_booth::FrequencyFilterType::kHighpass;

    processed_frame = photo_booth::frequencyFilter(
        processed_frame, type, state.frequency_filter_shape,
        state.frequency_cutoff);
  }

  if (state.inversion_enabled) {
    processed_frame = photo_booth::invertImage(processed_frame);
  }

  // Equalize before quantizing, so quantization works on the
  // contrast-enhanced image rather than the original.
  if (state.histogram_equalization_enabled) {
    processed_frame = photo_booth::equalizeHistogram(processed_frame);
  }

  switch (state.quantization_mode) {
    case QuantizationMode::kUniform:
      processed_frame = photo_booth::uniformQuantize(
          processed_frame, state.quantization_levels);
      break;

    case QuantizationMode::kIgs:
      processed_frame =
          photo_booth::igsQuantize(processed_frame, state.quantization_levels);
      break;

    case QuantizationMode::kNone:
      break;
  }

  if (config.channel_swap_enabled) {
    processed_frame = photo_booth::swapRedBlueChannels(processed_frame);
  }

  // classify first then draw corners on top so the circles keep their color.

  switch (state.classifier_mode) {
    case ClassifierMode::kMinimumDistance:
      processed_frame = photo_booth::classifyPixels(
          processed_frame, photo_booth::ClassifierType::kMinimumDistance);
      break;

    case ClassifierMode::kCosine:
      processed_frame = photo_booth::classifyPixels(
          processed_frame, photo_booth::ClassifierType::kCosine);
      break;

    case ClassifierMode::kNone:
      break;
  }

  switch (state.corner_mode) {
    case CornerMode::kHarris:
      processed_frame =
          photo_booth::harrisCorners(processed_frame, state.harris_threshold);
      break;

    case CornerMode::kFast:
      processed_frame =
          photo_booth::fastCorners(processed_frame, state.fast_threshold);
      break;

    case CornerMode::kNone:
      break;
  }

  return processed_frame;
}

void showPreviewFrame(const cv::Mat& frame,
                      const photo_booth::PreviewConfig& config,
                      const bool performance_overlay_enabled,
                      const double current_fps) {
  cv::Mat preview_frame = frame.clone();

  switch (config.rotation) {
    case 0:
      break;

    case 90:
      cv::rotate(preview_frame, preview_frame, cv::ROTATE_90_CLOCKWISE);
      break;

    case 180:
      cv::rotate(preview_frame, preview_frame, cv::ROTATE_180);
      break;

    case 270:
      cv::rotate(preview_frame, preview_frame, cv::ROTATE_90_COUNTERCLOCKWISE);
      break;
  }

  if (config.mirror) {
    cv::flip(preview_frame, preview_frame, 1);
  }

  //
  // Add display-only performance information after preview transformations.
  // This overlay does not modify the processed image.
  //
  if (performance_overlay_enabled) {
    const std::string fps_text = cv::format("FPS: %.1f", current_fps);
    const cv::Point text_origin{20, 40};

    //
    // Draw a dark outline first so the text remains readable over both
    // bright and dark image regions.
    //
    cv::putText(preview_frame, fps_text, text_origin, cv::FONT_HERSHEY_SIMPLEX,
                0.8, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);

    cv::putText(preview_frame, fps_text, text_origin, cv::FONT_HERSHEY_SIMPLEX,
                0.8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  }

  cv::imshow(config.window_name, preview_frame);
}

void resetProcessingState(ProcessingState& state) {
  //
  // Close any auxiliary windows associated with the current runtime state.
  //
  if (state.histogram_enabled) {
    photo_booth::hidePlot(kHistogramWindowName);
  }

  if (state.log_polar_enabled) {
    cv::destroyWindow(kLogPolarWindowName);
  }

  //
  // Restore all runtime processing, analysis, and display settings to their
  // initial values. Configuration-controlled baseline operations are unchanged.
  //
  state = ProcessingState{};

  std::cout << "Photo Booth RESET: All runtime processing and display options "
               "OFF\n";
}

void printControls() {
  std::cout
      << "\nPhoto Booth controls (letter keys work in upper or lower case):\n"
      << "\n"
      << "  Point processing\n"
      << "    n      Toggle image negative/inversion\n"
      << "    e      Toggle histogram equalization\n"
      << "    u      Toggle uniform quantization\n"
      << "    i      Toggle IGS quantization\n"
      << "    [      Fewer quantization levels (halves, minimum 2)\n"
      << "    ]      More quantization levels (doubles, maximum 256)\n"
      << "\n"
      << "  Geometry\n"
      << "    g      Cycle geometry: off / affine / perspective\n"
      << "    b      Toggle nearest-neighbor / bilinear interpolation\n"
      << "    ,      Rotate -5 degrees          (affine only)\n"
      << "    .      Rotate +5 degrees          (affine only)\n"
      << "    -      Scale down by 0.1          (affine only)\n"
      << "    =      Scale up by 0.1            (affine only)\n"
      << "    a      Shift left 20 pixels       (affine only)\n"
      << "    d      Shift right 20 pixels      (affine only)\n"
      << "    w      Shift up 20 pixels         (affine only)\n"
      << "    s      Shift down 20 pixels       (affine only)\n"
      << "    9      Keystone -0.05             (perspective only)\n"
      << "    0      Keystone +0.05             (perspective only)\n"
      << "    l      Toggle log-polar view (opens its own window)\n"
      << "\n"
      << "  Spatial filtering\n"
      << "    f      Cycle: off / box / Gaussian / sharpen / edge / emboss /\n"
      << "           user kernel (user kernel appears once you enter one)\n"
      << "    k      Enter a 3x3 user kernel (type 9 numbers in the terminal)\n"
      << "\n"
      << "  Frequency filtering\n"
      << "    o      Cycle: off / lowpass / highpass\n"
      << "    m      Cycle shape: ideal / Butterworth / Gaussian\n"
      << "    c      Decrease cutoff by 25%\n"
      << "    v      Increase cutoff by 25%\n"
      << "\n"
      << "  Corner detection / classification\n"
      << "    r      Cycle corners: off / Harris / FAST\n"
      << "    t      Lower corner threshold (more corners)\n"
      << "    y      Raise corner threshold (fewer corners)\n"
      << "    x      Cycle classifier: off / minimum distance / cosine\n"
      << "\n"
      << "  Analysis / display\n"
      << "    h      Toggle histogram display\n"
      << "    p      Toggle performance overlay (frames per second)\n"
      << "\n"
      << "  Application\n"
      << "    Space  Capture image\n"
      << "    Esc    Reset everything to the startup state\n"
      << "    ?      Show this list again\n"
      << "    q      Quit\n"
      << '\n';
}

bool handleKey(const int key, ProcessingState& state) {
  switch (key) {
    //
    // Application controls.
    //
    case 'q':
    case 'Q':
      return false;

    case 27:
      resetProcessingState(state);
      break;

    case '?':
      printControls();
      break;

    //
    // Basic image processing.
    //
    case 'n':
    case 'N':
      state.inversion_enabled = !state.inversion_enabled;

      std::cout << "Image inversion: "
                << (state.inversion_enabled ? "ON" : "OFF") << '\n';
      break;

    case 'u':
    case 'U':
      if (state.quantization_mode == QuantizationMode::kUniform) {
        state.quantization_mode = QuantizationMode::kNone;

        std::cout << "Uniform quantization: OFF\n";
      } else {
        state.quantization_mode = QuantizationMode::kUniform;

        std::cout << "Uniform quantization: ON (" << state.quantization_levels
                  << " levels)\n";
      }
      break;

    case 'i':
    case 'I':
      if (state.quantization_mode == QuantizationMode::kIgs) {
        state.quantization_mode = QuantizationMode::kNone;

        std::cout << "IGS quantization: OFF\n";
      } else {
        state.quantization_mode = QuantizationMode::kIgs;

        std::cout << "IGS quantization: ON (" << state.quantization_levels
                  << " levels)\n";
      }
      break;

    case '[':
      if (state.quantization_levels > 2) {
        state.quantization_levels /= 2;
      }

      std::cout << "Quantization levels: " << state.quantization_levels
                << '\n';
      break;

    case ']':
      if (state.quantization_levels < 256) {
        state.quantization_levels *= 2;
      }

      std::cout << "Quantization levels: " << state.quantization_levels
                << '\n';
      break;

    case 'e':
    case 'E':
      state.histogram_equalization_enabled =
          !state.histogram_equalization_enabled;

      std::cout << "Histogram equalization: "
                << (state.histogram_equalization_enabled ? "ON" : "OFF")
                << '\n';
      break;

    //
    // Geometry.
    //
    case 'g':
    case 'G':
      if (state.geometry_mode == GeometryMode::kNone) {
        state.geometry_mode = GeometryMode::kAffine;
        std::cout << "Geometry: affine (rotate / scale / shift)\n";
      } else if (state.geometry_mode == GeometryMode::kAffine) {
        state.geometry_mode = GeometryMode::kPerspective;
        std::cout << "Geometry: perspective (keystone " << state.keystone
                  << ")\n";
      } else {
        state.geometry_mode = GeometryMode::kNone;
        std::cout << "Geometry: OFF\n";
      }
      break;

    case 'b':
    case 'B':
      if (state.interpolation == photo_booth::Interpolation::kBilinear) {
        state.interpolation = photo_booth::Interpolation::kNearest;
        std::cout << "Interpolation: nearest neighbor\n";
      } else {
        state.interpolation = photo_booth::Interpolation::kBilinear;
        std::cout << "Interpolation: bilinear\n";
      }
      break;

    case ',':
      state.rotation_degrees -= 5.0;
      std::cout << "Rotation: " << state.rotation_degrees << " degrees\n";
      break;

    case '.':
      state.rotation_degrees += 5.0;
      std::cout << "Rotation: " << state.rotation_degrees << " degrees\n";
      break;

    case '-':
      if (state.scale > 0.25) {
        state.scale -= 0.1;
      }
      std::cout << "Scale: " << state.scale << '\n';
      break;

    case '=':
      if (state.scale < 3.0) {
        state.scale += 0.1;
      }
      std::cout << "Scale: " << state.scale << '\n';
      break;

    case 'a':
    case 'A':
      state.shift_x -= 20.0;
      std::cout << "Shift: (" << state.shift_x << ", " << state.shift_y
                << ")\n";
      break;

    case 'd':
    case 'D':
      state.shift_x += 20.0;
      std::cout << "Shift: (" << state.shift_x << ", " << state.shift_y
                << ")\n";
      break;

    case 'w':
    case 'W':
      state.shift_y -= 20.0;
      std::cout << "Shift: (" << state.shift_x << ", " << state.shift_y
                << ")\n";
      break;

    case 's':
    case 'S':
      state.shift_y += 20.0;
      std::cout << "Shift: (" << state.shift_x << ", " << state.shift_y
                << ")\n";
      break;

    case '9':
      if (state.keystone > -0.4) {
        state.keystone -= 0.05;
      }
      std::cout << "Keystone: " << state.keystone << '\n';
      break;

    case '0':
      if (state.keystone < 0.4) {
        state.keystone += 0.05;
      }
      std::cout << "Keystone: " << state.keystone << '\n';
      break;

    //
    // Spatial filtering.
    //
    case 'f':
    case 'F':
      switch (state.spatial_filter_mode) {
        case SpatialFilterMode::kNone:
          state.spatial_filter_mode = SpatialFilterMode::kBoxBlur;
          break;
        case SpatialFilterMode::kBoxBlur:
          state.spatial_filter_mode = SpatialFilterMode::kGaussianBlur;
          break;
        case SpatialFilterMode::kGaussianBlur:
          state.spatial_filter_mode = SpatialFilterMode::kSharpen;
          break;
        case SpatialFilterMode::kSharpen:
          state.spatial_filter_mode = SpatialFilterMode::kEdgeDetect;
          break;
        case SpatialFilterMode::kEdgeDetect:
          state.spatial_filter_mode = SpatialFilterMode::kEmboss;
          break;
        case SpatialFilterMode::kEmboss:
          // Only offer the user kernel once one has been entered.
          state.spatial_filter_mode = state.user_kernel.empty()
                                          ? SpatialFilterMode::kNone
                                          : SpatialFilterMode::kUserDefined;
          break;
        case SpatialFilterMode::kUserDefined:
          state.spatial_filter_mode = SpatialFilterMode::kNone;
          break;
      }

      std::cout << "Spatial filter: "
                << spatialFilterName(state.spatial_filter_mode) << '\n';
      break;

    case 'k':
    case 'K': {
      std::cout << "Enter 9 kernel values (row by row), then press Enter: ";

      cv::Mat kernel(3, 3, CV_64F);
      bool ok = true;

      for (int row = 0; row < 3 && ok; ++row) {
        for (int column = 0; column < 3 && ok; ++column) {
          double value = 0.0;

          if (std::cin >> value) {
            kernel.at<double>(row, column) = value;
          } else {
            ok = false;
          }
        }
      }

      if (ok) {
        // Scale so the weights sum to 1 (unless they sum to 0).
        state.user_kernel = photo_booth::normalizeKernel(kernel);
        state.spatial_filter_mode = SpatialFilterMode::kUserDefined;
        std::cout << "Spatial filter: user-defined kernel\n";
      } else {
        std::cin.clear();
        std::cin.ignore(10000, '\n');
        std::cout << "Could not read 9 numbers; kernel unchanged.\n";
      }
      break;
    }

    //
    // Frequency-domain filtering.
    //
    case 'o':
    case 'O':
      if (state.frequency_filter_mode == FrequencyFilterMode::kNone) {
        state.frequency_filter_mode = FrequencyFilterMode::kLowpass;
        std::cout << "Frequency filter: lowpass";
      } else if (state.frequency_filter_mode ==
                 FrequencyFilterMode::kLowpass) {
        state.frequency_filter_mode = FrequencyFilterMode::kHighpass;
        std::cout << "Frequency filter: highpass";
      } else {
        state.frequency_filter_mode = FrequencyFilterMode::kNone;
        std::cout << "Frequency filter: OFF\n";
        break;
      }

      std::cout << " (" << frequencyShapeName(state.frequency_filter_shape)
                << ", cutoff " << state.frequency_cutoff << ")\n";
      break;

    case 'm':
    case 'M':
      if (state.frequency_filter_shape ==
          photo_booth::FrequencyFilterShape::kIdeal) {
        state.frequency_filter_shape =
            photo_booth::FrequencyFilterShape::kButterworth;
      } else if (state.frequency_filter_shape ==
                 photo_booth::FrequencyFilterShape::kButterworth) {
        state.frequency_filter_shape =
            photo_booth::FrequencyFilterShape::kGaussian;
      } else {
        state.frequency_filter_shape =
            photo_booth::FrequencyFilterShape::kIdeal;
      }

      std::cout << "Frequency filter shape: "
                << frequencyShapeName(state.frequency_filter_shape) << '\n';
      break;

    case 'c':
    case 'C':
      if (state.frequency_cutoff > 3.0) {
        state.frequency_cutoff /= 1.25;
      }
      std::cout << "Frequency cutoff: " << state.frequency_cutoff << '\n';
      break;

    case 'v':
    case 'V':
      if (state.frequency_cutoff < 400.0) {
        state.frequency_cutoff *= 1.25;
      }
      std::cout << "Frequency cutoff: " << state.frequency_cutoff << '\n';
      break;

    // Corner detection.

    case 'r':
    case 'R':
      if (state.corner_mode == CornerMode::kNone) {
        state.corner_mode = CornerMode::kHarris;
        std::cout << "Corners: Harris (threshold " << state.harris_threshold << ")\n";
      } else if (state.corner_mode == CornerMode::kHarris) {
        state.corner_mode = CornerMode::kFast;
        std::cout << "Corners: FAST (threshold " << state.fast_threshold << ")\n";
      } else {
        state.corner_mode = CornerMode::kNone;
        std::cout << "Corners: OFF\n";
      }
      break;

    case 't':
    case 'T':
      
      // lower threshold = more corners. 
      // only changes the detector that is on.
      
      if (state.corner_mode == CornerMode::kHarris) {
        if (state.harris_threshold > 0.001) {
          state.harris_threshold /= 2.0;
        }
        std::cout << "Harris threshold: " << state.harris_threshold << '\n';
      } else if (state.corner_mode == CornerMode::kFast) {
        if (state.fast_threshold > 5) {
          state.fast_threshold -= 5;
        }
        std::cout << "FAST threshold: " << state.fast_threshold << '\n';
      }
      break;

    case 'y':
    case 'Y':
      
      // higher threshold = fewer corners.
      
      if (state.corner_mode == CornerMode::kHarris) {
        if (state.harris_threshold < 0.5) {
          state.harris_threshold *= 2.0;
        }
        std::cout << "Harris threshold: " << state.harris_threshold << '\n';
      } else if (state.corner_mode == CornerMode::kFast) {
        if (state.fast_threshold < 100) {
          state.fast_threshold += 5;
        }
        std::cout << "FAST threshold: " << state.fast_threshold << '\n';
      }
      break;

    // Color classification.
  
    case 'x':
    case 'X':
      if (state.classifier_mode == ClassifierMode::kNone) {
        state.classifier_mode = ClassifierMode::kMinimumDistance;
        std::cout << "Classifier: minimum distance\n";
      } else if (state.classifier_mode == ClassifierMode::kMinimumDistance) {
        state.classifier_mode = ClassifierMode::kCosine;
        std::cout << "Classifier: cosine\n";
      } else {
        state.classifier_mode = ClassifierMode::kNone;
        std::cout << "Classifier: OFF\n";
      }
      break;

    // Analysis and display.

    case 'h':
    case 'H':
      state.histogram_enabled = !state.histogram_enabled;

      std::cout << "Histogram display: "
                << (state.histogram_enabled ? "ON" : "OFF") << '\n';

      if (!state.histogram_enabled) {
        photo_booth::hidePlot(kHistogramWindowName);
      }
      break;

    case 'l':
    case 'L':
      state.log_polar_enabled = !state.log_polar_enabled;

      std::cout << "Log-polar view: "
                << (state.log_polar_enabled ? "ON" : "OFF") << '\n';

      if (!state.log_polar_enabled) {
        cv::destroyWindow(kLogPolarWindowName);
      }
      break;

    case 'p':
    case 'P':
      state.performance_overlay_enabled = !state.performance_overlay_enabled;

      std::cout << "Performance overlay: "
                << (state.performance_overlay_enabled ? "ON" : "OFF") << '\n';
      break;

    default:
      break;
  }

  return true;
}

std::string makeTimestampFilename() {
  const auto now = std::chrono::system_clock::now();

  const std::time_t now_time = std::chrono::system_clock::to_time_t(now);

  std::tm utc_time{};
#if defined(_WIN32)
  gmtime_s(&utc_time, &now_time);
#else
  gmtime_r(&now_time, &utc_time);
#endif

  const auto milliseconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          now.time_since_epoch()) %
      1000;

  std::ostringstream filename;

  filename << std::put_time(&utc_time, "%Y-%m-%dT%H-%M-%S") << '.'
           << std::setw(3) << std::setfill('0') << milliseconds.count()
           << ".png";

  return filename.str();
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    //
    // Determine which configuration file to use.
    //
    std::filesystem::path config_path{"config.toml"};

    if (argc > 2) {
      std::cerr << "Usage: " << argv[0] << " [config.toml]\n";

      return EXIT_FAILURE;
    }

    if (argc == 2) {
      const std::string argument{argv[1]};

      if (argument == "-h" || argument == "--help") {
        std::cout << "Usage: " << argv[0] << " [config.toml]\n\n"
                  << "Runs the semester photo-booth "
                     "image-processing application.\n";

        return EXIT_SUCCESS;
      }

      config_path = argument;
    }

    //
    // Load the application configuration.
    //
    const auto config = photo_booth::loadConfig(config_path);

    //
    // Configure and open the camera.
    //
    photo_booth::ImageCapture camera(
        photo_booth::makeImageCaptureConfiguration(config.camera));

    if (!camera.open()) {
      std::cerr << camera.errorMessage() << '\n';

      return EXIT_FAILURE;
    }

    std::cout << camera << '\n';

    //
    // Create the save directory if it does not already exist.
    //
    const std::filesystem::path save_directory{config.capture.save_directory};

    std::filesystem::create_directories(save_directory);
    std::cout << "Capture directory: " << save_directory << '\n';

    //
    // Create the preview window.
    //
    cv::namedWindow(config.preview.window_name, cv::WINDOW_AUTOSIZE);

    //
    // Runtime state for optional processing, analysis, and display operations.
    //
    ProcessingState processing_state;

    //
    // Display the available keyboard controls.
    //
    printControls();

    //
    // State used to control the histogram display refresh rate.
    //
    // The histogram plot is intentionally refreshed less frequently than the
    // camera preview because updating the external Gnuplot display every frame
    // can block the main application loop. Initialize the counter so the first
    // histogram is displayed immediately when the feature is enabled.
    //
    int histogram_update_counter = kHistogramUpdateInterval - 1;

    //
    // State used to measure the effective application frame rate.
    //
    auto fps_interval_start = std::chrono::steady_clock::now();
    int fps_frame_count = 0;
    double current_fps = 0.0;

    //
    // Main application loop.
    //
    while (true) {
      if (!camera.read()) {
        std::cerr << camera.errorMessage() << '\n';

        return EXIT_FAILURE;
      }

      //
      // Apply the image-processing pipeline.
      //
      cv::Mat processed_frame =
          processFrame(camera.image(), config.processing, processing_state);

      //
      // Calculate and display the histogram, if enabled.
      //
      // The histogram plot is refreshed only once every
      // kHistogramUpdateInterval frames so the external Gnuplot display does
      // not unnecessarily limit the camera-processing frame rate.
      //
      if (processing_state.histogram_enabled) {
        ++histogram_update_counter;

        if (histogram_update_counter >= kHistogramUpdateInterval) {
          const cv::Mat histogram = photo_booth::calcHist(processed_frame);

          photo_booth::showPlot(histogram, kHistogramWindowName,
                                "Digital Count", "Number of Pixels");

          histogram_update_counter = 0;
        }
      } else {
        //
        // Prime the counter so the histogram is updated immediately the next
        // time the display is enabled.
        //
        histogram_update_counter = kHistogramUpdateInterval - 1;
      }

      //
      // Show the log polar view in its own window, if it's on. 
      // It doesn't change the main image or what gets saved.
      //
      if (processing_state.log_polar_enabled) {
        cv::imshow(kLogPolarWindowName,
                   photo_booth::logPolarTransform(
                       processed_frame, processing_state.interpolation));
      }

      //
      // Update the measured application frame rate.
      //
      ++fps_frame_count;

      const auto now = std::chrono::steady_clock::now();

      const double elapsed =
          std::chrono::duration<double>(now - fps_interval_start).count();

      if (elapsed >= kFpsUpdateIntervalSeconds) {
        current_fps = fps_frame_count / elapsed;

        fps_frame_count = 0;
        fps_interval_start = now;
      }

      //
      // Display the processed frame and optional performance overlay.
      //
      showPreviewFrame(processed_frame, config.preview,
                       processing_state.performance_overlay_enabled,
                       current_fps);

      //
      // Process keyboard input.
      //
      const int key = cv::waitKey(1);

      if (!handleKey(key, processing_state)) {
        break;
      }

      if (key == ' ') {
        const auto filename = save_directory / makeTimestampFilename();

        if (cv::imwrite(filename.string(), processed_frame)) {
          std::cout << "Captured: " << filename << '\n';
        } else {
          std::cerr << "Failed to save image: " << filename << '\n';
        }
      }
    }

    cv::destroyAllWindows();
  } catch (const cv::Exception& error) {
    std::cerr << "OpenCV error: " << error.what() << '\n';

    return EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';

    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
