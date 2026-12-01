#include "photo_booth/ImageProcessing.hpp"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace photo_booth {

namespace {

void validateImage(const cv::Mat& image, const char* function_name) {
  if (image.empty()) {
    throw std::invalid_argument(std::string(function_name) +
                                ": input image is empty");
  }

  if (image.type() != CV_8UC3) {
    throw std::invalid_argument(std::string(function_name) +
                                ": input image must be CV_8UC3");
  }
}

// levels must be a power of two in [2, 256]. Returns how many low-order
// bits to shift out to reduce a 0-255 value to that many levels
// (e.g. 16 levels -> shift 4, since 256 >> 4 == 16).
int validateAndShiftForLevels(const int levels, const char* function_name) {
  const bool is_power_of_two = levels >= 2 && levels <= 256 &&
                               (levels & (levels - 1)) == 0;

  if (!is_power_of_two) {
    throw std::invalid_argument(std::string(function_name) +
                                ": levels must be a power of two in [2, 256]");
  }

  int shift = 0;
  int divisor = 256 / levels;
  while (divisor > 1) {
    divisor >>= 1;
    ++shift;
  }

  return shift;
}

uchar clampToByte(const int value) {
  if (value < 0) {
    return 0;
  }

  if (value > 255) {
    return 255;
  }

  return static_cast<uchar>(value);
}

}  // namespace

cv::Mat calcHist(const cv::Mat& image) {
  validateImage(image, "calcHist()");

  cv::Mat histogram = cv::Mat_<int>::zeros(3, 256);
  for (int row = 0; row < image.rows; ++row) {
    for (int column = 0; column < image.cols; ++column) {
      auto value = image.at<cv::Vec3b>(row, column);
      histogram.at<int>(0, value[0])++;
      histogram.at<int>(1, value[1])++;
      histogram.at<int>(2, value[2])++;
    }
  }

  return histogram;
}

cv::Mat swapRedBlueChannels(const cv::Mat& image) {
  validateImage(image, "swapRedBlueChannels()");

  cv::Mat output;

  cv::cvtColor(image, output, cv::COLOR_BGR2RGB);

  return output;
}

cv::Mat invertImage(const cv::Mat& image) {
  validateImage(image, "invertImage()");

  cv::Mat output;

  cv::bitwise_not(image, output);

  return output;
}

cv::Mat uniformQuantize(const cv::Mat& image, const int levels,
                        cv::Mat* applied_lut) {
  validateImage(image, "uniformQuantize()");

  const int shift = validateAndShiftForLevels(levels, "uniformQuantize()");

  // Shift right then left to clear the low-order bits: same result as
  // (value / divisor) * divisor for a power-of-two divisor, no division.
  uchar lookup_table[256];

  for (int level = 0; level < 256; ++level) {
    lookup_table[level] =
        static_cast<uchar>((level >> shift) << shift);
  }

  if (applied_lut != nullptr) {
    *applied_lut = cv::Mat(1, 256, CV_8U, lookup_table).clone();
  }

  cv::Mat output(image.size(), image.type());

  for (int row = 0; row < image.rows; ++row) {
    for (int column = 0; column < image.cols; ++column) {
      const auto& pixel = image.at<cv::Vec3b>(row, column);
      auto& output_pixel = output.at<cv::Vec3b>(row, column);

      for (int channel = 0; channel < 3; ++channel) {
        output_pixel[channel] = lookup_table[pixel[channel]];
      }
    }
  }

  return output;
}

cv::Mat igsQuantize(const cv::Mat& image, const int levels) {
  validateImage(image, "igsQuantize()");

  validateAndShiftForLevels(levels, "igsQuantize()");

  const int divisor = 256 / levels;
  const int max_level = levels - 1;

  cv::Mat output(image.size(), image.type());

  for (int row = 0; row < image.rows; ++row) {
    // Remainder carried from the previous pixel in this row; resets each
    // row so a pixel's value never depends on the row above it.
    int remainder[3] = {0, 0, 0};

    for (int column = 0; column < image.cols; ++column) {
      const auto& pixel = image.at<cv::Vec3b>(row, column);
      auto& output_pixel = output.at<cv::Vec3b>(row, column);

      for (int channel = 0; channel < 3; ++channel) {
        const int augmented_value = pixel[channel] + remainder[channel];

        int level = augmented_value / divisor;
        remainder[channel] = augmented_value % divisor;

        // The remainder is always smaller than the divisor, so adding it
        // can push the quotient at most 1 level too high; clamp it back.
        if (level > max_level) {
          level = max_level;
        }

        output_pixel[channel] = static_cast<uchar>(level * divisor);
      }
    }
  }

  return output;
}

cv::Mat equalizeHistogram(const cv::Mat& image, cv::Mat* applied_lut) {
  validateImage(image, "equalizeHistogram()");

  // One histogram across all 3 channels combined, so the same lookup
  // table gets applied to blue, green, and red (keeps color balance).
  long histogram[256] = {};

  for (int row = 0; row < image.rows; ++row) {
    for (int column = 0; column < image.cols; ++column) {
      const auto& pixel = image.at<cv::Vec3b>(row, column);

      for (int channel = 0; channel < 3; ++channel) {
        ++histogram[pixel[channel]];
      }
    }
  }

  const double total_count =
      static_cast<double>(image.rows) * image.cols * 3;

  // Turn the histogram into a cumulative distribution function (CDF) and
  // scale it to 0-255 to build the lookup table.
  uchar lookup_table[256];
  double cumulative_probability = 0.0;

  for (int level = 0; level < 256; ++level) {
    cumulative_probability += histogram[level] / total_count;

    // Round to the nearest integer by adding 0.5 before truncating; safe
    // here since 255 * cumulative_probability is always >= 0.
    lookup_table[level] =
        clampToByte(static_cast<int>(255.0 * cumulative_probability + 0.5));
  }

  if (applied_lut != nullptr) {
    *applied_lut = cv::Mat(1, 256, CV_8U, lookup_table).clone();
  }

  cv::Mat output(image.size(), image.type());

  for (int row = 0; row < image.rows; ++row) {
    for (int column = 0; column < image.cols; ++column) {
      const auto& pixel = image.at<cv::Vec3b>(row, column);
      auto& output_pixel = output.at<cv::Vec3b>(row, column);

      for (int channel = 0; channel < 3; ++channel) {
        output_pixel[channel] = lookup_table[pixel[channel]];
      }
    }
  }

  return output;
}

//
// ---------------------------------------------------------------------------
// Week 10: geometric transforms, spatial filtering, frequency filtering
// ---------------------------------------------------------------------------
//

namespace {

constexpr double kPi = 3.14159265358979323846;

// A 3x3 matrix, used for homographies (rows are v[row][column]).
struct Matrix3 {
  double v[3][3];
};

Matrix3 multiply(const Matrix3& a, const Matrix3& b) {
  Matrix3 result{};

  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      double sum = 0.0;

      for (int k = 0; k < 3; ++k) {
        sum += a.v[row][k] * b.v[k][column];
      }

      result.v[row][column] = sum;
    }
  }

  return result;
}

// Inverse = adjugate / determinant (cofactor method).
Matrix3 invert(const Matrix3& m) {
  const double a = m.v[0][0], b = m.v[0][1], c = m.v[0][2];
  const double d = m.v[1][0], e = m.v[1][1], f = m.v[1][2];
  const double g = m.v[2][0], h = m.v[2][1], i = m.v[2][2];

  const double determinant =
      a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);

  if (determinant > -1e-12 && determinant < 1e-12) {
    throw std::invalid_argument("invert(): matrix is not invertible");
  }

  Matrix3 result{};

  result.v[0][0] = (e * i - f * h) / determinant;
  result.v[0][1] = (c * h - b * i) / determinant;
  result.v[0][2] = (b * f - c * e) / determinant;
  result.v[1][0] = (f * g - d * i) / determinant;
  result.v[1][1] = (a * i - c * g) / determinant;
  result.v[1][2] = (c * d - a * f) / determinant;
  result.v[2][0] = (d * h - e * g) / determinant;
  result.v[2][1] = (b * g - a * h) / determinant;
  result.v[2][2] = (a * e - b * d) / determinant;

  return result;
}

Matrix3 translationMatrix(const double tx, const double ty) {
  return Matrix3{{{1, 0, tx}, {0, 1, ty}, {0, 0, 1}}};
}

Matrix3 scaleMatrix(const double sx, const double sy) {
  return Matrix3{{{sx, 0, 0}, {0, sy, 0}, {0, 0, 1}}};
}

// Image rows increase downward, so a positive angle looks clockwise.
Matrix3 rotationMatrix(const double radians) {
  const double c = std::cos(radians);
  const double s = std::sin(radians);

  return Matrix3{{{c, -s, 0}, {s, c, 0}, {0, 0, 1}}};
}

// Solves the 8x8 system A * h = b by Gaussian elimination with partial
// pivoting. `a` is the 8x9 augmented matrix [A | b]; the answer is left in
// `solution`.
void solveEightByEight(double a[8][9], double solution[8]) {
  for (int column = 0; column < 8; ++column) {
    // Find the row (at or below the diagonal) with the largest value in
    // this column and swap it up; this keeps the division stable.
    int pivot_row = column;

    for (int row = column + 1; row < 8; ++row) {
      const double candidate = a[row][column] < 0 ? -a[row][column]
                                                  : a[row][column];
      const double best = a[pivot_row][column] < 0 ? -a[pivot_row][column]
                                                   : a[pivot_row][column];

      if (candidate > best) {
        pivot_row = row;
      }
    }

    if (a[pivot_row][column] > -1e-12 && a[pivot_row][column] < 1e-12) {
      throw std::invalid_argument(
          "solveEightByEight(): corner points are degenerate");
    }

    for (int k = 0; k < 9; ++k) {
      const double temp = a[column][k];
      a[column][k] = a[pivot_row][k];
      a[pivot_row][k] = temp;
    }

    // Subtract multiples of the pivot row to zero out the column below.
    for (int row = column + 1; row < 8; ++row) {
      const double factor = a[row][column] / a[column][column];

      for (int k = column; k < 9; ++k) {
        a[row][k] -= factor * a[column][k];
      }
    }
  }

  // Back substitution, last unknown first.
  for (int row = 7; row >= 0; --row) {
    double sum = a[row][8];

    for (int k = row + 1; k < 8; ++k) {
      sum -= a[row][k] * solution[k];
    }

    solution[row] = sum / a[row][row];
  }
}

// Builds the homography that sends four source points to four destination
// points. Each point pair gives two equations (see the notes in the
// perspective transform), for 8 equations and 8 unknowns; h22 is fixed to 1.
Matrix3 homographyFromPoints(const double source[4][2],
                             const double destination[4][2]) {
  double a[8][9];

  for (int n = 0; n < 4; ++n) {
    const double x = source[n][0];
    const double y = source[n][1];
    const double u = destination[n][0];
    const double v = destination[n][1];

    const int r = 2 * n;

    a[r][0] = x;  a[r][1] = y;  a[r][2] = 1;
    a[r][3] = 0;  a[r][4] = 0;  a[r][5] = 0;
    a[r][6] = -u * x;  a[r][7] = -u * y;  a[r][8] = u;

    a[r + 1][0] = 0;  a[r + 1][1] = 0;  a[r + 1][2] = 0;
    a[r + 1][3] = x;  a[r + 1][4] = y;  a[r + 1][5] = 1;
    a[r + 1][6] = -v * x;  a[r + 1][7] = -v * y;  a[r + 1][8] = v;
  }

  double h[8];
  solveEightByEight(a, h);

  return Matrix3{{{h[0], h[1], h[2]}, {h[3], h[4], h[5]}, {h[6], h[7], 1}}};
}

// Inverse mapping: for every OUTPUT pixel, find where it came from in the
// source and sample the source there. `forward` maps source -> output.
cv::Mat warpWithInverseMapping(const cv::Mat& image, const Matrix3& forward,
                               const Interpolation interpolation) {
  const Matrix3 inverse = invert(forward);

  cv::Mat output(image.size(), image.type());

  const double max_x = image.cols - 1;
  const double max_y = image.rows - 1;

  for (int row = 0; row < image.rows; ++row) {
    auto* output_row = output.ptr<cv::Vec3b>(row);

    for (int column = 0; column < image.cols; ++column) {
      // Homogeneous coordinates: (u, v, 1) times the inverse matrix, then
      // divide by the third value w.
      const double u = column;
      const double v = row;

      const double w = inverse.v[2][0] * u + inverse.v[2][1] * v +
                       inverse.v[2][2];

      cv::Vec3b& output_pixel = output_row[column];
      output_pixel = cv::Vec3b(0, 0, 0);

      if (w > -1e-12 && w < 1e-12) {
        continue;
      }

      const double x =
          (inverse.v[0][0] * u + inverse.v[0][1] * v + inverse.v[0][2]) / w;
      const double y =
          (inverse.v[1][0] * u + inverse.v[1][1] * v + inverse.v[1][2]) / w;

      if (interpolation == Interpolation::kNearest) {
        // Round to the closest source pixel.
        if (x < -0.5 || x >= image.cols - 0.5 || y < -0.5 ||
            y >= image.rows - 0.5) {
          continue;
        }

        output_pixel = image.at<cv::Vec3b>(static_cast<int>(y + 0.5),
                                           static_cast<int>(x + 0.5));
      } else {
        if (x < 0.0 || x > max_x || y < 0.0 || y > max_y) {
          continue;
        }

        // Upper-left neighbor, and how far (0 to 1) we are toward the
        // right (alpha) and downward (beta) neighbors.
        const int x0 = static_cast<int>(x);
        const int y0 = static_cast<int>(y);
        const int x1 = (x0 + 1 < image.cols) ? x0 + 1 : x0;
        const int y1 = (y0 + 1 < image.rows) ? y0 + 1 : y0;

        const double alpha = x - x0;
        const double beta = y - y0;

        const cv::Vec3b& f00 = image.at<cv::Vec3b>(y0, x0);
        const cv::Vec3b& f10 = image.at<cv::Vec3b>(y0, x1);
        const cv::Vec3b& f01 = image.at<cv::Vec3b>(y1, x0);
        const cv::Vec3b& f11 = image.at<cv::Vec3b>(y1, x1);

        for (int channel = 0; channel < 3; ++channel) {
          const double value = (1.0 - alpha) * (1.0 - beta) * f00[channel] +
                               alpha * (1.0 - beta) * f10[channel] +
                               (1.0 - alpha) * beta * f01[channel] +
                               alpha * beta * f11[channel];

          output_pixel[channel] = clampToByte(static_cast<int>(value + 0.5));
        }
      }
    }
  }

  return output;
}

int clampIndex(const int value, const int low, const int high) {
  if (value < low) {
    return low;
  }

  if (value > high) {
    return high;
  }

  return value;
}

// Builds the frequency-domain transfer function H(u, v) as a CV_32F image
// with the same layout the FFT uses (zero frequency in the top-left corner).
cv::Mat buildFrequencyFilter(const int rows, const int columns,
                             const FrequencyFilterType type,
                             const FrequencyFilterShape shape,
                             const double cutoff, const int order) {
  cv::Mat filter(rows, columns, CV_32F);

  const double cutoff_squared = cutoff * cutoff;

  for (int row = 0; row < rows; ++row) {
    // In FFT layout the upper half of the indices are negative
    // frequencies, so map them back to a signed distance from zero.
    const double dv = (row <= rows / 2) ? row : row - rows;

    float* filter_row = filter.ptr<float>(row);

    for (int column = 0; column < columns; ++column) {
      const double du = (column <= columns / 2) ? column : column - columns;

      // D squared is enough; no square root is needed for any shape.
      const double distance_squared = du * du + dv * dv;

      double lowpass = 0.0;

      if (shape == FrequencyFilterShape::kIdeal) {
        lowpass = (distance_squared <= cutoff_squared) ? 1.0 : 0.0;
      } else if (shape == FrequencyFilterShape::kButterworth) {
        // 1 / (1 + (D / D0)^(2n)), with (D / D0)^2 multiplied in n times.
        const double ratio_squared = distance_squared / cutoff_squared;
        double power = 1.0;

        for (int k = 0; k < order; ++k) {
          power *= ratio_squared;
        }

        lowpass = 1.0 / (1.0 + power);
      } else {
        lowpass = std::exp(-distance_squared / (2.0 * cutoff_squared));
      }

      // A highpass filter lets through exactly what the lowpass blocks.
      const double value =
          (type == FrequencyFilterType::kLowpass) ? lowpass : 1.0 - lowpass;

      filter_row[column] = static_cast<float>(value);
    }
  }

  return filter;
}

}  // namespace

cv::Mat affineTransformImage(const cv::Mat& image,
                             const double rotation_degrees,
                             const double scale, const double shift_x,
                             const double shift_y,
                             const Interpolation interpolation) {
  validateImage(image, "affineTransformImage()");

  if (scale <= 0.0) {
    throw std::invalid_argument(
        "affineTransformImage(): scale must be greater than 0");
  }

  const double center_x = (image.cols - 1) / 2.0;
  const double center_y = (image.rows - 1) / 2.0;

  // Read right to left: move the center to the origin, scale, rotate,
  // then move back (plus the user's shift).
  const Matrix3 forward = multiply(
      translationMatrix(center_x + shift_x, center_y + shift_y),
      multiply(rotationMatrix(rotation_degrees * kPi / 180.0),
               multiply(scaleMatrix(scale, scale),
                        translationMatrix(-center_x, -center_y))));

  return warpWithInverseMapping(image, forward, interpolation);
}

cv::Mat perspectiveTransformImage(const cv::Mat& image, const double keystone,
                                  const Interpolation interpolation) {
  validateImage(image, "perspectiveTransformImage()");

  if (keystone <= -0.5 || keystone >= 0.5) {
    throw std::invalid_argument(
        "perspectiveTransformImage(): keystone must be in (-0.5, 0.5)");
  }

  const double right = image.cols - 1;
  const double bottom = image.rows - 1;

  const double top_inset = (keystone > 0.0 ? keystone : 0.0) * right;
  const double bottom_inset = (keystone < 0.0 ? -keystone : 0.0) * right;

  // Corners in the order: top-left, top-right, bottom-right, bottom-left.
  const double source[4][2] = {{0, 0}, {right, 0}, {right, bottom},
                               {0, bottom}};
  const double destination[4][2] = {{top_inset, 0},
                                    {right - top_inset, 0},
                                    {right - bottom_inset, bottom},
                                    {bottom_inset, bottom}};

  const Matrix3 forward = homographyFromPoints(source, destination);

  return warpWithInverseMapping(image, forward, interpolation);
}

cv::Mat presetKernel(const SpatialFilterPreset preset) {
  cv::Mat kernel(3, 3, CV_64F);

  double values[9] = {0};

  switch (preset) {
    case SpatialFilterPreset::kBoxBlur:
      for (int n = 0; n < 9; ++n) {
        values[n] = 1.0;
      }
      break;

    case SpatialFilterPreset::kGaussianBlur: {
      const double gaussian[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
      for (int n = 0; n < 9; ++n) {
        values[n] = gaussian[n];
      }
      break;
    }

    case SpatialFilterPreset::kSharpen: {
      const double sharpen[9] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
      for (int n = 0; n < 9; ++n) {
        values[n] = sharpen[n];
      }
      break;
    }

    case SpatialFilterPreset::kEdgeDetect: {
      const double edge[9] = {-1, -1, -1, -1, 8, -1, -1, -1, -1};
      for (int n = 0; n < 9; ++n) {
        values[n] = edge[n];
      }
      break;
    }

    case SpatialFilterPreset::kEmboss: {
      const double emboss[9] = {-2, -1, 0, -1, 1, 1, 0, 1, 2};
      for (int n = 0; n < 9; ++n) {
        values[n] = emboss[n];
      }
      break;
    }
  }

  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      kernel.at<double>(row, column) = values[row * 3 + column];
    }
  }

  // Blurs are written as whole numbers above; scale them to sum to 1.
  return normalizeKernel(kernel);
}

cv::Mat normalizeKernel(const cv::Mat& kernel) {
  double sum = 0.0;

  for (int row = 0; row < kernel.rows; ++row) {
    for (int column = 0; column < kernel.cols; ++column) {
      sum += kernel.at<double>(row, column);
    }
  }

  cv::Mat result = kernel.clone();

  if (sum > -1e-12 && sum < 1e-12) {
    return result;
  }

  for (int row = 0; row < result.rows; ++row) {
    for (int column = 0; column < result.cols; ++column) {
      result.at<double>(row, column) /= sum;
    }
  }

  return result;
}

cv::Mat spatialFilter(const cv::Mat& image, const cv::Mat& kernel) {
  validateImage(image, "spatialFilter()");

  if (kernel.type() != CV_64F || kernel.rows != kernel.cols ||
      kernel.rows % 2 == 0) {
    throw std::invalid_argument(
        "spatialFilter(): kernel must be square, odd-sized, and CV_64F");
  }

  const int radius = kernel.rows / 2;

  cv::Mat output(image.size(), image.type());

  for (int row = 0; row < image.rows; ++row) {
    auto* output_row = output.ptr<cv::Vec3b>(row);

    for (int column = 0; column < image.cols; ++column) {
      double sum[3] = {0.0, 0.0, 0.0};

      // Convolution: g(row, col) = sum of h(i, j) * f(row - i, col - j).
      for (int i = -radius; i <= radius; ++i) {
        const int source_row = clampIndex(row - i, 0, image.rows - 1);
        const auto* source = image.ptr<cv::Vec3b>(source_row);
        const double* weights = kernel.ptr<double>(i + radius);

        for (int j = -radius; j <= radius; ++j) {
          const int source_column = clampIndex(column - j, 0, image.cols - 1);
          const double weight = weights[j + radius];

          sum[0] += weight * source[source_column][0];
          sum[1] += weight * source[source_column][1];
          sum[2] += weight * source[source_column][2];
        }
      }

      for (int channel = 0; channel < 3; ++channel) {
        output_row[column][channel] =
            clampToByte(static_cast<int>(sum[channel] + 0.5));
      }
    }
  }

  return output;
}

cv::Mat frequencyFilter(const cv::Mat& image, const FrequencyFilterType type,
                        const FrequencyFilterShape shape, const double cutoff,
                        const int order) {
  validateImage(image, "frequencyFilter()");

  if (cutoff <= 0.0) {
    throw std::invalid_argument(
        "frequencyFilter(): cutoff must be greater than 0");
  }

  if (order < 1) {
    throw std::invalid_argument(
        "frequencyFilter(): order must be at least 1");
  }

  // The transfer function only depends on the settings and image size, so
  // keep the last one instead of rebuilding it every frame.
  static cv::Mat cached_filter;
  static int cached_rows = 0;
  static int cached_columns = 0;
  static FrequencyFilterType cached_type = FrequencyFilterType::kLowpass;
  static FrequencyFilterShape cached_shape = FrequencyFilterShape::kIdeal;
  static double cached_cutoff = 0.0;
  static int cached_order = 0;

  if (cached_filter.empty() || cached_rows != image.rows ||
      cached_columns != image.cols || cached_type != type ||
      cached_shape != shape || cached_cutoff != cutoff ||
      cached_order != order) {
    cached_filter =
        buildFrequencyFilter(image.rows, image.cols, type, shape, cutoff, order);
    cached_rows = image.rows;
    cached_columns = image.cols;
    cached_type = type;
    cached_shape = shape;
    cached_cutoff = cutoff;
    cached_order = order;
  }

  // Convert to luminance (gray) with the usual weights.
  cv::Mat gray(image.size(), CV_32F);

  for (int row = 0; row < image.rows; ++row) {
    const auto* image_row = image.ptr<cv::Vec3b>(row);
    float* gray_row = gray.ptr<float>(row);

    for (int column = 0; column < image.cols; ++column) {
      gray_row[column] = static_cast<float>(0.114 * image_row[column][0] +
                                            0.587 * image_row[column][1] +
                                            0.299 * image_row[column][2]);
    }
  }

  // Forward Fourier transform (library call; the filtering is ours).
  cv::Mat spectrum;
  cv::dft(gray, spectrum, cv::DFT_COMPLEX_OUTPUT);

  // Multiply real and imaginary parts by H(u, v).
  for (int row = 0; row < spectrum.rows; ++row) {
    auto* spectrum_row = spectrum.ptr<cv::Vec2f>(row);
    const float* filter_row = cached_filter.ptr<float>(row);

    for (int column = 0; column < spectrum.cols; ++column) {
      spectrum_row[column][0] *= filter_row[column];
      spectrum_row[column][1] *= filter_row[column];
    }
  }

  // Inverse transform back to an image.
  cv::Mat filtered;
  cv::dft(spectrum, filtered,
          cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);

  cv::Mat output(image.size(), image.type());

  for (int row = 0; row < image.rows; ++row) {
    const float* filtered_row = filtered.ptr<float>(row);
    auto* output_row = output.ptr<cv::Vec3b>(row);

    for (int column = 0; column < image.cols; ++column) {
      const uchar value =
          clampToByte(static_cast<int>(filtered_row[column] + 0.5f));

      output_row[column] = cv::Vec3b(value, value, value);
    }
  }

  return output;
}

}  // namespace photo_booth
