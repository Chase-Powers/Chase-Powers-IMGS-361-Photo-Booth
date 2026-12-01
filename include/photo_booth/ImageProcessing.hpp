#pragma once

#include <opencv2/core.hpp>

namespace photo_booth {

/**
 * @brief Calculates the histogram of each channel of an 8-bit BGR image.
 *
 * Channel histograms are returned in the rows of a 3x256 CV_32S.
 */
cv::Mat calcHist(const cv::Mat& image);

/**
 * @brief Swaps the blue and red channels of an 8-bit BGR image.
 */
cv::Mat swapRedBlueChannels(const cv::Mat& image);

/**
 * @brief Inverts every channel of an 8-bit BGR image.
 *
 * Each output channel value is 255 minus the corresponding input value.
 */
cv::Mat invertImage(const cv::Mat& image);

/**
 * @brief Uniformly quantizes every channel of an 8-bit BGR image to
 *        `levels` gray levels.
 *
 * Reduces each digital count to one of `levels` evenly spaced values by
 * clearing its low-order bits, then rescales back to 0-255. `levels` must
 * be a power of two between 2 and 256.
 *
 * If `applied_lut` is non-null, the 256-entry lookup table that was
 * applied is copied into it.
 *
 * @throws std::invalid_argument if `levels` is not a power of two in
 *         [2, 256].
 */
cv::Mat uniformQuantize(const cv::Mat& image, int levels,
                        cv::Mat* applied_lut = nullptr);

/**
 * @brief Quantizes every channel of an 8-bit BGR image to `levels` gray
 *        levels using Improved Gray-Scale (IGS) quantization.
 *
 * Same reduction as uniformQuantize(), but the remainder discarded when
 * quantizing each pixel is carried forward and added to the next pixel in
 * the row. This diffuses the rounding error instead of discarding it,
 * which breaks up the banding that plain uniform quantization produces.
 * The carried remainder is tracked per channel and reset to zero at the
 * start of every row.
 *
 * Since the output depends on this running remainder and not just the
 * input value, IGS has no equivalent lookup table, so there is no
 * `applied_lut` parameter here.
 *
 * `levels` must be a power of two between 2 and 256.
 *
 * @throws std::invalid_argument if `levels` is not a power of two in
 *         [2, 256].
 */
cv::Mat igsQuantize(const cv::Mat& image, int levels);

/**
 * @brief Performs classic histogram equalization on an 8-bit BGR image.
 *
 * Builds one histogram over all three channels combined, converts it to a
 * cumulative distribution function (CDF), and applies the resulting
 * lookup table (`lut[k] = round(255 * CDF(k))`) identically to blue,
 * green, and red. Sharing one lookup table across channels keeps the
 * image's color balance intact while spreading the brightness range out.
 *
 * If `applied_lut` is non-null, the lookup table that was applied is
 * copied into it.
 */
cv::Mat equalizeHistogram(const cv::Mat& image, cv::Mat* applied_lut = nullptr);

/**
 * How a geometric transform picks the digital count for a position that
 * falls between source pixels.
 */
enum class Interpolation { kNearest, kBilinear };

/**
 * @brief Rotates, scales, and shifts an 8-bit BGR image (an affine
 *        transform) about the image center.
 *
 * Uses inverse mapping: for every output pixel, the matching source
 * position is computed and sampled with `interpolation`. Positions that
 * land outside the source image become black.
 *
 * @param rotation_degrees Positive values rotate clockwise.
 * @param scale            Zoom factor, must be greater than 0.
 * @param shift_x          Horizontal shift in pixels (positive = right).
 * @param shift_y          Vertical shift in pixels (positive = down).
 *
 * @throws std::invalid_argument if `scale` is not greater than 0.
 */
cv::Mat affineTransformImage(const cv::Mat& image, double rotation_degrees,
                             double scale, double shift_x, double shift_y,
                             Interpolation interpolation);

/**
 * @brief Applies a keystone-style perspective transform to an 8-bit BGR
 *        image.
 *
 * The four image corners are mapped to a trapezoid. A positive `keystone`
 * pulls the top corners toward the center by that fraction of the image
 * width; a negative value pulls the bottom corners in instead. The 3x3
 * homography is solved from the four corner pairs, then applied with
 * inverse mapping like affineTransformImage().
 *
 * @param keystone Fraction of the width in the range (-0.5, 0.5).
 *
 * @throws std::invalid_argument if `keystone` is outside (-0.5, 0.5).
 */
cv::Mat perspectiveTransformImage(const cv::Mat& image, double keystone,
                                  Interpolation interpolation);


/**
 * @brief Unwraps the image around its center into a log polar view.
 *
 * Tilting the camera slides the view up/down, and zooming slides it left/right.
 * 
 */
cv::Mat logPolarTransform(const cv::Mat& image, Interpolation interpolation);

/**
 * The built-in spatial filter kernels.
 */
enum class SpatialFilterPreset {
  kBoxBlur,
  kGaussianBlur,
  kSharpen,
  kEdgeDetect,
  kEmboss
};

/**
 * @brief Returns the 3x3 CV_64F kernel for a preset spatial filter.
 */
cv::Mat presetKernel(SpatialFilterPreset preset);

/**
 * @brief Scales a kernel so its weights add up to 1 (keeps the overall
 *        brightness the same). A kernel whose weights add up to 0, such as
 *        an edge detector, is returned unchanged.
 */
cv::Mat normalizeKernel(const cv::Mat& kernel);

/**
 * @brief Convolves every channel of an 8-bit BGR image with a kernel.
 *
 * `kernel` must be a square CV_64F matrix with an odd side length. Pixels
 * past the image border are replaced by the nearest edge pixel. Results
 * are rounded and limited to 0-255.
 *
 * @throws std::invalid_argument if the kernel is not square, odd-sized,
 *         and CV_64F.
 */
cv::Mat spatialFilter(const cv::Mat& image, const cv::Mat& kernel);

enum class FrequencyFilterType { kLowpass, kHighpass };
enum class FrequencyFilterShape { kIdeal, kButterworth, kGaussian };

/**
 * @brief Lowpass or highpass filters an image in the frequency domain.
 *
 * The image is converted to luminance, Fourier transformed, multiplied by
 * the filter transfer function, and transformed back. The result is
 * returned as a gray image stored in all three channels.
 *
 * @param cutoff Cutoff frequency D0 (distance from zero frequency, in
 *               frequency-plane samples). Must be greater than 0.
 * @param order  Butterworth order (ignored by the other shapes).
 *
 * @throws std::invalid_argument if `cutoff` is not greater than 0 or
 *         `order` is less than 1.
 */
cv::Mat frequencyFilter(const cv::Mat& image, FrequencyFilterType type,
                        FrequencyFilterShape shape, double cutoff,
                        int order = 2);

/**
 * @brief Finds corners with the Harris method and draws a red circle on each one.
 *
 * Finds how much the brightness changes left/right and up/down around each pixel. 
 * If it changes a lot in both directions, the pixel is a corner. 
 * Only the strongest corners are kept, and only one per spot.
 *
 * @param threshold How strong a corner has to be compared to the
 *                  strongest one in the frame.
 * @param k         Harris tuning number.
 *
 * @throws std::invalid_argument if `threshold` is not between 0 and 1.
 */
cv::Mat harrisCorners(const cv::Mat& image, double threshold, double k = 0.04);

/**
 * @brief Finds corners with the FAST method and draws a green circle on each one.
 *
 * Looks at a ring of 16 pixels around each pixel. If 9 of them in a row
 * are all much brighter or all much darker than the middle pixel, the
 * middle pixel is a corner.
 *
 * @param threshold How much brighter or darker.
 *
 * @throws std::invalid_argument if `threshold` is not between 1 and 255.
 */
cv::Mat fastCorners(const cv::Mat& image, int threshold);

enum class ClassifierType { kMinimumDistance, kCosine };

/**
 * @brief Sorts every pixel into a color class and paints it that class's color.
 *
 * kMinimumDistance picks the class color that is closest to the pixel.
 * kCosine picks the class color that points the same way as the pixel.
 * it ignores how bright or dark the pixel is.
 */
cv::Mat classifyPixels(const cv::Mat& image, ClassifierType type);

}  // namespace photo_booth
