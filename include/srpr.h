// SRPR (subpixel registration peak refinement)

#include <opencv2/core/cuda.hpp>
#include <opencv2/core/types.hpp>
// src - cross correlation surface
// p0 - starting estimate
inline void
refineCrossCorelation(const cv::cuda::GpuMat &src, cv::cuda::GpuMat& maxLoc,
                      cv::cuda::Stream &stream = cv::cuda::Stream::Null());
