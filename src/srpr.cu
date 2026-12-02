#include "drizzle.h"
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/core/cuda_types.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/types.hpp>
#include <opencv2/opencv.hpp>
#include <vector_types.h>

__device__ void newtonStep(cv::cuda::PtrStepSz<float2> src,
                          float& shiftx, float& shifty) {
  const float M = static_cast<float>(src.cols);
  const float W = (M - 1) * 2.0f;
  const float N = static_cast<float>(src.rows);

  float k_gradient = 0, l_gradient = 0, hessiankk = 0, hessianll = 0,
        hessiankl = 0;

  for (int k = 0; k < N; k++) {
    for (int l = 0; l < M; l++) {
      int kk = (k < N / 2) ? k : k - N;
      int ll = l;

      const float w = (l == 0 || l == W / 2) ? 1.0f : 2.0f;

      const float omega_k = 2.0f * CV_PI * static_cast<float>(kk) / N;
      const float omega_l = 2.0f * CV_PI * static_cast<float>(ll) / W;

      const float shiftrad = omega_l * shiftx + omega_k * shifty;

      const float coseshift =
          std::cos(shiftrad); // optimise the cos/sin with caching
      const float sineshift = std::sin(shiftrad);

      const float2 S = src(k, l);

      k_gradient += -omega_k * (S.y * coseshift + S.x * sineshift) * w;
      l_gradient += -omega_l * (S.y * coseshift + S.x * sineshift) * w;

      hessiankk +=
          (omega_k * omega_k) * (S.x * coseshift - S.y * sineshift) * w;
      hessianll +=
          (omega_l * omega_l) * (S.x * coseshift - S.y * sineshift) * w;
      hessiankl +=
          (omega_k * omega_l) * (S.x * coseshift - S.y * sineshift) * w;
    }
  }

  float multiplier = 1.0f / ((hessianll * hessiankk) - (hessiankl * hessiankl));

  float shiftxestimate = shiftx - multiplier * (k_gradient * hessiankl -
                                                     l_gradient * hessiankk);
  float shiftyestimate = shifty - multiplier * (l_gradient * hessiankl -
                                                     k_gradient * hessianll);

  shiftx = shiftxestimate;
  shifty = shiftyestimate;
}

__global__ void refine(cv::cuda::PtrStepSz<float2> src,
                       cv::cuda::PtrStepSz<int> shift, cv::cuda::PtrStepSz<float> dst) {
  const int maxIteration = 10;
  const int imgWidth = (src.cols - 1) * 2;

  float shiftx = static_cast<float>(shift(1, 0) % imgWidth);
  float shifty = static_cast<float>(shift(1, 0) / imgWidth);

  for (int i = 0; i < maxIteration; i++) {
    newtonStep(src, shiftx, shifty);
  }

  dst(0,0) = shiftx;
  dst(1,0) = shifty;
}

void refineCrossCorelation(const cv::cuda::GpuMat &src,
                           cv::cuda::GpuMat &maxLoc, cv::cuda::GpuMat &dst, cv::cuda::Stream &stream) {
  CV_Assert(src.type() == CV_32FC2);

  dst.create(2, 1, CV_32F);

  cudaStream_t s = cv::cuda::StreamAccessor::getStream(stream);

  refine<<<1, 1, 0, s>>>(src, maxLoc, dst);
}
