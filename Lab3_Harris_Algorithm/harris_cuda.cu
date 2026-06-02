#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;    \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

static constexpr float HARRIS_ALPHA = 0.04f;

// Gaussian 3x3, sigma = 1
// Одни и те же веса используются на CPU и GPU
__host__ __device__ static inline float gaussianWeight3x3(int dx, int dy) {
    const int ax = dx < 0 ? -dx : dx;
    const int ay = dy < 0 ? -dy : dy;

    if (ax == 0 && ay == 0) return 0.15915494309189535f;
    if ((ax == 1 && ay == 0) || (ax == 0 && ay == 1)) return 0.09653235263005391f;
    return 0.05854983152431917f;
}

__host__ __device__ static inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// CPU implementation

static inline float readGrayCPU(const cv::Mat& img, int x, int y) {
    x = clampInt(x, 0, img.cols - 1);
    y = clampInt(y, 0, img.rows - 1);
    return static_cast<float>(img.at<unsigned char>(y, x));
}

static inline float harrisRCPU(const cv::Mat& img, int x, int y) {
    float sxx = 0.0f;
    float syy = 0.0f;
    float sxy = 0.0f;

    for (int wy = -1; wy <= 1; ++wy) {
        for (int wx = -1; wx <= 1; ++wx) {
            const int px = x + wx;
            const int py = y + wy;

            const float ix = 0.5f * (readGrayCPU(img, px + 1, py) - readGrayCPU(img, px - 1, py));
            const float iy = 0.5f * (readGrayCPU(img, px, py + 1) - readGrayCPU(img, px, py - 1));
            const float w = gaussianWeight3x3(wx, wy);

            sxx += w * ix * ix;
            syy += w * iy * iy;
            sxy += w * ix * iy;
        }
    }

    const float det = sxx * syy - sxy * sxy;
    const float trace = sxx + syy;

    return det - HARRIS_ALPHA * trace * trace;
}

struct HarrisResult {
    cv::Mat outputBGR;
    std::vector<unsigned char> mask;
    int corners = 0;
};

HarrisResult runHarrisCPU(const cv::Mat& gray, float threshold) {
    const int width = gray.cols;
    const int height = gray.rows;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    std::vector<float> response(pixels, 0.0f);
    std::vector<unsigned char> mask(pixels, 0);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            response[static_cast<size_t>(y) * width + x] = harrisRCPU(gray, x, y);
        }
    }

    int corners = 0;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = static_cast<size_t>(y) * width + x;
            const float center = response[idx];

            bool isCorner = center > threshold;

            if (isCorner) {
                const float eps = std::max(1e-4f, std::fabs(center) * 1e-6f);

                for (int dy = -1; dy <= 1 && isCorner; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;

                        const int nx = clampInt(x + dx, 0, width - 1);
                        const int ny = clampInt(y + dy, 0, height - 1);
                        const float other = response[static_cast<size_t>(ny) * width + nx];

                        if (other > center + eps) {
                            isCorner = false;
                            break;
                        }

                        // Если значения почти равны, оставляем один пиксель
                        // по правилу "верхний/левый выигрывает".
                        if (std::fabs(other - center) <= eps) {
                            if (ny < y || (ny == y && nx < x)) {
                                isCorner = false;
                                break;
                            }
                        }
                    }
                }
            }

            if (isCorner) {
                mask[idx] = 255;
                ++corners;
            }
        }
    }

    cv::Mat output;
    cv::cvtColor(gray, output, cv::COLOR_GRAY2BGR);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = static_cast<size_t>(y) * width + x;

            if (mask[idx]) {
                output.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255); // BGR red
            }
        }
    }

    return {output, mask, corners};
}

// GPU implementation

__device__ static inline unsigned char readGrayTex(cudaTextureObject_t tex, int x, int y) {
    return tex2D<unsigned char>(tex, static_cast<float>(x), static_cast<float>(y));
}

__global__ void computeHarrisResponseKernel(cudaTextureObject_t tex,
                                            float* response,
                                            int width,
                                            int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sxx = 0.0f;
    float syy = 0.0f;
    float sxy = 0.0f;

    for (int wy = -1; wy <= 1; ++wy) {
        for (int wx = -1; wx <= 1; ++wx) {
            const int px = x + wx;
            const int py = y + wy;

            // Границы обрабатываются hardware clamp через texture object.
            const float left  = static_cast<float>(readGrayTex(tex, px - 1, py));
            const float right = static_cast<float>(readGrayTex(tex, px + 1, py));
            const float up    = static_cast<float>(readGrayTex(tex, px, py - 1));
            const float down  = static_cast<float>(readGrayTex(tex, px, py + 1));

            const float ix = 0.5f * (right - left);
            const float iy = 0.5f * (down - up);
            const float w = gaussianWeight3x3(wx, wy);

            sxx += w * ix * ix;
            syy += w * iy * iy;
            sxy += w * ix * iy;
        }
    }

    const float det = sxx * syy - sxy * sxy;
    const float trace = sxx + syy;

    response[static_cast<size_t>(y) * width + x] = det - HARRIS_ALPHA * trace * trace;
}

__global__ void nonMaxSuppressionKernel(cudaTextureObject_t tex,
                                        const float* response,
                                        unsigned char* mask,
                                        uchar3* output,
                                        int width,
                                        int height,
                                        float threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const size_t idx = static_cast<size_t>(y) * width + x;
    const float center = response[idx];

    bool isCorner = center > threshold;

    if (isCorner) {
        const float eps = fmaxf(1e-4f, fabsf(center) * 1e-6f);

        for (int dy = -1; dy <= 1 && isCorner; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;

                const int nx = clampInt(x + dx, 0, width - 1);
                const int ny = clampInt(y + dy, 0, height - 1);
                const float other = response[static_cast<size_t>(ny) * width + nx];

                if (other > center + eps) {
                    isCorner = false;
                    break;
                }

                if (fabsf(other - center) <= eps) {
                    if (ny < y || (ny == y && nx < x)) {
                        isCorner = false;
                        break;
                    }
                }
            }
        }
    }

    const unsigned char gray = readGrayTex(tex, x, y);

    if (isCorner) {
        mask[idx] = 255;
        output[idx] = make_uchar3(0, 0, 255); // BGR red
    } else {
        mask[idx] = 0;
        output[idx] = make_uchar3(gray, gray, gray);
    }
}

struct GPUResult {
    HarrisResult result;

    int warmupRuns = 0;
    int measuredRuns = 0;

    double kernelAvgMs = 0.0;
    double kernelMinMs = 0.0;
    double kernelMaxMs = 0.0;
    double kernelStdMs = 0.0;

    // Среднее wall-время только измеряемого блока kernel launch
    double wallAvgMs = 0.0;

    // Полное время всего GPU-бенчмарка:
    // cudaMallocArray, H2D copy, texture setup, cudaMalloc,
    // warm-up, measured runs, D2H copy, free/destroy.
    double totalPipelineMs = 0.0;
};

GPUResult runHarrisGPU(const cv::Mat& gray,
                       float threshold,
                       int warmupRuns,
                       int measuredRuns) {
    auto totalPipelineStart = std::chrono::high_resolution_clock::now();

    warmupRuns = std::max(0, warmupRuns);
    measuredRuns = std::max(1, measuredRuns);

    const int width = gray.cols;
    const int height = gray.rows;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    cudaArray_t imageArray = nullptr;
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<unsigned char>();

    CHECK_CUDA(cudaMallocArray(&imageArray, &channelDesc, width, height));

    CHECK_CUDA(cudaMemcpy2DToArray(imageArray,
                                   0,
                                   0,
                                   gray.ptr<unsigned char>(),
                                   gray.step,
                                   width * sizeof(unsigned char),
                                   height,
                                   cudaMemcpyHostToDevice));

    cudaResourceDesc resourceDesc{};
    resourceDesc.resType = cudaResourceTypeArray;
    resourceDesc.res.array.array = imageArray;

    cudaTextureDesc textureDesc{};
    textureDesc.addressMode[0] = cudaAddressModeClamp;
    textureDesc.addressMode[1] = cudaAddressModeClamp;
    textureDesc.filterMode = cudaFilterModePoint;
    textureDesc.readMode = cudaReadModeElementType;
    textureDesc.normalizedCoords = 0;

    cudaTextureObject_t textureObject = 0;
    CHECK_CUDA(cudaCreateTextureObject(&textureObject, &resourceDesc, &textureDesc, nullptr));

    float* d_response = nullptr;
    unsigned char* d_mask = nullptr;
    uchar3* d_output = nullptr;

    CHECK_CUDA(cudaMalloc(&d_response, pixels * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, pixels * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_output, pixels * sizeof(uchar3)));

    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);

    auto launchKernels = [&]() {
        computeHarrisResponseKernel<<<grid, block>>>(textureObject,
                                                     d_response,
                                                     width,
                                                     height);
        CHECK_CUDA(cudaGetLastError());

        nonMaxSuppressionKernel<<<grid, block>>>(textureObject,
                                                 d_response,
                                                 d_mask,
                                                 d_output,
                                                 width,
                                                 height,
                                                 threshold);
        CHECK_CUDA(cudaGetLastError());
    };

    // Warm-up: эти запуски не входят в статистику kernelAvgMs
    for (int i = 0; i < warmupRuns; ++i) {
        launchKernels();
    }

    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t startEvent;
    cudaEvent_t stopEvent;

    CHECK_CUDA(cudaEventCreate(&startEvent));
    CHECK_CUDA(cudaEventCreate(&stopEvent));

    std::vector<float> kernelTimes;
    kernelTimes.reserve(measuredRuns);

    auto wallStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < measuredRuns; ++i) {
        CHECK_CUDA(cudaEventRecord(startEvent, 0));

        launchKernels();

        CHECK_CUDA(cudaEventRecord(stopEvent, 0));
        CHECK_CUDA(cudaEventSynchronize(stopEvent));

        float elapsedMs = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&elapsedMs, startEvent, stopEvent));

        kernelTimes.push_back(elapsedMs);
    }

    auto wallEnd = std::chrono::high_resolution_clock::now();

    const double wallBatchMs =
        std::chrono::duration<double, std::milli>(wallEnd - wallStart).count();

    double sum = 0.0;
    double minVal = static_cast<double>(kernelTimes[0]);
    double maxVal = static_cast<double>(kernelTimes[0]);

    for (float t : kernelTimes) {
        const double value = static_cast<double>(t);
        sum += value;
        minVal = std::min(minVal, value);
        maxVal = std::max(maxVal, value);
    }

    const double avg = sum / static_cast<double>(kernelTimes.size());

    double variance = 0.0;

    for (float t : kernelTimes) {
        const double diff = static_cast<double>(t) - avg;
        variance += diff * diff;
    }

    variance /= static_cast<double>(kernelTimes.size());

    const double stddev = std::sqrt(variance);

    cv::Mat output(height, width, CV_8UC3);
    std::vector<unsigned char> mask(pixels, 0);

    CHECK_CUDA(cudaMemcpy(output.data,
                          d_output,
                          pixels * sizeof(uchar3),
                          cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemcpy(mask.data(),
                          d_mask,
                          pixels * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    int corners = 0;

    for (unsigned char v : mask) {
        if (v) ++corners;
    }

    CHECK_CUDA(cudaEventDestroy(startEvent));
    CHECK_CUDA(cudaEventDestroy(stopEvent));

    CHECK_CUDA(cudaFree(d_response));
    CHECK_CUDA(cudaFree(d_mask));
    CHECK_CUDA(cudaFree(d_output));

    CHECK_CUDA(cudaDestroyTextureObject(textureObject));
    CHECK_CUDA(cudaFreeArray(imageArray));

    auto totalPipelineEnd = std::chrono::high_resolution_clock::now();

    GPUResult gpuResult;
    gpuResult.result = {output, mask, corners};
    gpuResult.warmupRuns = warmupRuns;
    gpuResult.measuredRuns = measuredRuns;
    gpuResult.kernelAvgMs = avg;
    gpuResult.kernelMinMs = minVal;
    gpuResult.kernelMaxMs = maxVal;
    gpuResult.kernelStdMs = stddev;
    gpuResult.wallAvgMs = wallBatchMs / static_cast<double>(measuredRuns);
    gpuResult.totalPipelineMs =
        std::chrono::duration<double, std::milli>(
            totalPipelineEnd - totalPipelineStart
        ).count();

    return gpuResult;
}

// Main

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  ./harris_cuda <input_image> <threshold> [output_gpu.png] [output_cpu.png] [gpu_warmup_runs] [gpu_measured_runs]\n\n"
                  << "Example:\n"
                  << "  ./harris_cuda test_harris.png 10000000 harris_gpu.png harris_cpu.png 5 30\n";
        return EXIT_FAILURE;
    }

    const std::string inputPath = argv[1];
    const float threshold = std::stof(argv[2]);
    const std::string outputGPUPath = argc >= 4 ? argv[3] : "harris_output_gpu.png";
    const std::string outputCPUPath = argc >= 5 ? argv[4] : "harris_output_cpu.png";

    const int gpuWarmupRuns = argc >= 6 ? std::stoi(argv[5]) : 5;
    const int gpuMeasuredRuns = argc >= 7 ? std::stoi(argv[6]) : 30;

    cv::Mat gray = cv::imread(inputPath, cv::IMREAD_GRAYSCALE);

    if (gray.empty()) {
        std::cerr << "Could not read image: " << inputPath << std::endl;
        return EXIT_FAILURE;
    }

    if (!gray.isContinuous()) {
        gray = gray.clone();
    }

    std::cout << "Input image: " << inputPath << std::endl;
    std::cout << "Image size: " << gray.cols << " x " << gray.rows << std::endl;
    std::cout << "Threshold: " << std::fixed << std::setprecision(2) << threshold << std::endl;
    std::cout << "Harris alpha: " << HARRIS_ALPHA << std::endl;
    std::cout << "GPU warm-up runs requested: " << gpuWarmupRuns << std::endl;
    std::cout << "GPU measured runs requested: " << gpuMeasuredRuns << std::endl;

    auto cpuStart = std::chrono::high_resolution_clock::now();

    HarrisResult cpuResult = runHarrisCPU(gray, threshold);

    auto cpuEnd = std::chrono::high_resolution_clock::now();

    const double cpuMs =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    GPUResult gpuResult = runHarrisGPU(gray,
                                       threshold,
                                       gpuWarmupRuns,
                                       gpuMeasuredRuns);

    bool savedGPU = cv::imwrite(outputGPUPath, gpuResult.result.outputBGR);
    bool savedCPU = cv::imwrite(outputCPUPath, cpuResult.outputBGR);

    if (!savedGPU) {
        std::cerr << "Could not save GPU output image: " << outputGPUPath << std::endl;
        return EXIT_FAILURE;
    }

    if (!savedCPU) {
        std::cerr << "Could not save CPU output image: " << outputCPUPath << std::endl;
        return EXIT_FAILURE;
    }

    size_t mismatches = 0;
    const size_t pixels = static_cast<size_t>(gray.cols) * static_cast<size_t>(gray.rows);

    for (size_t i = 0; i < pixels; ++i) {
        if (cpuResult.mask[i] != gpuResult.result.mask[i]) {
            ++mismatches;
        }
    }

    std::cout << "\n========== REPORT ==========\n";

    std::cout << "CPU execution time: "
              << std::fixed << std::setprecision(3)
              << cpuMs << " ms\n";

    std::cout << "GPU warm-up runs: "
              << gpuResult.warmupRuns << "\n";

    std::cout << "GPU measured runs: "
              << gpuResult.measuredRuns << "\n";

    std::cout << "GPU average kernel execution time: "
              << std::fixed << std::setprecision(3)
              << gpuResult.kernelAvgMs << " ms\n";

    std::cout << "GPU min kernel execution time: "
              << std::fixed << std::setprecision(3)
              << gpuResult.kernelMinMs << " ms\n";

    std::cout << "GPU max kernel execution time: "
              << std::fixed << std::setprecision(3)
              << gpuResult.kernelMaxMs << " ms\n";

    std::cout << "GPU kernel time standard deviation: "
              << std::fixed << std::setprecision(3)
              << gpuResult.kernelStdMs << " ms\n";

    std::cout << "GPU average wall time per measured run: "
              << std::fixed << std::setprecision(3)
              << gpuResult.wallAvgMs << " ms\n";

    std::cout << "GPU total benchmark pipeline time: "
              << std::fixed << std::setprecision(3)
              << gpuResult.totalPipelineMs << " ms\n";

    if (gpuResult.kernelAvgMs > 0.0) {
        std::cout << "Speedup by average GPU kernel time: "
                  << std::fixed << std::setprecision(3)
                  << cpuMs / gpuResult.kernelAvgMs << "x\n";
    }

    std::cout << "CPU corners: " << cpuResult.corners << "\n";
    std::cout << "GPU corners: " << gpuResult.result.corners << "\n";

    if (mismatches == 0) {
        std::cout << "Coincidence report: MATCH, CPU and GPU masks are identical.\n";
    } else {
        const double percent =
            100.0 * static_cast<double>(mismatches) / static_cast<double>(pixels);

        std::cout << "Coincidence report: MISMATCH, different pixels: "
                  << mismatches << " / " << pixels
                  << " (" << std::fixed << std::setprecision(6)
                  << percent << "%)\n";
    }

    std::cout << "GPU output image: " << outputGPUPath << "\n";
    std::cout << "CPU output image: " << outputCPUPath << "\n";
    std::cout << "============================\n";

    return EXIT_SUCCESS;
}
