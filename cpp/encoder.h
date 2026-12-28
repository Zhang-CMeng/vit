#pragma once
#include "vision.h"
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>
#include <dxgi.h>
#include <wrl/client.h>

namespace inspection {
class Encoder {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "vit"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    QString provider;
    std::vector<float> input = std::vector<float>(2 * 3 * 224 * 224);

    void useDirectML(Ort::SessionOptions &options) {
        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
            throw std::runtime_error("DXGI unavailable");
        int selected = -1;
        SIZE_T largest = 0;
        for (UINT i = 0;; ++i) {
            Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
            if (FAILED(factory->EnumAdapters1(i, &adapter)))
                break;
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                continue;
            if (selected < 0 || desc.DedicatedVideoMemory > largest) {
                selected = int(i);
                largest = desc.DedicatedVideoMemory;
                provider = "DirectML / " + QString::fromWCharArray(desc.Description);
            }
        }
        if (selected < 0)
            throw std::runtime_error("No DirectML adapter");
        options.DisableMemPattern();
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, selected));
    }

  public:
    QString backend() const { return provider; }
    void initialize(const QString &path, const QString &backend) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        if (backend == "dml")
            useDirectML(opts);
        else if (backend == "cpu")
            provider = "CPU";
        else
            throw std::runtime_error("Use VIT_BACKEND=dml or cpu");
        session = Ort::Session(env, path.toStdWString().c_str(), opts);
        auto type = session.GetInputTypeInfo(0);
        auto tensor = type.GetTensorTypeAndShapeInfo();
        if (tensor.GetShape() != std::vector<int64_t>{2, 3, 224, 224} ||
            tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("Expected float32 input [2,3,224,224]");
    }
    float score(const cv::Mat &med, const cv::Mat &im, const Region &region) {
        preprocess(med, region.rect, input.data());
        preprocess(im, region.rect, input.data() + 3 * 224 * 224);
        const int64_t shape[] = {2, 3, 224, 224};
        auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape, 4);
        const char *in[] = {"images"};
        const char *out[] = {"patches"};
        auto result = session.Run(Ort::RunOptions{nullptr}, in, &tensor, 1, out, 1);
        auto info = result[0].GetTensorTypeAndShapeInfo();
        if (info.GetShape() != std::vector<int64_t>{2, 256, 384} ||
            info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("Unexpected ONNX output");
        auto *a = result[0].GetTensorData<float>();
        auto *b = a + 256 * 384;
        float maximum = -1;
        for (int i = 0; i < 256; ++i) {
            float dot = 0;
            for (int j = 0; j < 384; ++j)
                dot += a[i * 384 + j] * b[i * 384 + j];
            if (!std::isfinite(dot))
                throw std::runtime_error("Invalid ONNX score");
            maximum = std::max(maximum, 1 - dot);
        }
        return maximum;
    }
};
} // namespace inspection
