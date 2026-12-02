#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <sstream>

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Data {
    int n, k, d;
    std::vector<double> x, initial;
};
struct Result {
    std::vector<double> centers;
    std::vector<int> labels;
    int iterations = 0;
    bool converged = false;
    double seconds = 0, inertia = 0;
};
inline double distance(const double* x, const double* center, int d) {
    double sum = 0;
    for (int j = 0; j < d; ++j) {
        const double delta = x[j] - center[j];
        sum += delta * delta;
    }
    return sum;
}

int nearest(const Data& data, const std::vector<double>& centers, int i) {
    const auto* x = data.x.data() + size_t(i) * data.d;
    double best = std::numeric_limits<double>::infinity();
    int label = 0;
    for (int c = 0; c < data.k; ++c) {
        const double score = distance(x, centers.data() + size_t(c) * data.d, data.d);
        if (score < best) {
            best = score;
            label = c;
        }
    }
    return label;
}

void accumulate(const Data& data, int i, int c, double* totals) {
    const size_t base = size_t(c) * (data.d + 1);
    totals[base] += 1;
    for (int j = 0; j < data.d; ++j)
        totals[base + 1 + j] += data.x[size_t(i) * data.d + j];
}

void update_center(const Data& data, const double* totals, std::vector<double>& centers, int c) {
    const size_t base = size_t(c) * (data.d + 1);
    if (!totals[base]) return;
    for (int j = 0; j < data.d; ++j)
        centers[size_t(c) * data.d + j] = totals[base + 1 + j] / totals[base];
}

Data generate(int n, int k, int d, unsigned seed) {
    Data data{n, k, d, std::vector<double>(size_t(n) * d), std::vector<double>(size_t(k) * d)};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> location(-5, 5);
    std::normal_distribution<double> noise(0, 1.4);
    std::vector<double> means(size_t(k) * d);
    for (auto& value : means) value = location(rng);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j)
            data.x[size_t(i) * d + j] = means[size_t(i % k) * d + j] + noise(rng);
    // Random distinct input rows, shared by every version and repetition.
    std::vector<int> indices(n);
    for (int i = 0; i < n; ++i) indices[i] = i;
    for (int c = 0; c < k; ++c) {
        std::uniform_int_distribution<int> select(c, n - 1);
        std::swap(indices[c], indices[select(rng)]);
        std::copy_n(data.x.data() + size_t(indices[c]) * d, d, data.initial.data() + size_t(c) * d);
    }
    return data;
}

Result run_serial(const Data& data) {
    const auto start = Clock::now();
    Result result;
    result.centers = data.initial;
    result.labels.assign(data.n, -1);
    std::vector<double> totals(size_t(data.k) * (data.d + 1));
    for (int step = 0; step < 200; ++step) {
        bool changed = false;
        std::fill(totals.begin(), totals.end(), 0);
        for (int i = 0; i < data.n; ++i) {
            const int label = nearest(data, result.centers, i);
            if (label != result.labels[i]) changed = true;
            result.labels[i] = label;
            accumulate(data, i, label, totals.data());
        }
        ++result.iterations;
        result.converged = !changed;
        if (!changed) break;
        for (int c = 0; c < data.k; ++c)
            update_center(data, totals.data(), result.centers, c);
    }
    result.seconds = elapsed(start);
    for (int i = 0; i < data.n; ++i)
        result.inertia += distance(data.x.data() + size_t(i) * data.d,
            result.centers.data() + size_t(result.labels[i]) * data.d, data.d);
    return result;
}

namespace gpu_detail {
using Microsoft::WRL::ComPtr;

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        std::ostringstream message;
        message << operation << " failed (HRESULT 0x" << std::hex << unsigned(hr) << ")";
        throw std::runtime_error(message.str());
    }
}

constexpr char shader_source[] = R"(
cbuffer Shape : register(b0) { uint n, k, d, padding; };
StructuredBuffer<float> points : register(t0);
StructuredBuffer<float> centers : register(t1);
RWStructuredBuffer<int> labels : register(u0);

[numthreads(128, 1, 1)]
void assign(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= n) return;
    float best = 0;
    int label = 0;
    for (uint c = 0; c < k; ++c) {
        precise float score = 0;
        for (uint j = 0; j < d; ++j) {
            float diff = points[i*d+j] - centers[c*d+j];
            score += diff * diff;
        }
        if (c == 0 || score < best) {
            best = score;
            label = c;
        }
    }
    labels[i] = label;
}
)";
}

Result run_gpu(const Data& data) {
    using namespace gpu_detail;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    check(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &level, 1,
          D3D11_SDK_VERSION, &device, nullptr, &context), "Create hardware device");
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    check(device.As(&dxgi), "Query DXGI device");
    check(dxgi->GetAdapter(&adapter), "Query adapter");
    check(adapter->GetDesc(&desc), "Read GPU name");
    std::wcerr << L"Hardware adapter: " << desc.Description << L'\n';

    ComPtr<ID3DBlob> binary, errors;
    HRESULT compiled = D3DCompile(shader_source, sizeof(shader_source)-1, nullptr, nullptr,
        nullptr, "assign", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &binary, &errors);
    if (FAILED(compiled) && errors)
        throw std::runtime_error(static_cast<const char*>(errors->GetBufferPointer()));
    check(compiled, "Compile assignment shader");
    ComPtr<ID3D11ComputeShader> shader;
    check(device->CreateComputeShader(binary->GetBufferPointer(), binary->GetBufferSize(),
                                      nullptr, &shader), "Create compute shader");

    auto make_buffer = [&](UINT bytes, UINT bind, UINT stride, const void* initial) {
        D3D11_BUFFER_DESC spec{};
        spec.ByteWidth = bytes;
        spec.Usage = bind ? D3D11_USAGE_DEFAULT : D3D11_USAGE_STAGING;
        spec.CPUAccessFlags = bind ? 0 : D3D11_CPU_ACCESS_READ;
        spec.BindFlags = bind;
        spec.StructureByteStride = stride;
        spec.MiscFlags = stride ? D3D11_RESOURCE_MISC_BUFFER_STRUCTURED : 0;
        D3D11_SUBRESOURCE_DATA contents{};
        contents.pSysMem = initial;
        ComPtr<ID3D11Buffer> buffer;
        check(device->CreateBuffer(&spec, initial ? &contents : nullptr, &buffer), "Create buffer");
        return buffer;
    };
    const auto start = Clock::now();
    Result result;
    result.centers = data.initial;
    result.labels.assign(data.n, -1);
    std::vector<float> points(data.x.begin(), data.x.end()), centers(data.initial.size());
    const UINT label_bytes = UINT(data.n * sizeof(int));
    const UINT shape[] = {UINT(data.n), UINT(data.k), UINT(data.d), 0};
    auto params = make_buffer(sizeof(shape), D3D11_BIND_CONSTANT_BUFFER, 0, shape);
    auto x = make_buffer(UINT(points.size()*sizeof(float)), D3D11_BIND_SHADER_RESOURCE, 4, points.data());
    auto c = make_buffer(UINT(centers.size()*sizeof(float)), D3D11_BIND_SHADER_RESOURCE, 4, nullptr);
    auto labels = make_buffer(label_bytes, D3D11_BIND_UNORDERED_ACCESS, 4, nullptr);
    auto staging = make_buffer(label_bytes, 0, 0, nullptr);
    ComPtr<ID3D11ShaderResourceView> point_view, center_view;
    ComPtr<ID3D11UnorderedAccessView> label_view;
    check(device->CreateShaderResourceView(x.Get(), nullptr, &point_view), "Bind points");
    check(device->CreateShaderResourceView(c.Get(), nullptr, &center_view), "Bind centers");
    check(device->CreateUnorderedAccessView(labels.Get(), nullptr, &label_view), "Bind labels");
    ID3D11ShaderResourceView* inputs[] = {point_view.Get(), center_view.Get()};
    context->CSSetShader(shader.Get(), nullptr, 0);
    context->CSSetConstantBuffers(0, 1, params.GetAddressOf());
    context->CSSetShaderResources(0, 2, inputs);
    context->CSSetUnorderedAccessViews(0, 1, label_view.GetAddressOf(), nullptr);
    std::vector<double> totals(size_t(data.k) * (data.d + 1));
    for (int step = 0; step < 200; ++step) {
        std::copy(result.centers.begin(), result.centers.end(), centers.begin());
        context->UpdateSubresource(c.Get(), 0, nullptr, centers.data(), 0, 0);
        context->Dispatch((data.n + 127) / 128, 1, 1);
        context->CopyResource(staging.Get(), labels.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        check(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped), "Read GPU labels");
        const int* assigned = static_cast<const int*>(mapped.pData);
        result.converged = std::equal(result.labels.begin(), result.labels.end(), assigned);
        std::copy_n(assigned, data.n, result.labels.begin());
        context->Unmap(staging.Get(), 0);
        ++result.iterations;
        if (result.converged) break;
        std::fill(totals.begin(), totals.end(), 0);
        for (int i = 0; i < data.n; ++i) accumulate(data, i, result.labels[i], totals.data());
        for (int cluster = 0; cluster < data.k; ++cluster)
            update_center(data, totals.data(), result.centers, cluster);
    }
    result.seconds = elapsed(start);
    return result;
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("Usage: kmeans_gpu N K D seed");
        const int n = std::stoi(argv[1]), k = std::stoi(argv[2]), d = std::stoi(argv[3]);
        if (n < 1 || n > 65535 * 128 || k < 1 || k > n || d < 1 || d > 65536 ||
            uint64_t(n) * d > UINT32_MAX / sizeof(float))
            throw std::runtime_error("Unsupported GPU problem size");
        const Data data = generate(n, k, d, std::stoul(argv[4]));
        const auto gpu = run_gpu(data);
        const auto cpu = run_serial(data);
        if (cpu.labels != gpu.labels || cpu.iterations != gpu.iterations ||
            cpu.converged != gpu.converged || cpu.centers != gpu.centers)
            throw std::runtime_error("GPU result differs from double-precision CPU reference");
        std::cout << "GPU assignment + CPU center update: " << gpu.seconds * 1000
                  << " ms; serial CPU: " << cpu.seconds * 1000 << " ms\n"
                  << "Iterations: " << gpu.iterations << ", converged: " << gpu.converged
                  << ", SSE: " << cpu.inertia << "\nCPU verification passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
