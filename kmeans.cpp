#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

enum Mode { serial, assign_only, split, critical_merge, parallel_merge };
constexpr const char* names[] = {"serial", "assign", "split", "critical", "merge"};
struct Data {
    int n, k, d;
    std::vector<double> x, initial;
};
struct Result {
    std::vector<double> centers;
    std::vector<int> labels;
    int iterations = 0, threads = 1;
    bool converged = false;
    double seconds = 0, assignment = 0, update = 0, inertia = 0;
};
using Observer = std::function<void(const Result&)>;

template<int Dimensions>
inline double distance(const double* x, const double* center, int d) {
    double sum = 0;
    for (int j = 0; j < (Dimensions ? Dimensions : d); ++j) {
        const double delta = x[j] - center[j];
        sum += delta * delta;
    }
    return sum;
}

template<int Dimensions>
int nearest(const Data& data, const std::vector<double>& centers, int i) {
    const auto* x = data.x.data() + size_t(i) * data.d;
    double best = std::numeric_limits<double>::infinity();
    int label = 0;
    for (int c = 0; c < data.k; ++c) {
        const double score = distance<Dimensions>(x, centers.data() + size_t(c) * data.d, data.d);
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

template<int Dimensions>
Result lloyd(const Data& data, Mode mode, int requested, int limit = 200, const Observer& observe = {}) {
    Result result;
    const auto start = Clock::now();
    result.centers = data.initial;
    result.labels.assign(data.n, -1);
    if (observe) observe(result);
    const size_t width = size_t(data.k) * (data.d + 1);
    // At least one cache line separates the writable portions of adjacent rows.
    const size_t stride = ((width + 7) / 8 + 1) * 8;
    std::vector<double> totals(width);
    std::vector<double> partial((mode >= split ? requested : 0) * stride);
    int changed = 0;
    auto assign = [&](int i) {
        const int label = nearest<Dimensions>(data, result.centers, i);
        const int different = result.labels[i] != label;
        result.labels[i] = label;
        return different;
    };

    if (mode <= split) {
        for (int step = 0; step < limit; ++step) {
            changed = 0;
            auto phase = Clock::now();
            if (mode == serial) {
                for (int i = 0; i < data.n; ++i) changed += assign(i);
            } else {
                #pragma omp parallel num_threads(requested) reduction(+:changed)
                {
                    #pragma omp masked
                    result.threads = omp_get_num_threads();
                    #pragma omp for schedule(static)
                    for (int i = 0; i < data.n; ++i) changed += assign(i);
                }
            }
            result.assignment += elapsed(phase);
            result.iterations++;
            if (!changed) {
                result.converged = true;
                if (observe) observe(result);
                break;
            }
            phase = Clock::now();
            std::fill(totals.begin(), totals.end(), 0);
            if (mode == split) {
                #pragma omp parallel num_threads(requested)
                {
                    auto* local = partial.data() + size_t(omp_get_thread_num()) * stride;
                    std::fill_n(local, width, 0);
                    #pragma omp for schedule(static)
                    for (int i = 0; i < data.n; ++i)
                        accumulate(data, i, result.labels[i], local);
                    #pragma omp critical
                    for (size_t j = 0; j < width; ++j) totals[j] += local[j];
                }
            } else {
                for (int i = 0; i < data.n; ++i) accumulate(data, i, result.labels[i], totals.data());
            }
            for (int c = 0; c < data.k; ++c) update_center(data, totals.data(), result.centers, c);
            result.update += elapsed(phase);
            if (observe) observe(result);
        }
    } else {
        #pragma omp parallel num_threads(requested)
        {
            auto* local = partial.data() + size_t(omp_get_thread_num()) * stride;
            #pragma omp masked
            result.threads = omp_get_num_threads();
            for (int step = 0; step < limit; ++step) {
                std::fill_n(local, width, 0);
                #pragma omp for schedule(static) reduction(+:changed)
                for (int i = 0; i < data.n; ++i) {
                    changed += assign(i);
                    accumulate(data, i, result.labels[i], local);
                }
                if (mode == critical_merge) {
                    #pragma omp critical
                    for (size_t j = 0; j < width; ++j) totals[j] += local[j];
                    #pragma omp barrier
                    #pragma omp single
                    {
                        if (changed)
                            for (int c = 0; c < data.k; ++c)
                                update_center(data, totals.data(), result.centers, c);
                        std::fill(totals.begin(), totals.end(), 0);
                    }
                } else {
                    #pragma omp for schedule(static)
                    for (int c = 0; c < data.k; ++c) {
                        if (changed) {
                            const size_t base = size_t(c) * (data.d + 1);
                            for (int j = 0; j <= data.d; ++j) {
                                double sum = 0;
                                for (int t = 0; t < result.threads; ++t)
                                    sum += partial[size_t(t) * stride + base + j];
                                totals[base + j] = sum;
                            }
                            update_center(data, totals.data(), result.centers, c);
                        }
                    }
                }
                #pragma omp single
                {
                    result.iterations++;
                    result.converged = changed == 0;
                    if (observe) observe(result);
                    changed = 0;
                }
                if (result.converged) break;
            }
        }
    }
    result.seconds = elapsed(start);
    for (int i = 0; i < data.n; ++i) {
        const auto label = result.labels[i];
        result.inertia += distance<Dimensions>(data.x.data() + size_t(i) * data.d,
            result.centers.data() + size_t(label) * data.d, data.d);
    }
    return result;
}

Result run(const Data& data, Mode mode, int threads, int limit = 200, const Observer& observe = {}) {
    if (data.d == 2) return lloyd<2>(data, mode, threads, limit, observe);
    if (data.d == 3) return lloyd<3>(data, mode, threads, limit, observe);
    return lloyd<0>(data, mode, threads, limit, observe);
}

template<class T>
void json_array(const std::vector<T>& values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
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

bool close(double a, double b) {
    return std::abs(a - b) <= 1e-9 * std::max({1.0, std::abs(a), std::abs(b)});
}

void verify(const Result& reference, const Result& candidate) {
    if (reference.labels != candidate.labels || reference.iterations != candidate.iterations ||
        reference.converged != candidate.converged || !close(reference.inertia, candidate.inertia) ||
        !std::equal(reference.centers.begin(), reference.centers.end(), candidate.centers.begin(), close))
        throw std::runtime_error("OpenMP result differs from serial");
}

void self_test() {
    const Data ties{3, 3, 1, {0, 0, 10}, {0, 0, 10}};
    for (const Data& data : {ties, Data{1, 1, 1, {7}, {7}}, generate(103, 4, 2, 3),
                             generate(107, 4, 3, 4), generate(113, 5, 9, 5)}) {
        const auto reference = run(data, serial, 1);
        if (!reference.converged) throw std::runtime_error("Expected convergence");
        for (int t : {1, 2, 4, 8})
            for (Mode m : {assign_only, split, critical_merge, parallel_merge}) {
                verify(reference, run(data, m, t));
                verify(run(data, serial, 1, 1), run(data, m, t, 1));
            }
    }
    const auto result = run(ties, parallel_merge, 4);
    if (result.labels != std::vector<int>{0, 0, 2} || result.centers != ties.initial || result.inertia != 0)
        throw std::runtime_error("Tie or empty cluster test failed");
    std::cout << "All correctness tests passed\n";
}


int main(int argc, char** argv) {
    try {
        omp_set_dynamic(0);
        if (argc == 2 && std::string(argv[1]) == "--test") {
            self_test();
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--trace") {
            if (argc != 8) throw std::runtime_error("Usage: kmeans --trace N K D mode threads seed");
            const int n = std::stoi(argv[2]), k = std::stoi(argv[3]), d = std::stoi(argv[4]);
            const int threads = std::stoi(argv[6]);
            if (n < 1 || n > 10000 || k < 1 || k > n || k > 20 ||
                (d != 2 && d != 3) || threads < 1 || threads > 256)
                throw std::runtime_error("Trace requires K <= N <= 10000, K <= 20, D = 2 or 3, threads = 1..256");
            Mode mode = serial;
            bool found = false;
            for (int m = 0; m < 5; ++m)
                if (std::string(argv[5]) == names[m]) { mode = static_cast<Mode>(m); found = true; }
            if (!found) throw std::runtime_error("Unknown mode");
            const auto data = generate(n, k, d, std::stoul(argv[7]));
            std::cout << std::setprecision(17) << "{\"n\":" << n << ",\"k\":" << k << ",\"d\":" << d << ",\"points\":";
            json_array(data.x);
            std::cout << "}" << std::endl;
            const auto result = run(data, mode, threads, 200, [](const Result& frame) {
                std::cout << "{\"iteration\":" << frame.iterations << ",\"converged\":"
                          << (frame.converged ? "true" : "false") << ",\"labels\":";
                json_array(frame.labels);
                std::cout << ",\"centers\":";
                json_array(frame.centers);
                std::cout << "}" << std::endl;
            });
            verify(run(data, serial, 1), result);
            return 0;
        }
        if (argc != 7) throw std::runtime_error("Usage: kmeans N K D repetitions max_threads seed | --test");
        const int n = std::stoi(argv[1]), k = std::stoi(argv[2]), d = std::stoi(argv[3]);
        const int repetitions = std::stoi(argv[4]), max_threads = std::stoi(argv[5]);
        const unsigned seed = std::stoul(argv[6]);
        if (n < 1 || k < 1 || k > n || d < 1 || d > 65536 || repetitions < 1 ||
            max_threads < 1 || max_threads > 256)
            throw std::runtime_error("Invalid experiment parameters");
        const Data data = generate(n, k, d, seed);
        const auto reference = run(data, serial, 1);
        std::vector<std::pair<Mode, int>> variants{{serial, 1}};
        std::vector<int> counts{1};
        for (int t = 2; t <= max_threads; t += (t < 4 ? 1 : t / 2)) counts.push_back(t);
        if (counts.back() != max_threads) counts.push_back(max_threads);
        for (int t : counts)
            for (Mode m : {assign_only, split, critical_merge, parallel_merge}) variants.emplace_back(m, t);
        for (const auto& [m, t] : variants) verify(reference, run(data, m, t));
        std::mt19937 order(seed);
        std::cout << "n,k,d,seed,repeat,mode,threads,iterations,converged,ms,assign_ms,update_ms,sse\n";
        std::cout << std::setprecision(12);
        for (int rep = 1; rep <= repetitions; ++rep) {
            std::shuffle(variants.begin(), variants.end(), order);
            for (const auto& [m, t] : variants) {
                const auto result = run(data, m, t);
                verify(reference, result);
                std::cout << n << ',' << k << ',' << d << ',' << seed << ',' << rep << ','
                          << names[m] << ',' << result.threads << ',' << result.iterations << ','
                          << result.converged << ',' << result.seconds * 1000 << ',';
                if (m <= split) std::cout << result.assignment * 1000 << ',' << result.update * 1000;
                else std::cout << ',';
                std::cout << ',' << result.inertia << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
