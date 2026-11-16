#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

double squared_distance(const double* point, const double* center, int dimensions) {
    double distance = 0;
    for (int j = 0; j < dimensions; ++j) {
        const double delta = point[j] - center[j];
        distance += delta * delta;
    }
    return distance;
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("Usage: kmeans_serial N K D seed");
        const int n = std::stoi(argv[1]);
        const int k = std::stoi(argv[2]);
        const int d = std::stoi(argv[3]);
        const unsigned seed = std::stoul(argv[4]);
        if (n < 1 || k < 1 || k > n || d < 1 || d > 65536)
            throw std::runtime_error("Require N >= K >= 1 and 1 <= D <= 65536");

        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> location(-5, 5);
        std::normal_distribution<double> noise(0, 1.4);
        std::vector<double> means(size_t(k) * d), points(size_t(n) * d);
        for (auto& coordinate : means) coordinate = location(rng);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j)
                points[size_t(i) * d + j] = means[size_t(i % k) * d + j] + noise(rng);

        std::vector<int> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<double> centers(size_t(k) * d);
        for (int c = 0; c < k; ++c) {
            std::uniform_int_distribution<int> select(c, n - 1);
            std::swap(indices[c], indices[select(rng)]);
            std::copy_n(points.data() + size_t(indices[c]) * d, d, centers.data() + size_t(c) * d);
        }

        const auto start = std::chrono::steady_clock::now();
        std::vector<int> labels(n, -1), counts(k);
        std::vector<double> sums(size_t(k) * d);
        constexpr int max_iterations = 200;
        int iterations = 0;
        bool converged = false;
        while (iterations < max_iterations) {
            // 1. Assign each point to the closest center.
            int changed = 0;
            for (int i = 0; i < n; ++i) {
                const auto* point = points.data() + size_t(i) * d;
                int label = 0;
                double best = std::numeric_limits<double>::infinity();
                for (int c = 0; c < k; ++c) {
                    const double score = squared_distance(point, centers.data() + size_t(c) * d, d);
                    if (score < best) {
                        best = score;
                        label = c;
                    }
                }
                changed += labels[i] != label;
                labels[i] = label;
            }
            ++iterations;
            if (changed == 0) {
                converged = true;
                break;
            }

            // 2. Accumulate the coordinate sums and counts for each cluster.
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(sums.begin(), sums.end(), 0.0);
            for (int i = 0; i < n; ++i) {
                const int c = labels[i];
                ++counts[c];
                for (int j = 0; j < d; ++j)
                    sums[size_t(c) * d + j] += points[size_t(i) * d + j];
            }

            // 3. Update nonempty clusters. Empty clusters retain their centers.
            for (int c = 0; c < k; ++c) {
                if (counts[c] == 0) continue;
                for (int j = 0; j < d; ++j)
                    centers[size_t(c) * d + j] = sums[size_t(c) * d + j] / counts[c];
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        double sse = 0;
        for (int i = 0; i < n; ++i)
            sse += squared_distance(points.data() + size_t(i) * d,
                                    centers.data() + size_t(labels[i]) * d, d);

        std::cout << "n,k,d,seed,iterations,converged,ms,sse\n" << std::setprecision(12)
                  << n << ',' << k << ',' << d << ',' << seed << ',' << iterations << ','
                  << converged << ',' << ms << ',' << sse << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
