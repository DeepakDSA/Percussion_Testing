#ifndef FFT_ANALYZER_HPP
#define FFT_ANALYZER_HPP

#include <vector>

class FFTAnalyzer {
public:
    FFTAnalyzer(int size = 128);

    void addSample(double value);
    void computeFFT(double dt);

private:
    int windowSize;
    std::vector<double> buffer;
};

#endif