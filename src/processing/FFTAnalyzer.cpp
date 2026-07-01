#include "processing/FFTAnalyzer.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>

FFTAnalyzer::FFTAnalyzer(int size) {
    windowSize = size;
}

void FFTAnalyzer::addSample(double value) {
    buffer.push_back(value);

    if (buffer.size() > windowSize) {
        buffer.erase(buffer.begin());
    }
}

void FFTAnalyzer::computeFFT(double dt) {
    if (buffer.size() < windowSize) return;

    // 🔹 Convert to float
    cv::Mat signal(buffer);
    signal.convertTo(signal, CV_32F);

    // 🔹 STEP 1: Remove DC (mean)
    cv::Scalar meanVal = cv::mean(signal);
    signal = signal - meanVal[0];

    // 🔹 STEP 2: Apply Hanning window
    cv::Mat window(signal.rows, 1, CV_32F);
    for (int i = 0; i < signal.rows; i++) {
        window.at<float>(i) = 0.5 * (1 - cos(2 * CV_PI * i / (signal.rows - 1)));
    }
    signal = signal.mul(window);

    // 🔹 STEP 3: FFT
    cv::Mat complexI;
    cv::dft(signal, complexI, cv::DFT_COMPLEX_OUTPUT);

    // 🔹 STEP 4: Magnitude
    std::vector<float> magnitudes;
    for (int i = 0; i < complexI.rows; i++) {
        float real = complexI.at<cv::Vec2f>(i)[0];
        float imag = complexI.at<cv::Vec2f>(i)[1];
        magnitudes.push_back(sqrt(real*real + imag*imag));
    }

    // 🔹 STEP 5: Find peak (ignore very low values)
    int peakIndex = 0;
    float maxVal = 0;

    for (int i = 1; i < magnitudes.size()/2; i++) {
        if (magnitudes[i] > maxVal) {
            maxVal = magnitudes[i];
            peakIndex = i;
        }
    }

    // 🔹 STEP 6: Noise rejection
    if (maxVal < 1e-3) {
        std::cout << "Frequency: ~0 Hz (no motion)\n";
        return;
    }

    // 🔹 STEP 7: Compute frequency
    double freq = peakIndex / (dt * windowSize);

    std::cout << " Dominant Frequency: " << freq << " Hz" << std::endl;
}