#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <deque>

enum class ExperimentState {
    IDLE,
    RECORDING,
    ANALYZING
};

struct FrameData {
    double timestamp;
    cv::Vec3d boardPos;
    cv::Vec3d boardEuler;
    cv::Vec3d boardVel;
    cv::Vec3d hammerPos;
    cv::Vec3d hammerVel;
    cv::Vec3d tipPos;
    cv::Vec3d tipVel;
    bool boardValid;
    bool hammerValid;
};

struct StrikeResult {
    int id;
    double impactTime;
    double impactSpeed;
    cv::Vec3d impactPosition;
    cv::Vec3d peakDisplacement;
    cv::Vec3d peakAngular;
    double dominantFrequency;
    double settlingTime;
};

class ExperimentPipeline {
public:
    ExperimentPipeline(double responseWindow = 3.0, double impactThreshold = 0.3, bool exportPlots = true);

    // Update with current frame's tracking data
    void update(const FrameData& data, double dt);
    
    // Draw the Live Dashboard
    void showDashboard();
    
    ExperimentState getState() const { return state_; }

private:
    void detectImpact(const FrameData& data);
    void analyzeStrike();
    void computeFFTAndSave(const std::vector<double>& signal, double fps, const std::string& plotPath);
    void saveCSV(const std::string& filename);

    ExperimentState state_;
    double responseWindow_;
    double impactThreshold_;
    bool exportPlots_;

    int strikeCount_;
    double recordStartTime_;
    double cooldownTimer_;
    double currentImpactSpeed_;
    cv::Vec3d currentImpactPos_;

    // To measure baseline before impact
    cv::Vec3d boardBaselinePos_;

    std::vector<FrameData> recordingBuffer_;
    
    // For live plotting
    std::deque<double> liveDispHistory_;
    std::deque<double> liveVelHistory_;
    const size_t MAX_HISTORY = 100;

    StrikeResult lastResult_;
};
