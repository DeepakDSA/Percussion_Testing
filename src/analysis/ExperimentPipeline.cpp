#include "analysis/ExperimentPipeline.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>

ExperimentPipeline::ExperimentPipeline(double responseWindow, double impactThreshold, bool exportPlots)
    : state_(ExperimentState::IDLE),
      responseWindow_(responseWindow),
      impactThreshold_(impactThreshold),
      exportPlots_(exportPlots),
      strikeCount_(0),
      recordStartTime_(0.0),
      cooldownTimer_(0.0),
      currentImpactSpeed_(0.0) {
    
    cv::namedWindow("Dashboard", cv::WINDOW_NORMAL);
    cv::resizeWindow("Dashboard", 800, 600);

    std::ofstream summaryCsv("data/results/strikes_summary.csv");
    if (summaryCsv.is_open()) {
        summaryCsv << "strike_id,impact_time,impact_speed,impact_x,impact_y,impact_z,peak_disp_x,peak_disp_y,peak_disp_z,peak_ang_r,peak_ang_p,peak_ang_y,dominant_freq,settling_time\n";
    }
}

void ExperimentPipeline::update(const FrameData& data, double dt) {
    // Update live history
    if (data.boardValid) {
        liveDispHistory_.push_back(cv::norm(data.boardPos));
        if (liveDispHistory_.size() > MAX_HISTORY) liveDispHistory_.pop_front();
    }
    if (data.hammerValid) {
        liveVelHistory_.push_back(cv::norm(data.tipVel));
        if (liveVelHistory_.size() > MAX_HISTORY) liveVelHistory_.pop_front();
    }

    if (cooldownTimer_ > 0.0) {
        cooldownTimer_ -= dt;
    }

    switch (state_) {
        case ExperimentState::IDLE:
            if (cooldownTimer_ <= 0.0) {
                detectImpact(data);
            }
            break;

        case ExperimentState::RECORDING:
            recordingBuffer_.push_back(data);
            if (data.timestamp - recordStartTime_ >= responseWindow_) {
                state_ = ExperimentState::ANALYZING;
            }
            break;

        case ExperimentState::ANALYZING:
            analyzeStrike();
            state_ = ExperimentState::IDLE;
            cooldownTimer_ = 1.0; // 1 second cooldown before next strike
            break;
    }
}

void ExperimentPipeline::detectImpact(const FrameData& data) {
    if (!data.hammerValid || !data.boardValid) return;

    double tipSpeed = cv::norm(data.tipVel);
    double distToBoard = cv::norm(data.tipPos - data.boardPos);

    // Heuristic: If we are close to the board AND moving fast towards it
    // then suddenly slow down, that's an impact.
    // For real-time, just a simple threshold on speed and proximity
    static double prevTipSpeed = 0.0;
    
    bool closeToBoard = distToBoard < 0.15; // Within 15cm
    bool suddenStop = (prevTipSpeed - tipSpeed) > impactThreshold_; // Sudden deceleration

    if (closeToBoard && suddenStop && prevTipSpeed > 0.5) { // Need some minimum incoming speed
        std::cout << "\n>>> IMPACT DETECTED! <<<\n";
        strikeCount_++;
        recordStartTime_ = data.timestamp;
        currentImpactSpeed_ = prevTipSpeed;
        currentImpactPos_ = data.tipPos;
        boardBaselinePos_ = data.boardPos; // Snapshot board pos at impact
        
        recordingBuffer_.clear();
        recordingBuffer_.push_back(data);
        
        state_ = ExperimentState::RECORDING;
        
        std::cout << "Recording board response for " << responseWindow_ << " seconds...\n";
    }

    prevTipSpeed = tipSpeed;
}

void ExperimentPipeline::analyzeStrike() {
    std::cout << "Analyzing strike " << strikeCount_ << "...\n";
    
    if (recordingBuffer_.empty()) return;

    cv::Vec3d maxDisp(0,0,0);
    cv::Vec3d maxAng(0,0,0);
    std::vector<double> zDispSignal;
    
    double settlingTime = responseWindow_;
    bool settled = false;

    for (const auto& frame : recordingBuffer_) {
        if (!frame.boardValid) continue;
        
        cv::Vec3d disp = frame.boardPos - boardBaselinePos_;
        if (std::abs(disp[0]) > std::abs(maxDisp[0])) maxDisp[0] = disp[0];
        if (std::abs(disp[1]) > std::abs(maxDisp[1])) maxDisp[1] = disp[1];
        if (std::abs(disp[2]) > std::abs(maxDisp[2])) maxDisp[2] = disp[2];
        
        // Accumulate z-displacement for FFT
        zDispSignal.push_back(disp[2]);

        // Simple settling time check (if variance drops below small threshold at the end)
        if (!settled && frame.timestamp - recordStartTime_ > 0.5) {
            if (cv::norm(frame.boardVel) < 0.01) { // 1 cm/s
                settled = true;
                settlingTime = frame.timestamp - recordStartTime_;
            }
        }
    }

    lastResult_.id = strikeCount_;
    lastResult_.impactTime = recordStartTime_;
    lastResult_.impactSpeed = currentImpactSpeed_;
    lastResult_.impactPosition = currentImpactPos_;
    lastResult_.peakDisplacement = maxDisp;
    lastResult_.peakAngular = maxAng; // Simplified, not computing euler baseline here
    lastResult_.settlingTime = settlingTime;

    // Run FFT
    double fps = recordingBuffer_.size() / responseWindow_;
    std::string plotPath = "data/results/strike_" + std::to_string(strikeCount_) + "_fft.png";
    
    if (zDispSignal.size() >= 10 && exportPlots_) {
        computeFFTAndSave(zDispSignal, fps, plotPath);
    } else {
        lastResult_.dominantFrequency = 0.0;
    }

    // Save CSV
    std::string csvPath = "data/results/strike_" + std::to_string(strikeCount_) + ".csv";
    saveCSV(csvPath);

    // Update summary
    std::ofstream summaryCsv("data/results/strikes_summary.csv", std::ios::app);
    if (summaryCsv.is_open()) {
        summaryCsv << lastResult_.id << ","
                   << lastResult_.impactTime << ","
                   << lastResult_.impactSpeed << ","
                   << lastResult_.impactPosition[0] << "," << lastResult_.impactPosition[1] << "," << lastResult_.impactPosition[2] << ","
                   << lastResult_.peakDisplacement[0] << "," << lastResult_.peakDisplacement[1] << "," << lastResult_.peakDisplacement[2] << ","
                   << lastResult_.peakAngular[0] << "," << lastResult_.peakAngular[1] << "," << lastResult_.peakAngular[2] << ","
                   << lastResult_.dominantFrequency << ","
                   << lastResult_.settlingTime << "\n";
    }

    std::cout << "Done analyzing strike " << strikeCount_ << ".\n";
    std::cout << "Dominant Freq: " << lastResult_.dominantFrequency << " Hz\n";
    std::cout << "Peak Z Disp:   " << lastResult_.peakDisplacement[2] * 1000.0 << " mm\n";
}

void ExperimentPipeline::computeFFTAndSave(const std::vector<double>& signal, double fps, const std::string& plotPath) {
    if (signal.empty()) return;

    // Pad signal to optimal DFT size
    int m = cv::getOptimalDFTSize(signal.size());
    cv::Mat padded;
    cv::Mat sigMat(signal.size(), 1, CV_64F, (void*)signal.data());
    cv::copyMakeBorder(sigMat, padded, 0, m - signal.size(), 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(0));

    cv::Mat planes[] = {cv::Mat_<double>(padded), cv::Mat::zeros(padded.size(), CV_64F)};
    cv::Mat complexI;
    cv::merge(planes, 2, complexI);

    cv::dft(complexI, complexI);

    cv::split(complexI, planes);
    cv::Mat magI;
    cv::magnitude(planes[0], planes[1], magI);

    magI += cv::Scalar::all(1);
    cv::log(magI, magI);

    // Find dominant frequency
    double maxVal;
    cv::Point maxLoc;
    cv::Mat halfMag = magI(cv::Rect(0, 1, 1, magI.rows/2)); // ignore DC component at index 0
    cv::minMaxLoc(halfMag, NULL, &maxVal, NULL, &maxLoc);

    int maxIdx = maxLoc.y + 1; // +1 because we skipped DC
    double freqResolution = fps / m;
    lastResult_.dominantFrequency = maxIdx * freqResolution;

    // Plotting
    int width = 800;
    int height = 400;
    cv::Mat plot(height, width, CV_8UC3, cv::Scalar(255, 255, 255));
    
    cv::normalize(halfMag, halfMag, 0, height - 20, cv::NORM_MINMAX);
    
    for (int i = 1; i < halfMag.rows; i++) {
        int x1 = (i - 1) * width / halfMag.rows;
        int y1 = height - cvRound(halfMag.at<double>(i - 1));
        int x2 = i * width / halfMag.rows;
        int y2 = height - cvRound(halfMag.at<double>(i));
        cv::line(plot, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 0, 255), 2);
    }

    cv::putText(plot, "Dominant Freq: " + std::to_string(lastResult_.dominantFrequency) + " Hz",
                cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 0), 2);

    cv::imwrite(plotPath, plot);
}

void ExperimentPipeline::saveCSV(const std::string& filename) {
    std::ofstream out(filename);
    if (!out.is_open()) return;
    
    out << "timestamp,b_pos_x,b_pos_y,b_pos_z,b_vel_x,b_vel_y,b_vel_z\n";
    for (const auto& f : recordingBuffer_) {
        out << f.timestamp << ","
            << f.boardPos[0] << "," << f.boardPos[1] << "," << f.boardPos[2] << ","
            << f.boardVel[0] << "," << f.boardVel[1] << "," << f.boardVel[2] << "\n";
    }
}

void ExperimentPipeline::showDashboard() {
    cv::Mat dashboard(600, 800, CV_8UC3, cv::Scalar(40, 40, 40));

    // Draw Title
    cv::putText(dashboard, "Percussion Testing Dashboard", cv::Point(20, 40), 
                cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(255, 255, 255), 2);

    // Draw State
    std::string stateStr = "IDLE (Ready)";
    cv::Scalar stateColor = cv::Scalar(0, 255, 0);
    if (state_ == ExperimentState::RECORDING) {
        stateStr = "RECORDING RESPONSE...";
        stateColor = cv::Scalar(0, 0, 255);
    } else if (state_ == ExperimentState::ANALYZING) {
        stateStr = "ANALYZING...";
        stateColor = cv::Scalar(0, 255, 255);
    }
    cv::putText(dashboard, "Status: " + stateStr, cv::Point(20, 80), 
                cv::FONT_HERSHEY_SIMPLEX, 0.8, stateColor, 2);

    // Draw Stats
    std::ostringstream stats;
    stats << "Strikes: " << strikeCount_ << " | Last Freq: " << std::fixed << std::setprecision(2) << lastResult_.dominantFrequency << " Hz";
    cv::putText(dashboard, stats.str(), cv::Point(20, 120), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);

    // Draw Live Velocity Graph
    int gX = 20, gY = 200, gW = 760, gH = 150;
    cv::rectangle(dashboard, cv::Rect(gX, gY, gW, gH), cv::Scalar(80, 80, 80), -1);
    cv::putText(dashboard, "Hammer Tip Velocity", cv::Point(gX, gY - 10), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200), 1);
    
    if (liveVelHistory_.size() > 1) {
        double maxV = *std::max_element(liveVelHistory_.begin(), liveVelHistory_.end());
        maxV = std::max(maxV, 1.0); // Minimum scale
        for (size_t i = 1; i < liveVelHistory_.size(); ++i) {
            int x1 = gX + (i - 1) * gW / MAX_HISTORY;
            int y1 = gY + gH - (liveVelHistory_[i - 1] / maxV * gH);
            int x2 = gX + i * gW / MAX_HISTORY;
            int y2 = gY + gH - (liveVelHistory_[i] / maxV * gH);
            cv::line(dashboard, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 165, 255), 2); // Orange
        }
    }

    // Draw Live Displacement Graph
    int dY = 400;
    cv::rectangle(dashboard, cv::Rect(gX, dY, gW, gH), cv::Scalar(80, 80, 80), -1);
    cv::putText(dashboard, "Board Displacement (Norm)", cv::Point(gX, dY - 10), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200), 1);

    if (liveDispHistory_.size() > 1) {
        double maxD = *std::max_element(liveDispHistory_.begin(), liveDispHistory_.end());
        double minD = *std::min_element(liveDispHistory_.begin(), liveDispHistory_.end());
        double rangeD = std::max(maxD - minD, 0.01);
        for (size_t i = 1; i < liveDispHistory_.size(); ++i) {
            int x1 = gX + (i - 1) * gW / MAX_HISTORY;
            int y1 = dY + gH - ((liveDispHistory_[i - 1] - minD) / rangeD * gH);
            int x2 = gX + i * gW / MAX_HISTORY;
            int y2 = dY + gH - ((liveDispHistory_[i] - minD) / rangeD * gH);
            cv::line(dashboard, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(255, 255, 0), 2); // Cyan
        }
    }

    cv::imshow("Dashboard", dashboard);
}
