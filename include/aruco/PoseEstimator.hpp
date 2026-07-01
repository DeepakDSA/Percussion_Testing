#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/aruco/charuco.hpp>

class PoseEstimator {
public:
    explicit PoseEstimator(const std::string& calibrationPath = "../data/calibration/simple_calibration.yml");

    void estimate(
        const std::vector<std::vector<cv::Point2f>>& corners,
        float markerLength,
        std::vector<cv::Vec3d>& rvecs,
        std::vector<cv::Vec3d>& tvecs
    );

    void drawAxes(
        cv::Mat& frame,
        const std::vector<cv::Vec3d>& rvecs,
        const std::vector<cv::Vec3d>& tvecs
    );

    bool estimateBoardPose(
        const std::vector<std::vector<cv::Point2f>>& corners,
        const std::vector<int>& ids,
        const cv::Ptr<cv::aruco::GridBoard>& board,
        cv::Vec3d& rvec,
        cv::Vec3d& tvec,
        bool useSolvePnP = false
    ) const;

    void drawAxis(
        cv::Mat& frame,
        const cv::Vec3d& rvec,
        const cv::Vec3d& tvec,
        float axisLength = 0.05F
    ) const;

    const cv::Mat& getCameraMatrix() const;
    const cv::Mat& getDistCoeffs() const;
    bool hasValidCalibration() const;

private:
    static bool loadCalibration(
        const std::string& calibrationPath,
        cv::Mat& outCameraMatrix,
        cv::Mat& outDistCoeffs);

    cv::Mat cameraMatrix;
    cv::Mat distCoeffs;
};

// ✅ ADD THIS (outside class)
cv::Vec3d rotationMatrixToEulerAngles(const cv::Mat& R);