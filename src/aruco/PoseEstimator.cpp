#include "aruco/PoseEstimator.hpp"
#include <iostream>
#include <vector>

bool PoseEstimator::loadCalibration(
    const std::string& calibrationPath,
    cv::Mat& outCameraMatrix,
    cv::Mat& outDistCoeffs
) {
    std::vector<std::string> candidatePaths = {
        calibrationPath,
        "../data/calibration/simple_calibration.yml",
        "data/calibration/simple_calibration.yml",
        "../data/calibration/camera_matrix.yml"
    };

    for (const std::string& path : candidatePaths) {
        cv::FileStorage fs(path, cv::FileStorage::READ);
        if (!fs.isOpened()) {
            continue;
        }

        fs["cameraMatrix"] >> outCameraMatrix;
        fs["distCoeffs"] >> outDistCoeffs;

        if (outCameraMatrix.empty()) {
            fs["camera_matrix"] >> outCameraMatrix;
        }

        if (outDistCoeffs.empty()) {
            fs["dist_coeffs"] >> outDistCoeffs;
        }

        fs.release();

        if (!outCameraMatrix.empty() && !outDistCoeffs.empty()) {
            std::cout << "Calibration loaded from: " << path << '\n';
            return true;
        }
    }

    return false;
}

PoseEstimator::PoseEstimator(const std::string& calibrationPath) {
    if (!loadCalibration(calibrationPath, cameraMatrix, distCoeffs)) {
        std::cout << "Failed to open calibration file, using fallback intrinsics\n";

        cameraMatrix = (cv::Mat_<double>(3,3) <<
            800, 0, 320,
            0, 800, 240,
            0, 0, 1);

        distCoeffs = cv::Mat::zeros(5,1,CV_64F);
    }
}

void PoseEstimator::estimate(
    const std::vector<std::vector<cv::Point2f>>& corners,
    float markerLength,
    std::vector<cv::Vec3d>& rvecs,
    std::vector<cv::Vec3d>& tvecs
) {
    if (!corners.empty()) {
        cv::aruco::estimatePoseSingleMarkers(
            corners,
            markerLength,
            cameraMatrix,
            distCoeffs,
            rvecs,
            tvecs
        );
    }
}

void PoseEstimator::drawAxes(
    cv::Mat& frame,
    const std::vector<cv::Vec3d>& rvecs,
    const std::vector<cv::Vec3d>& tvecs
) {
    for (size_t i = 0; i < rvecs.size(); i++) {
        cv::drawFrameAxes(
            frame,
            cameraMatrix,
            distCoeffs,
            rvecs[i],
            tvecs[i],
            0.05
        );
    }
}

bool PoseEstimator::estimateBoardPose(
    const std::vector<std::vector<cv::Point2f>>& corners,
    const std::vector<int>& ids,
    const cv::Ptr<cv::aruco::GridBoard>& board,
    cv::Vec3d& rvec,
    cv::Vec3d& tvec,
    bool useSolvePnP
) const {
    if (!board || corners.empty() || ids.empty() || ids.size() < 4) {
        return false;
    }

    if (!useSolvePnP) {
        int valid = cv::aruco::estimatePoseBoard(
            corners,
            ids,
            board,
            cameraMatrix,
            distCoeffs,
            rvec,
            tvec);
        return valid > 0;
    }

    cv::Mat objectPoints;
    cv::Mat imagePoints;
    board->matchImagePoints(corners, ids, objectPoints, imagePoints);

    if (objectPoints.empty() || imagePoints.empty()) {
        return false;
    }

    return cv::solvePnP(
        objectPoints,
        imagePoints,
        cameraMatrix,
        distCoeffs,
        rvec,
        tvec,
        false,
        cv::SOLVEPNP_ITERATIVE);
}

void PoseEstimator::drawAxis(
    cv::Mat& frame,
    const cv::Vec3d& rvec,
    const cv::Vec3d& tvec,
    float axisLength
) const {
    cv::drawFrameAxes(frame, cameraMatrix, distCoeffs, rvec, tvec, axisLength);
}

const cv::Mat& PoseEstimator::getCameraMatrix() const {
    return cameraMatrix;
}

const cv::Mat& PoseEstimator::getDistCoeffs() const {
    return distCoeffs;
}

bool PoseEstimator::hasValidCalibration() const {
    return !cameraMatrix.empty() && !distCoeffs.empty();
}

cv::Vec3d rotationMatrixToEulerAngles(const cv::Mat& R) {

    double sy = sqrt(R.at<double>(0,0) * R.at<double>(0,0) +
                     R.at<double>(1,0) * R.at<double>(1,0));

    bool singular = sy < 1e-6;

    double x, y, z;

    if (!singular) {
        x = atan2(R.at<double>(2,1), R.at<double>(2,2)); // roll
        y = atan2(-R.at<double>(2,0), sy);              // pitch
        z = atan2(R.at<double>(1,0), R.at<double>(0,0)); // yaw
    } else {
        x = atan2(-R.at<double>(1,2), R.at<double>(1,1));
        y = atan2(-R.at<double>(2,0), sy);
        z = 0;
    }

    return cv::Vec3d(x, y, z);
}