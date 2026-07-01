#include "aruco/ArucoDetector.hpp"

int ArucoDetector::toCvDictionaryId(DetectorDictionary dictionaryType) {
    switch (dictionaryType) {
        case DetectorDictionary::DICT_5X5_100:
            return cv::aruco::DICT_5X5_100;
        case DetectorDictionary::DICT_4X4_50:
        default:
            return cv::aruco::DICT_4X4_50;
    }
}

ArucoDetector::ArucoDetector(const GridBoardConfig& config)
    : dictionary(cv::makePtr<cv::aruco::Dictionary>(
          cv::aruco::getPredefinedDictionary(toCvDictionaryId(config.dictionary)))),
      detectorParams(cv::makePtr<cv::aruco::DetectorParameters>()),
      gridBoard(cv::makePtr<cv::aruco::GridBoard>(
          cv::Size(config.markersX, config.markersY),
          config.markerLength, config.markerSeparation,
          *dictionary)) {
    detectorParams->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    detectorParams->cornerRefinementMaxIterations = 30;
    detectorParams->cornerRefinementMinAccuracy = 0.01;
}

void ArucoDetector::detect(
    const cv::Mat& frame,
    std::vector<std::vector<cv::Point2f>>& corners,
    std::vector<int>& ids
) {
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    cv::aruco::detectMarkers(gray, dictionary, corners, ids, detectorParams);
}

void ArucoDetector::draw(
    cv::Mat& frame,
    const std::vector<std::vector<cv::Point2f>>& corners,
    const std::vector<int>& ids
) {
    if (!ids.empty()) {
        cv::aruco::drawDetectedMarkers(frame, corners, ids);
    }
}

GridBoardDetectionResult ArucoDetector::detectBoard(
    const cv::Mat& frame,
    bool mirrorCompensation
) const {
    GridBoardDetectionResult result;

    if (frame.empty()) {
        return result;
    }

    cv::Mat processingFrame = frame;
    if (mirrorCompensation) {
        cv::flip(frame, processingFrame, 1);
    }

    cv::Mat gray;
    cv::cvtColor(processingFrame, gray, cv::COLOR_BGR2GRAY);

    cv::aruco::detectMarkers(
        gray,
        dictionary,
        result.markerCorners,
        result.markerIds,
        detectorParams);

    result.hasMarkers = !result.markerIds.empty();

    return result;
}

void ArucoDetector::drawBoard(
    cv::Mat& frame,
    const GridBoardDetectionResult& result
) const {
    if (result.hasMarkers) {
        cv::aruco::drawDetectedMarkers(frame, result.markerCorners, result.markerIds);
    }
}

const cv::Ptr<cv::aruco::GridBoard>& ArucoDetector::board() const {
    return gridBoard;
}