#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/aruco/charuco.hpp>

enum class DetectorDictionary {
    DICT_4X4_50,
    DICT_5X5_100
};

struct GridBoardConfig {
    int markersX = 2;
    int markersY = 2;
    float markerLength = 0.038F;
    float markerSeparation = 0.010F;
    DetectorDictionary dictionary = DetectorDictionary::DICT_4X4_50;
};

struct GridBoardDetectionResult {
    std::vector<std::vector<cv::Point2f>> markerCorners;
    std::vector<int> markerIds;
    bool hasMarkers = false;
};

class ArucoDetector {
public:
    explicit ArucoDetector(const GridBoardConfig& config = GridBoardConfig());

    void detect(
        const cv::Mat& frame,
        std::vector<std::vector<cv::Point2f>>& corners,
        std::vector<int>& ids
    );

    void draw(
        cv::Mat& frame,
        const std::vector<std::vector<cv::Point2f>>& corners,
        const std::vector<int>& ids
    );

    GridBoardDetectionResult detectBoard(
        const cv::Mat& frame,
        bool mirrorCompensation = false
    ) const;

    void drawBoard(
        cv::Mat& frame,
        const GridBoardDetectionResult& result
    ) const;

    const cv::Ptr<cv::aruco::GridBoard>& board() const;

private:
    static int toCvDictionaryId(DetectorDictionary dictionary);

    cv::Ptr<cv::aruco::Dictionary> dictionary;
    cv::Ptr<cv::aruco::DetectorParameters> detectorParams;
    cv::Ptr<cv::aruco::GridBoard> gridBoard;
};