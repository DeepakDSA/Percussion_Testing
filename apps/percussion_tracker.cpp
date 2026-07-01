#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include "aruco/ArucoDetector.hpp"
#include "aruco/PoseEstimator.hpp"
#include "mirror/MirrorCamera.hpp"
#include "analysis/ExperimentPipeline.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

enum class RunPart {
    Part1_Single,
    Part2_Mirror
};

enum class RunMode {
    Track,
    Calibrate
};

struct AppConfig {
    RunPart part = RunPart::Part1_Single;
    RunMode mode = RunMode::Track;
    int cameraIndex = 0;
    int frameWidth = 1280;
    int frameHeight = 720;
    std::string calibrationPath = "data/calibration/grid_calibration.yml";
    std::string outputCsv = "motion_data.csv";
    int minCalibFrames = 30;
    
    int hammerId = 5;
    std::string hammerDict = "4x4_50";
    float hammerMarkerLength = 0.05f;
    cv::Vec3d hammerTipOffset = cv::Vec3d(0.0, 0.1, 0.0);
    bool offsetCustomized = false;

    double responseWindow = 3.0;
    double impactThreshold = 0.3;
    double stickLength = 0.21;
    double stickWidth = 0.01;
    bool exportPlots = true;
};

// Alpha-Beta filter for smoothing and deriving velocity
class AlphaBetaFilter {
public:
    AlphaBetaFilter(double alpha = 0.2, double beta = 0.05)
        : alpha_(alpha), beta_(beta), initialized_(false) {}

    cv::Vec3d update(const cv::Vec3d& measurement, double dt) {
        if (!initialized_) {
            pos_ = measurement;
            vel_ = cv::Vec3d(0, 0, 0);
            initialized_ = true;
            return pos_;
        }
        
        // Predict
        cv::Vec3d pred_pos = pos_ + vel_ * dt;
        cv::Vec3d pred_vel = vel_;
        
        // Update
        cv::Vec3d residual = measurement - pred_pos;
        pos_ = pred_pos + alpha_ * residual;
        
        if (dt > 1e-6) {
            vel_ = pred_vel + (beta_ / dt) * residual;
        }
        
        return pos_;
    }
    
    cv::Vec3d getVelocity() const { return vel_; }
    void reset() { initialized_ = false; }

private:
    double alpha_;
    double beta_;
    bool initialized_;
    cv::Vec3d pos_;
    cv::Vec3d vel_;
};

AppConfig parseArgs(int argc, char** argv) {
    AppConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--part" && i + 1 < argc) {
            std::string partStr = argv[++i];
            if (partStr == "1") cfg.part = RunPart::Part1_Single;
            else if (partStr == "2") cfg.part = RunPart::Part2_Mirror;
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string modeStr = argv[++i];
            if (modeStr == "calibrate") cfg.mode = RunMode::Calibrate;
            else if (modeStr == "track") cfg.mode = RunMode::Track;
        } else if (arg == "--cam" && i + 1 < argc) {
            cfg.cameraIndex = std::stoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            cfg.outputCsv = argv[++i];
        } else if (arg == "--hammer-id" && i + 1 < argc) {
            cfg.hammerId = std::stoi(argv[++i]);
        } else if (arg == "--hammer-dict" && i + 1 < argc) {
            cfg.hammerDict = argv[++i];
        } else if (arg == "--hammer-size" && i + 1 < argc) {
            cfg.hammerMarkerLength = std::stof(argv[++i]);
        } else if (arg == "--hammer-offset" && i + 3 < argc) {
            cfg.hammerTipOffset[0] = std::stod(argv[++i]);
            cfg.hammerTipOffset[1] = std::stod(argv[++i]);
            cfg.hammerTipOffset[2] = std::stod(argv[++i]);
            cfg.offsetCustomized = true;
        } else if (arg == "--response-window" && i + 1 < argc) {
            cfg.responseWindow = std::stod(argv[++i]);
        } else if (arg == "--impact-threshold" && i + 1 < argc) {
            cfg.impactThreshold = std::stod(argv[++i]);
        } else if (arg == "--stick-length" && i + 1 < argc) {
            cfg.stickLength = std::stod(argv[++i]);
        } else if (arg == "--stick-width" && i + 1 < argc) {
            cfg.stickWidth = std::stod(argv[++i]);
        } else if (arg == "--export-plots" && i + 1 < argc) {
            std::string val = argv[++i];
            cfg.exportPlots = (val == "true" || val == "1");
        }
    }
    return cfg;
}

cv::Vec3d calculateTipPosition(const cv::Vec3d& tvec, const cv::Vec3d& rvec, const cv::Vec3d& offset) {
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    cv::Mat offsetMat = (cv::Mat_<double>(3, 1) << offset[0], offset[1], offset[2]);
    cv::Mat tipMat = cv::Mat(tvec) + R * offsetMat;
    return cv::Vec3d(tipMat.at<double>(0), tipMat.at<double>(1), tipMat.at<double>(2));
}

int getDictIdFromName(const std::string& name) {
    if (name == "4x4_50") return cv::aruco::DICT_4X4_50;
    if (name == "5x5_100") return cv::aruco::DICT_5X5_100;
    if (name == "6x6_250") return cv::aruco::DICT_6X6_250;
    if (name == "7x7_1000") return cv::aruco::DICT_7X7_1000;
    return cv::aruco::DICT_4X4_50;
}

bool saveCalibration(const std::string& path, const cv::Mat& K, const cv::Mat& D) {
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;
    fs << "cameraMatrix" << K;
    fs << "distCoeffs" << D;
    fs.release();
    return true;
}

int runCalibration(const AppConfig& cfg, cv::VideoCapture& cap, const ArucoDetector& detector) {
    std::cout << "Calibration Mode. Press SPACE to capture, C to calibrate/save, ESC to exit.\n";
    cv::namedWindow("Calibration", cv::WINDOW_NORMAL);
    
    std::vector<std::vector<std::vector<cv::Point2f>>> allCorners;
    std::vector<std::vector<int>> allIds;
    cv::Size imageSize;

    while (true) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;
        
        imageSize = frame.size();
        auto result = detector.detectBoard(frame);
        detector.drawBoard(frame, result);
        
        cv::putText(frame, "Captured: " + std::to_string(allCorners.size()) + "/" + std::to_string(cfg.minCalibFrames), 
                    cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
        
        cv::imshow("Calibration", frame);
        int key = cv::waitKey(1);
        if (key == 27) break;
        if (key == ' ' && result.hasMarkers) {
            allCorners.push_back(result.markerCorners);
            allIds.push_back(result.markerIds);
            std::cout << "Captured frame " << allCorners.size() << "\n";
        }
        if (key == 'c' || key == 'C') {
            if (allCorners.size() < cfg.minCalibFrames) {
                std::cout << "Need at least " << cfg.minCalibFrames << " captures.\n";
                continue;
            }
            
            // Flatten for cv::aruco::calibrateCameraAruco
            std::vector<std::vector<cv::Point2f>> flatCorners;
            std::vector<int> flatIds;
            std::vector<int> counter;
            
            for (size_t i = 0; i < allCorners.size(); i++) {
                for (size_t j = 0; j < allCorners[i].size(); j++) {
                    flatCorners.push_back(allCorners[i][j]);
                    flatIds.push_back(allIds[i][j]);
                }
                counter.push_back((int)allCorners[i].size());
            }
            
            cv::Mat K, D;
            std::vector<cv::Mat> rvecs, tvecs;
            double err = cv::aruco::calibrateCameraAruco(flatCorners, flatIds, counter, detector.board(), imageSize, K, D, rvecs, tvecs);
            
            if (saveCalibration(cfg.calibrationPath, K, D)) {
                std::cout << "Calibration saved to " << cfg.calibrationPath << " (Error: " << err << ")\n";
                return 0;
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    AppConfig cfg = parseArgs(argc, argv);
    
    cv::VideoCapture cap;
    cap.open(cfg.cameraIndex);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, cfg.frameWidth);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.frameHeight);

    if (!cap.isOpened()) {
        std::cerr << "Failed to open camera index " << cfg.cameraIndex << "\n";
        return -1;
    }

    // Use dimensions from user's image: 2x2 grid, 3.8cm marker length, 1.0cm gap
    GridBoardConfig boardCfg;
    boardCfg.markersX = 2;
    boardCfg.markersY = 2;
    boardCfg.markerLength = 0.038f;
    boardCfg.markerSeparation = 0.010f;
    boardCfg.dictionary = DetectorDictionary::DICT_4X4_50;
    
    ArucoDetector detector(boardCfg);

    if (cfg.mode == RunMode::Calibrate) {
        return runCalibration(cfg, cap, detector);
    }

    PoseEstimator estimator(cfg.calibrationPath);
    if (!estimator.hasValidCalibration()) {
        std::cerr << "Valid calibration not found at " << cfg.calibrationPath << "\n";
        return -1;
    }

    std::ofstream csv(cfg.outputCsv);
    csv << "timestamp,board_x,board_y,board_z,board_roll,board_pitch,board_yaw,board_vx,board_vy,board_vz,board_ax,board_ay,board_az,"
        << "hammer_x,hammer_y,hammer_z,tip_x,tip_y,tip_z,tip_vx,tip_vy,tip_vz,tip_ax,tip_ay,tip_az\n";

    AlphaBetaFilter posFilter(0.4, 0.1);
    AlphaBetaFilter velFilter(0.2, 0.05);
    AlphaBetaFilter hammerPosFilter(0.4, 0.1);
    AlphaBetaFilter hammerVelFilter(0.2, 0.05);

    cv::namedWindow("Motion Tracker", cv::WINDOW_NORMAL);
    
    // For Part 2
    MirrorCamera::MirrorPlane mirrorPlane(cv::Vec3d(1,0,0), cv::Vec3d(0,0,0));
    MirrorCamera mirrorCam(estimator.getCameraMatrix(), mirrorPlane);
    std::vector<std::tuple<cv::Mat, cv::Vec3d, cv::Mat, cv::Vec3d>> mirrorCaptures;

    double prevTime = 0;
    
    std::cout << "Tracking Mode Started (Part " << (cfg.part == RunPart::Part1_Single ? "1" : "2") << ")\n";
    if (cfg.part == RunPart::Part2_Mirror) {
        std::cout << "Press 'c' to capture poses for Mirror Plane estimation, 'e' to estimate plane.\n";
    }

    // Calculate stick offset if not customized
    if (!cfg.offsetCustomized) {
        cfg.hammerTipOffset = cv::Vec3d(0.0, cfg.stickLength, 0.0);
        std::cout << "Using stick length " << cfg.stickLength << "m for tip offset.\n";
    }

    ExperimentPipeline pipeline(cfg.responseWindow, cfg.impactThreshold, cfg.exportPlots);

    // Setup hammer specific dictionary and parameters
    cv::Ptr<cv::aruco::Dictionary> hammerDictionary = cv::makePtr<cv::aruco::Dictionary>(
          cv::aruco::getPredefinedDictionary(getDictIdFromName(cfg.hammerDict)));
    cv::Ptr<cv::aruco::DetectorParameters> hammerDetectorParams = cv::makePtr<cv::aruco::DetectorParameters>();
    hammerDetectorParams->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;

    while (true) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;
        
        double currentTime = cv::getTickCount() / cv::getTickFrequency();
        double dt = (prevTime > 0) ? (currentTime - prevTime) : 0.033;
        prevTime = currentTime;

        cv::Vec3d finalPos, finalRot;
        bool validPose = false;

        cv::Vec3d hammerPos(0,0,0), hammerRot(0,0,0), tipPos(0,0,0);
        bool validHammerPose = false;

        if (cfg.part == RunPart::Part1_Single) {
            auto result = detector.detectBoard(frame);
            detector.drawBoard(frame, result);
            
            cv::Mat gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            std::vector<int> hIds;
            std::vector<std::vector<cv::Point2f>> hCorners;
            cv::aruco::detectMarkers(gray, hammerDictionary, hCorners, hIds, hammerDetectorParams);
            
            int hammerIdx = -1;
            for (size_t i = 0; i < hIds.size(); ++i) {
                if (hIds[i] == cfg.hammerId) {
                    hammerIdx = static_cast<int>(i);
                    break;
                }
            }
            
            if (hammerIdx >= 0) {
                cv::aruco::drawDetectedMarkers(frame, hCorners, hIds); // Draw hammer marker too
                std::vector<std::vector<cv::Point2f>> hammerCorners = { hCorners[hammerIdx] };
                std::vector<cv::Vec3d> hRvecs, hTvecs;
                estimator.estimate(hammerCorners, cfg.hammerMarkerLength, hRvecs, hTvecs);
                
                if (!hRvecs.empty() && !hTvecs.empty()) {
                    hammerRot = hRvecs[0];
                    hammerPos = hTvecs[0];
                    tipPos = calculateTipPosition(hammerPos, hammerRot, cfg.hammerTipOffset);
                    validHammerPose = true;
                    estimator.drawAxis(frame, hammerRot, hammerPos, 0.05f);
                    
                    std::vector<cv::Point3f> tip3d = { cv::Point3f(tipPos[0], tipPos[1], tipPos[2]) };
                    std::vector<cv::Point2f> tip2d;
                    cv::projectPoints(tip3d, cv::Vec3d(0,0,0), cv::Vec3d(0,0,0), 
                                      estimator.getCameraMatrix(), estimator.getDistCoeffs(), tip2d);
                    
                    if (!tip2d.empty()) {
                        cv::Point pt = tip2d[0];
                        std::vector<cv::Point3f> center3d = { cv::Point3f(hammerPos[0], hammerPos[1], hammerPos[2]) };
                        std::vector<cv::Point2f> center2d;
                        cv::projectPoints(center3d, cv::Vec3d(0,0,0), cv::Vec3d(0,0,0), 
                                          estimator.getCameraMatrix(), estimator.getDistCoeffs(), center2d);
                        
                        if (!center2d.empty()) {
                            cv::line(frame, center2d[0], pt, cv::Scalar(0, 0, 255), 2);
                        }
                        cv::circle(frame, pt, 5, cv::Scalar(0, 0, 255), -1);
                    }
                }
            }
            
            cv::Vec3d rvec, tvec;
            if (result.hasMarkers && estimator.estimateBoardPose(result.markerCorners, result.markerIds, detector.board(), rvec, tvec)) {
                estimator.drawAxis(frame, rvec, tvec);
                finalPos = tvec;
                finalRot = rvec;
                validPose = true;
            }
        } 
        else if (cfg.part == RunPart::Part2_Mirror) {
            int splitX = frame.cols / 2;
            cv::Mat realView = frame(cv::Rect(0, 0, splitX, frame.rows));
            cv::Mat mirrorView = frame(cv::Rect(splitX, 0, frame.cols - splitX, frame.rows));
            cv::flip(mirrorView, mirrorView, 1);
            
            auto realRes = detector.detectBoard(realView);
            auto mirrorRes = detector.detectBoard(mirrorView);
            detector.drawBoard(realView, realRes);
            detector.drawBoard(mirrorView, mirrorRes);
            
            cv::Vec3d realR, realT, mirrorR, mirrorT;
            bool rv = realRes.hasMarkers && estimator.estimateBoardPose(realRes.markerCorners, realRes.markerIds, detector.board(), realR, realT);
            bool mv = mirrorRes.hasMarkers && estimator.estimateBoardPose(mirrorRes.markerCorners, mirrorRes.markerIds, detector.board(), mirrorR, mirrorT);
            
            if (rv) estimator.drawAxis(realView, realR, realT);
            if (mv) estimator.drawAxis(mirrorView, mirrorR, mirrorT);
            
            cv::Mat disp;
            cv::hconcat(realView, mirrorView, disp);
            disp.copyTo(frame);

            if (rv && mv) {
                MirrorCamera::PoseResult pr;
                pr.realValid = true; cv::Rodrigues(realR, pr.realR); pr.realT = realT;
                pr.mirrorValid = true; cv::Rodrigues(mirrorR, pr.mirrorR); pr.mirrorT = mirrorT;
                
                // Use centers of markers as points for triangulation
                for (size_t i=0; i<realRes.markerCorners.size(); i++) {
                    cv::Point2f center(0,0);
                    for(auto pt : realRes.markerCorners[i]) center += pt;
                    pr.realImagePts.push_back(center * 0.25f);
                }
                for (size_t i=0; i<mirrorRes.markerCorners.size(); i++) {
                    cv::Point2f center(0,0);
                    for(auto pt : mirrorRes.markerCorners[i]) center += pt;
                    pr.mirrorImagePts.push_back(center * 0.25f);
                }
                
                // Need matching IDs for triangulation
                std::vector<cv::Point2f> matchedReal, matchedMirror;
                for (size_t i=0; i<realRes.markerIds.size(); i++) {
                    for (size_t j=0; j<mirrorRes.markerIds.size(); j++) {
                        if (realRes.markerIds[i] == mirrorRes.markerIds[j]) {
                            matchedReal.push_back(pr.realImagePts[i]);
                            matchedMirror.push_back(pr.mirrorImagePts[j]);
                            break;
                        }
                    }
                }
                
                if (matchedReal.size() >= 1) {
                    pr.realImagePts = matchedReal;
                    pr.mirrorImagePts = matchedMirror;
                    auto triRes = mirrorCam.triangulate(pr, estimator.getDistCoeffs());
                    
                    if (triRes.valid) {
                        cv::Point3d centroid(0,0,0);
                        for (auto pt : triRes.points3D) { centroid.x += pt.x; centroid.y += pt.y; centroid.z += pt.z; }
                        centroid.x /= triRes.points3D.size();
                        centroid.y /= triRes.points3D.size();
                        centroid.z /= triRes.points3D.size();
                        
                        finalPos = cv::Vec3d(centroid.x, centroid.y, centroid.z);
                        finalRot = realR; // Approximate rotation with real view
                        validPose = true;
                    }
                }
            }
            
            int key = cv::waitKey(1);
            if (key == 'c' && rv && mv) {
                cv::Mat RR, MR; cv::Rodrigues(realR, RR); cv::Rodrigues(mirrorR, MR);
                mirrorCaptures.push_back({RR, realT, MR, mirrorT});
                std::cout << "Captured mirror pose pair. Total: " << mirrorCaptures.size() << "\n";
            } else if (key == 'e' && mirrorCaptures.size() >= 3) {
                auto plane = MirrorCamera::estimateMirrorPlane(mirrorCaptures);
                if (plane) {
                    mirrorCam.setMirrorPlane(*plane);
                    std::cout << "Mirror plane updated!\n";
                }
            } else if (key == 27) break;
        }

        cv::Vec3d smoothPos(0,0,0), euler(0,0,0), smoothVel(0,0,0), acc(0,0,0);
        cv::Vec3d smoothTipPos(0,0,0), tipVel(0,0,0), tipAcc(0,0,0);

        if (validPose) {
            smoothPos = posFilter.update(finalPos, dt);
            cv::Vec3d vel = posFilter.getVelocity();
            smoothVel = velFilter.update(vel, dt);
            acc = velFilter.getVelocity();
            
            cv::Mat R; cv::Rodrigues(finalRot, R);
            euler = rotationMatrixToEulerAngles(R) * (180.0 / CV_PI);

            std::ostringstream txt;
            txt << std::fixed << std::setprecision(3)
                << "Board XYZ: [" << smoothPos[0] << ", " << smoothPos[1] << ", " << smoothPos[2] << "]";
            cv::putText(frame, txt.str(), cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
            
            std::ostringstream txtVel;
            txtVel << std::fixed << std::setprecision(3)
                   << "Board V: [" << smoothVel[0] << ", " << smoothVel[1] << ", " << smoothVel[2] << "]";
            cv::putText(frame, txtVel.str(), cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 100, 100), 2);
        } else {
            posFilter.reset();
            velFilter.reset();
        }

        cv::Vec3d hVel(0,0,0);
        if (validHammerPose) {
            smoothTipPos = hammerPosFilter.update(tipPos, dt);
            hVel = hammerPosFilter.getVelocity();
            tipVel = hammerVelFilter.update(hVel, dt);
            tipAcc = hammerVelFilter.getVelocity();

            std::ostringstream txt;
            txt << std::fixed << std::setprecision(3)
                << "Tip V: [" << tipVel[0] << ", " << tipVel[1] << ", " << tipVel[2] << "]";
            cv::putText(frame, txt.str(), cv::Point(20, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
        } else {
            hammerPosFilter.reset();
            hammerVelFilter.reset();
        }

        FrameData fd;
        fd.timestamp = currentTime;
        fd.boardValid = validPose;
        if (validPose) {
            fd.boardPos = smoothPos;
            fd.boardEuler = euler;
            fd.boardVel = smoothVel;
        }
        fd.hammerValid = validHammerPose;
        if (validHammerPose) {
            fd.hammerPos = hammerPos;
            fd.hammerVel = hVel;
            fd.tipPos = smoothTipPos;
            fd.tipVel = tipVel;
        }
        pipeline.update(fd, dt);
        pipeline.showDashboard();

        if (validPose || validHammerPose) {
            csv << currentTime << ","
                << smoothPos[0] << "," << smoothPos[1] << "," << smoothPos[2] << ","
                << euler[0] << "," << euler[1] << "," << euler[2] << ","
                << smoothVel[0] << "," << smoothVel[1] << "," << smoothVel[2] << ","
                << acc[0] << "," << acc[1] << "," << acc[2] << ","
                << hammerPos[0] << "," << hammerPos[1] << "," << hammerPos[2] << ","
                << smoothTipPos[0] << "," << smoothTipPos[1] << "," << smoothTipPos[2] << ","
                << tipVel[0] << "," << tipVel[1] << "," << tipVel[2] << ","
                << tipAcc[0] << "," << tipAcc[1] << "," << tipAcc[2] << "\n";
        }

        cv::imshow("Motion Tracker", frame);
        if (cfg.part == RunPart::Part1_Single) {
            if (cv::waitKey(1) == 27) break;
        }
    }

    return 0;
}
