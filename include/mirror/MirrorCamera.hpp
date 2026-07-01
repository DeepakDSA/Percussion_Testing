#ifndef MIRROR_CAMERA_HPP
#define MIRROR_CAMERA_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <vector>
#include <optional>

/**
 * @class MirrorCamera
 * @brief Implements mirror-based virtual camera system for stereo-like triangulation.
 *
 * This class handles:
 * - Mirror plane representation (normal + point)
 * - Reflection matrix computation
 * - Camera pose reflection
 * - Projection matrix creation
 * - Triangulation using both real and mirror cameras
 * - Coordinate system correction for mirror inversions
 */
class MirrorCamera {
public:
    /**
     * @struct MirrorPlane
     * @brief Represents mirror plane with normal vector and point on plane
     */
    struct MirrorPlane {
        cv::Vec3d normal;     ///< Unit normal vector pointing toward real camera
        cv::Vec3d pointOnPlane; ///< Any point on the mirror plane
        
        MirrorPlane() : normal(1, 0, 0), pointOnPlane(0, 0, 0) {}
        MirrorPlane(const cv::Vec3d& n, const cv::Vec3d& p) 
            : normal(n / cv::norm(n)), pointOnPlane(p) {}
    };

    /**
     * @struct PoseResult
     * @brief Combined result from real and mirror pose estimates
     */
    struct PoseResult {
        bool realValid = false;
        cv::Mat realR;           ///< Real camera rotation matrix (3x3)
        cv::Vec3d realT;         ///< Real camera translation vector
        
        bool mirrorValid = false;
        cv::Mat mirrorR;         ///< Virtual mirror camera rotation matrix (3x3)
        cv::Vec3d mirrorT;       ///< Virtual mirror camera translation vector
        
        std::vector<cv::Point2f> realImagePts;   ///< 2D points in real image
        std::vector<cv::Point2f> mirrorImagePts; ///< 2D points in mirror image (corrected for flip)
    };

    /**
     * @struct TriangulationResult
     * @brief Result of 3D triangulation
     */
    struct TriangulationResult {
        std::vector<cv::Point3d> points3D;     ///< Triangulated 3D points
        std::vector<double> reprojErrors;      ///< Reprojection error for each point
        double meanReprojError = 0.0;          ///< Mean reprojection error
        bool valid = false;
    };

public:
    /**
     * @brief Constructor
     * @param K Camera intrinsic matrix (3x3)
     * @param mirrorPlane Mirror plane definition
     */
    MirrorCamera(const cv::Mat& K, const MirrorPlane& mirrorPlane = MirrorPlane());

    /**
     * @brief Set mirror plane
     * @param plane Mirror plane (normal + point)
     */
    void setMirrorPlane(const MirrorPlane& plane);

    /**
     * @brief Get mirror plane
     * @return Current mirror plane
     */
    MirrorPlane getMirrorPlane() const { return mirrorPlane_; }

    /**
     * @brief Compute reflection matrix for given normal vector
     * @param n Unit normal vector of mirror plane
     * @return Reflection matrix (3x3)
     * 
     * R_mirror = I - 2 * n * n^T
     */
    static cv::Mat computeReflectionMatrix(const cv::Vec3d& n);

    /**
     * @brief Reflect a point across mirror plane
     * @param point Point to reflect
     * @param plane Mirror plane definition
     * @return Reflected point
     * 
     * P' = P - 2 * (n · (P - p0)) * n + p0
     */
    static cv::Point3d reflectPoint(const cv::Point3d& point, const MirrorPlane& plane);

    /**
     * @brief Reflect camera pose across mirror plane
     * @param R Input rotation matrix (3x3)
     * @param t Input translation vector
     * @param R_out Output reflected rotation
     * @param t_out Output reflected translation
     * 
     * Applies: R' = R_mirror * R, t' = R_mirror * (t - p0) + p0
     */
    void reflectPose(const cv::Mat& R, const cv::Vec3d& t,
                     cv::Mat& R_out, cv::Vec3d& t_out) const;

    /**
     * @brief Create projection matrix from camera parameters
     * @param R Rotation matrix (3x3)
     * @param t Translation vector
     * @return Projection matrix (3x4)
     * 
     * P = K * [R | t]
     */
    cv::Mat createProjectionMatrix(const cv::Mat& R, const cv::Vec3d& t) const;

    /**
     * @brief Perform triangulation using two views (real + mirror)
     * @param poseResult Combined pose from real and mirror cameras
     * @param distCoeffs Distortion coefficients
     * @return Triangulation result with 3D points and errors
     */
    TriangulationResult triangulate(const PoseResult& poseResult, const cv::Mat& distCoeffs);

    /**
     * @brief Correct mirror image points for left-right flip
     * @param mirrorImagePoints Original 2D points from mirror image
     * @param imageWidth Width of mirror image
     * @return Corrected 2D points with x-coordinate flipped
     */
    static std::vector<cv::Point2f> correctMirrorImagePoints(
        const std::vector<cv::Point2f>& mirrorImagePoints,
        int imageWidth);

    /**
     * @brief Compute reprojection error of a 3D point
     * @param point3D 3D point to reproject
     * @param point2D_real Expected 2D point in real camera
     * @param point2D_mirror Expected 2D point in mirror camera
     * @param P1 Real camera projection matrix
     * @param P2 Mirror camera projection matrix
     * @return Reprojection error (Euclidean distance in pixels)
     */
    double computeReprojectionError(
        const cv::Point3d& point3D,
        const cv::Point2f& point2D_real,
        const cv::Point2f& point2D_mirror,
        const cv::Mat& P1, const cv::Mat& P2) const;

    /**
     * @brief Estimate mirror plane from multiple observed poses
     * @param observedPoses Vector of (real_R, real_t, mirror_R, mirror_t) tuples
     * @return Estimated mirror plane (optional if estimation fails)
     * 
     * Uses least-squares optimization to find best-fit mirror plane
     */
    static std::optional<MirrorPlane> estimateMirrorPlane(
        const std::vector<std::tuple<cv::Mat, cv::Vec3d, cv::Mat, cv::Vec3d>>& observedPoses);

    /**
     * @brief Validate triangulation by checking consistency
     * @param point3D 3D point
     * @param poseResult Pose result containing projection matrices
     * @param distCoeffs Distortion coefficients
     * @param maxReprojError Maximum allowed reprojection error
     * @return True if point is valid, false otherwise
     */
    bool validateTriangulatedPoint(const cv::Point3d& point3D,
                                  const PoseResult& poseResult,
                                  const cv::Mat& distCoeffs,
                                  double maxReprojError = 2.0) const;

    /**
     * @brief Debug visualization: draw camera frames and triangulated points
     * @param image Image to draw on
     * @param poseResult Pose information
     * @param points3D 3D triangulated points
     * @param axisLength Length of coordinate axes
     */
    void drawDebugVisualization(cv::Mat& image,
                               const PoseResult& poseResult,
                               const std::vector<cv::Point3d>& points3D,
                               float axisLength = 0.1f) const;

    /**
     * @brief Print mirror plane information for debugging
     */
    void printMirrorPlaneInfo() const;

    /**
     * @brief Print triangulation results for debugging
     * @param result Triangulation result to print
     */
    static void printTriangulationResult(const TriangulationResult& result);

private:
    cv::Mat K_;                 ///< Camera intrinsic matrix (3x3)
    MirrorPlane mirrorPlane_;   ///< Mirror plane definition
    cv::Mat R_mirror_;          ///< Cached reflection matrix
    
    /**
     * @brief Update cached reflection matrix based on mirror plane
     */
    void updateReflectionMatrix();

    /**
     * @brief Project 3D point to 2D using projection matrix
     * @param point3D 3D point in world coordinates
     * @param P Projection matrix (3x4)
     * @return 2D point (or (-1, -1) if behind camera)
     */
    static cv::Point2f project3DTo2D(const cv::Point3d& point3D, const cv::Mat& P);
};

#endif // MIRROR_CAMERA_HPP
