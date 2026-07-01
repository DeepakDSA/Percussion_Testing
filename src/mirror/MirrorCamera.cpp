#include "mirror/MirrorCamera.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <numeric>

namespace {

cv::Mat vec3dToMat(const cv::Vec3d& v) {
    cv::Mat m(3, 1, CV_64F);
    m.at<double>(0, 0) = v[0];
    m.at<double>(1, 0) = v[1];
    m.at<double>(2, 0) = v[2];
    return m;
}

cv::Mat points2fToMat(const std::vector<cv::Point2f>& pts) {
    cv::Mat m(2, static_cast<int>(pts.size()), CV_64F);
    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        m.at<double>(0, i) = pts[i].x;
        m.at<double>(1, i) = pts[i].y;
    }
    return m;
}

} // namespace

MirrorCamera::MirrorCamera(const cv::Mat& K, const MirrorPlane& mirrorPlane)
    : K_(K.clone()), mirrorPlane_(mirrorPlane) {
    if (K_.empty() || K_.rows != 3 || K_.cols != 3) {
        throw std::invalid_argument("Invalid camera intrinsic matrix");
    }
    updateReflectionMatrix();
}

void MirrorCamera::setMirrorPlane(const MirrorPlane& plane) {
    mirrorPlane_ = plane;
    // Ensure normal is normalized
    double norm = cv::norm(mirrorPlane_.normal);
    if (norm > 1e-6) {
        mirrorPlane_.normal = mirrorPlane_.normal / norm;
    } else {
        std::cerr << "Warning: Mirror plane normal has near-zero length\n";
    }
    updateReflectionMatrix();
}

cv::Mat MirrorCamera::computeReflectionMatrix(const cv::Vec3d& n) {
    // R_mirror = I - 2 * n * n^T
    // First normalize the normal vector
    cv::Vec3d normal = n / cv::norm(n);
    
    cv::Mat n_mat = vec3dToMat(normal);
    cv::Mat nnt = n_mat * n_mat.t();               // 3x3 matrix
    
    cv::Mat I = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat R_mirror = I - 2.0 * nnt;
    
    return R_mirror;
}

cv::Point3d MirrorCamera::reflectPoint(const cv::Point3d& point, const MirrorPlane& plane) {
    // P' = P - 2 * (n · (P - p0)) * n
    cv::Vec3d v = cv::Vec3d(point) - plane.pointOnPlane;
    double dist = plane.normal.dot(v);
    cv::Vec3d reflected = cv::Vec3d(point) - 2.0 * dist * plane.normal;
    return cv::Point3d(reflected[0], reflected[1], reflected[2]);
}

void MirrorCamera::reflectPose(const cv::Mat& R, const cv::Vec3d& t,
                               cv::Mat& R_out, cv::Vec3d& t_out) const {
    if (R.empty() || R.rows != 3 || R.cols != 3) {
        throw std::invalid_argument("Invalid rotation matrix");
    }
    
    // R' = R_mirror * R
    R_out = R_mirror_ * R;
    
    // t' = R_mirror * (t - p0) + p0
    cv::Vec3d t_relative = t - mirrorPlane_.pointOnPlane;
    cv::Mat t_relative_mat = vec3dToMat(t_relative);
    cv::Mat t_out_mat = R_mirror_ * t_relative_mat;
    t_out = cv::Vec3d(t_out_mat.at<double>(0, 0),
                      t_out_mat.at<double>(1, 0),
                      t_out_mat.at<double>(2, 0)) + mirrorPlane_.pointOnPlane;
}

cv::Mat MirrorCamera::createProjectionMatrix(const cv::Mat& R, const cv::Vec3d& t) const {
    if (R.empty() || R.rows != 3 || R.cols != 3) {
        throw std::invalid_argument("Invalid rotation matrix");
    }
    
    // Create [R | t]
    cv::Mat t_mat = vec3dToMat(t);
    cv::Mat Rt;
    cv::hconcat(R, t_mat, Rt); // [R | t] = 3x4
    
    // P = K * [R | t]
    cv::Mat P = K_ * Rt;
    
    return P;
}

MirrorCamera::TriangulationResult MirrorCamera::triangulate(
    const PoseResult& poseResult, const cv::Mat& distCoeffs) {
    TriangulationResult result;
    
    if (!poseResult.realValid || !poseResult.mirrorValid) {
        std::cerr << "Error: Both real and mirror poses must be valid for triangulation\n";
        return result;
    }
    
    if (poseResult.realImagePts.size() != poseResult.mirrorImagePts.size() ||
        poseResult.realImagePts.empty()) {
        std::cerr << "Error: Image point counts must match and be non-empty\n";
        return result;
    }
    
    // Create projection matrices
    cv::Mat P1 = createProjectionMatrix(poseResult.realR, poseResult.realT);
    cv::Mat P2 = createProjectionMatrix(poseResult.mirrorR, poseResult.mirrorT);
    
    // Convert to 2xN matrices for OpenCV triangulation
    cv::Mat pts1 = points2fToMat(poseResult.realImagePts);
    cv::Mat pts2 = points2fToMat(poseResult.mirrorImagePts);
    
    // Triangulate using linear method
    cv::Mat points4D;
    cv::triangulatePoints(P1, P2, pts1, pts2, points4D);  // 4xN
    
    // Convert from homogeneous coordinates to 3D
    result.points3D.clear();
    result.reprojErrors.clear();
    
    for (int i = 0; i < points4D.cols; ++i) {
        double w = points4D.at<double>(3, i);
        if (std::abs(w) < 1e-6) {
            std::cerr << "Warning: Point " << i << " has near-zero homogeneous coordinate\n";
            continue;
        }
        
        cv::Point3d pt3D(
            points4D.at<double>(0, i) / w,
            points4D.at<double>(1, i) / w,
            points4D.at<double>(2, i) / w
        );
        
        result.points3D.push_back(pt3D);
        
        // Compute reprojection error
        double error = computeReprojectionError(
            pt3D,
            poseResult.realImagePts[i],
            poseResult.mirrorImagePts[i],
            P1, P2
        );
        result.reprojErrors.push_back(error);
    }
    
    if (!result.reprojErrors.empty()) {
        result.meanReprojError = std::accumulate(result.reprojErrors.begin(),
                                                 result.reprojErrors.end(), 0.0) /
                                 result.reprojErrors.size();
    }
    
    result.valid = !result.points3D.empty();
    return result;
}

std::vector<cv::Point2f> MirrorCamera::correctMirrorImagePoints(
    const std::vector<cv::Point2f>& mirrorImagePoints,
    int imageWidth) {
    std::vector<cv::Point2f> corrected;
    corrected.reserve(mirrorImagePoints.size());
    
    for (const auto& pt : mirrorImagePoints) {
        // Flip x-coordinate to account for mirror left-right inversion
        corrected.push_back(cv::Point2f(imageWidth - 1 - pt.x, pt.y));
    }
    
    return corrected;
}

double MirrorCamera::computeReprojectionError(
    const cv::Point3d& point3D,
    const cv::Point2f& point2D_real,
    const cv::Point2f& point2D_mirror,
    const cv::Mat& P1, const cv::Mat& P2) const {
    
    cv::Point2f proj_real = project3DTo2D(point3D, P1);
    cv::Point2f proj_mirror = project3DTo2D(point3D, P2);
    
    if (proj_real.x < 0 || proj_mirror.x < 0) {
        return 1e9;  // Point behind camera
    }
    
    double err_real = cv::norm(proj_real - point2D_real);
    double err_mirror = cv::norm(proj_mirror - point2D_mirror);
    
    return (err_real + err_mirror) / 2.0;
}

cv::Point2f MirrorCamera::project3DTo2D(const cv::Point3d& point3D, const cv::Mat& P) {
    // project as: p = P * [X; Y; Z; 1]
    cv::Mat pt3D_homo = (cv::Mat_<double>(4, 1) << point3D.x, point3D.y, point3D.z, 1.0);
    cv::Mat pt2D_homo = P * pt3D_homo;  // 3x1
    
    double w = pt2D_homo.at<double>(2, 0);
    if (w < 1e-6) {
        return cv::Point2f(-1, -1);  // Behind camera
    }
    
    cv::Point2f pt2D(
        static_cast<float>(pt2D_homo.at<double>(0, 0) / w),
        static_cast<float>(pt2D_homo.at<double>(1, 0) / w)
    );
    
    return pt2D;
}

std::optional<MirrorCamera::MirrorPlane> MirrorCamera::estimateMirrorPlane(
    const std::vector<std::tuple<cv::Mat, cv::Vec3d, cv::Mat, cv::Vec3d>>& observedPoses) {
    
    // Planes are represented by normal n and point p0: n · (X - p0) = 0
    // For a mirror plane, the relationship between real and mirror camera centers should be symmetric
    
    if (observedPoses.size() < 3) {
        std::cerr << "Error: Need at least 3 poses for mirror plane estimation\n";
        return std::nullopt;
    }
    
    // Extract camera centers from poses
    std::vector<cv::Point3d> realCenters, mirrorCenters;
    
    for (const auto& [R_real, t_real, R_mirror, t_mirror] : observedPoses) {
        // Camera center C = -R^T * t
        cv::Mat t_mat = vec3dToMat(t_real);
        cv::Mat c_real_mat = -R_real.t() * t_mat;
        cv::Vec3d c_real(c_real_mat.at<double>(0, 0),
                        c_real_mat.at<double>(1, 0),
                        c_real_mat.at<double>(2, 0));
        
        t_mat = vec3dToMat(t_mirror);
        cv::Mat c_mirror_mat = -R_mirror.t() * t_mat;
        cv::Vec3d c_mirror(c_mirror_mat.at<double>(0, 0),
                          c_mirror_mat.at<double>(1, 0),
                          c_mirror_mat.at<double>(2, 0));
        
        realCenters.push_back(cv::Point3d(c_real[0], c_real[1], c_real[2]));
        mirrorCenters.push_back(cv::Point3d(c_mirror[0], c_mirror[1], c_mirror[2]));
    }
    
    // The mirror plane passes through the midpoints of real-mirror camera pairs
    std::vector<cv::Point3d> midpoints;
    for (size_t i = 0; i < realCenters.size(); ++i) {
        cv::Point3d mid = (realCenters[i] + mirrorCenters[i]) * 0.5;
        midpoints.push_back(mid);
    }
    
    // Fit a plane to midpoints using PCA
    cv::Mat pointsMat(midpoints.size(), 3, CV_64F);
    for (size_t i = 0; i < midpoints.size(); ++i) {
        pointsMat.at<double>(i, 0) = midpoints[i].x;
        pointsMat.at<double>(i, 1) = midpoints[i].y;
        pointsMat.at<double>(i, 2) = midpoints[i].z;
    }
    
    // Compute mean
    cv::Mat mean = cv::Mat::zeros(1, 3, CV_64F);
    for (int i = 0; i < pointsMat.rows; ++i) {
        mean += pointsMat.row(i);
    }
    mean /= pointsMat.rows;
    
    // Center data
    cv::Mat centered = pointsMat - cv::repeat(mean, pointsMat.rows, 1);
    
    // Compute covariance
    cv::Mat cov = centered.t() * centered / (centered.rows - 1);
    
    // Eigen decomposition
    cv::Mat eigenvalues, eigenvectors;
    cv::eigen(cov, eigenvalues, eigenvectors);
    
    // Normal is eigenvector with smallest eigenvalue
    cv::Vec3d normal(
        eigenvectors.at<double>(2, 0),
        eigenvectors.at<double>(2, 1),
        eigenvectors.at<double>(2, 2)
    );
    
    cv::Point3d p0(mean.at<double>(0, 0),
                   mean.at<double>(0, 1),
                   mean.at<double>(0, 2));
    
    return MirrorPlane(normal, cv::Vec3d(p0.x, p0.y, p0.z));
}

bool MirrorCamera::validateTriangulatedPoint(const cv::Point3d& point3D,
                                            const PoseResult& poseResult,
                                            const cv::Mat& distCoeffs,
                                            double maxReprojError) const {
    
    // For now, just check if it's in front of both cameras
    // Full validation would project and check reprojection error
    
    // Real camera: Z > 0
    cv::Mat ptMat = (cv::Mat_<double>(3, 1) << point3D.x, point3D.y, point3D.z);
    cv::Mat ptInRealCam_mat = poseResult.realR * ptMat;
    cv::Vec3d ptInRealCam(ptInRealCam_mat.at<double>(0, 0),
                          ptInRealCam_mat.at<double>(1, 0),
                          ptInRealCam_mat.at<double>(2, 0));
    ptInRealCam = ptInRealCam + poseResult.realT;
    
    // Mirror camera: Z > 0
    cv::Mat ptInMirrorCam_mat = poseResult.mirrorR * ptMat;
    cv::Vec3d ptInMirrorCam(ptInMirrorCam_mat.at<double>(0, 0),
                            ptInMirrorCam_mat.at<double>(1, 0),
                            ptInMirrorCam_mat.at<double>(2, 0));
    ptInMirrorCam = ptInMirrorCam + poseResult.mirrorT;
    
    return (ptInRealCam[2] > 0) && (ptInMirrorCam[2] > 0);
}

void MirrorCamera::drawDebugVisualization(cv::Mat& image,
                                         const PoseResult& poseResult,
                                         const std::vector<cv::Point3d>& points3D,
                                         float axisLength) const {
    if (image.empty()) {
        return;
    }
    
    // Draw real camera coordinate frame (if valid)
    if (poseResult.realValid) {
        cv::drawFrameAxes(image, K_, cv::Mat::zeros(1, 4, CV_64F),
                          cv::Mat::eye(3, 3, CV_64F),
                          cv::Mat::zeros(3, 1, CV_64F),
                          axisLength);
    }
    
    // Draw detected points in real image
    for (const auto& pt : poseResult.realImagePts) {
        cv::circle(image, cv::Point(pt), 3, cv::Scalar(0, 255, 0), -1);
    }
    
    // Draw detected points in mirror image (on right half)
    for (const auto& pt : poseResult.mirrorImagePts) {
        cv::circle(image, cv::Point(static_cast<int>(pt.x), static_cast<int>(pt.y)),
                   3, cv::Scalar(255, 0, 0), -1);
    }
}

void MirrorCamera::printMirrorPlaneInfo() const {
    std::cout << "\n=== Mirror Plane Information ===\n";
    std::cout << "Normal vector: ["
              << std::fixed << std::setprecision(4)
              << mirrorPlane_.normal[0] << ", "
              << mirrorPlane_.normal[1] << ", "
              << mirrorPlane_.normal[2] << "]\n";
    std::cout << "Point on plane: ["
              << mirrorPlane_.pointOnPlane[0] << ", "
              << mirrorPlane_.pointOnPlane[1] << ", "
              << mirrorPlane_.pointOnPlane[2] << "]\n";
    std::cout << "================================\n\n";
}

void MirrorCamera::printTriangulationResult(const TriangulationResult& result) {
    std::cout << "\n=== Triangulation Result ===\n";
    std::cout << "Valid: " << (result.valid ? "Yes" : "No") << "\n";
    std::cout << "Points triangulated: " << result.points3D.size() << "\n";
    std::cout << "Mean reprojection error: "
              << std::fixed << std::setprecision(4)
              << result.meanReprojError << " pixels\n";
    
    if (!result.points3D.empty()) {
        std::cout << "\nFirst 5 triangulated points:\n";
        for (size_t i = 0; i < std::min(size_t(5), result.points3D.size()); ++i) {
            std::cout << "  Point " << i << ": ["
                      << result.points3D[i].x << ", "
                      << result.points3D[i].y << ", "
                      << result.points3D[i].z << "] "
                      << "(error: " << result.reprojErrors[i] << " px)\n";
        }
    }
    std::cout << "=============================\n\n";
}

void MirrorCamera::updateReflectionMatrix() {
    R_mirror_ = computeReflectionMatrix(mirrorPlane_.normal);
}
