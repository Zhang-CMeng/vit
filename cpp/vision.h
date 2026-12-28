#pragma once
#include <opencv2/opencv.hpp>
#include <QFile>
#include <QJsonObject>
#include <algorithm>
#include <stdexcept>

namespace inspection {
inline QByteArray readBytes(const QString &path) {
    QFile file(path);
    if (!file.open(QFile::ReadOnly))
        throw std::runtime_error(("Cannot open " + path).toStdString());
    return file.readAll();
}

inline cv::Mat readImage(const QString &path, int mode) {
    auto bytes = readBytes(path);
    cv::Mat encoded(1, bytes.size(), CV_8U, bytes.data());
    auto image = cv::imdecode(encoded, mode);
    if (image.empty())
        throw std::runtime_error("Invalid image");
    return image;
}

struct Reference {
    cv::Mat med, t, mask, small, thumb;
    explicit Reference(const QString &prefix)
        : med(readImage(prefix + "_med.png", 0)), t(readImage(prefix + "_t.png", 0)),
          mask(readImage(prefix + "_m.png", 0)) {
        if (med.size() != t.size() || t.size() != mask.size())
            throw std::runtime_error("Template size mismatch");
        cv::resize(t, small, {}, .25, .25, cv::INTER_AREA);
        cv::resize(med, thumb, {128, 96}, 0, 0, cv::INTER_AREA);
    }
    cv::Mat align(const cv::Mat &image, double minimum) const {
        cv::Mat reduced, aligned, warp = cv::Mat::eye(2, 3, CV_32F);
        cv::resize(image, reduced, {}, .25, .25, cv::INTER_AREA);
        try {
            double ecc =
                cv::findTransformECC(small, reduced, warp, cv::MOTION_TRANSLATION,
                                     {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, .0001});
            if (!std::isfinite(ecc) || ecc < minimum)
                return {};
        } catch (const cv::Exception &) {
            return {};
        }
        warp.col(2) *= 4;
        cv::warpAffine(image, aligned, warp, t.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
        return aligned;
    }
};

struct Region {
    cv::Rect rect;
    int area;
};
using Regions = std::vector<Region>;

inline Regions components(const cv::Mat &diff, int threshold) {
    cv::Mat binary, labels, stats, centroids;
    cv::threshold(diff, binary, threshold, 255, cv::THRESH_BINARY);
    int n = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);
    Regions out;
    for (int i = 1; i < n; ++i) {
        const auto *row = stats.ptr<int>(i);
        if (row[4] >= 30)
            out.push_back({{row[0], row[1], row[2], row[3]}, row[4]});
    }
    std::stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.area > b.area; });
    return out;
}

inline Regions propose(const Reference &ref, const cv::Mat &image, const QJsonObject &cfg) {
    cv::Mat d;
    cv::GaussianBlur(image, d, {3, 3}, 0);
    cv::absdiff(d, ref.t, d);
    cv::bitwise_and(d, ref.mask, d);
    int threshold = cfg["threshold"].toInt();
    auto strong = components(d, threshold);
    Regions selected;
    for (const auto &box : strong) {
        if (box.area < cfg["min_area"].toInt())
            break;
        selected.push_back(box);
        if (int(selected.size()) >= cfg["max_primary"].toInt())
            break;
    }
    // Supplementary channel uses fixed thresholds independently of the main channel.
    if (threshold != 100)
        strong = components(d, 100);
    const auto cap = selected.size() + 4;
    auto append = [&](const Regions &list, int minArea) {
        for (const auto &box : list) {
            if (selected.size() >= cap || box.area < minArea)
                break;
            auto r = box.rect;
            if (std::max(r.width, r.height) > 240)
                continue;
            auto patch = (cv::Rect(r.x - 6, r.y - 6, r.width + 12, r.height + 12) &
                          cv::Rect({}, image.size()));
            cv::Scalar mean, sd;
            cv::meanStdDev(ref.med(patch), mean, sd);
            if (mean[0] < 140 || sd[0] > 22)
                continue;
            double x = r.x + r.width * .5, y = r.y + r.height * .5;
            auto near = [&](const Region &b) {
                return x >= b.rect.x - 12 && x <= b.rect.br().x + 12 && y >= b.rect.y - 12 &&
                       y <= b.rect.br().y + 12;
            };
            if (!std::any_of(selected.begin(), selected.end(), near))
                selected.push_back(box);
        }
    };
    append(strong, 100);
    if (selected.size() < cap)
        append(components(d, 50), 70);
    return selected;
}

inline void preprocess(const cv::Mat &image, cv::Rect r, float *output) {
    int side = std::min({image.cols, image.rows, std::max(224, 2 * std::max(r.width, r.height))});
    int x = std::clamp(r.x + r.width / 2 - side / 2, 0, image.cols - side);
    int y = std::clamp(r.y + r.height / 2 - side / 2, 0, image.rows - side);
    cv::Mat crop;
    cv::resize(image({x, y, side, side}), crop, {224, 224}, 0, 0, cv::INTER_AREA);
    constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 224 * 224; ++i)
            output[c * 224 * 224 + i] = (crop.data[i] / 255.f - mean[c]) / sd[c];
}
} // namespace inspection
