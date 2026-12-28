#include "ibasealgorithm.h"
#include "encoder.h"
#include <QDebug>
#include <QElapsedTimer>
#include <QJsonArray>
#include <QJsonDocument>
#include <map>

using namespace inspection;

class Detector final : public IBaseAlg {
    Encoder encoder;
    QJsonObject cfg, limits;
    QString assetDir;
    std::map<QString, Reference> refs;
    Reference &reference(const QString &id) {
        if (!limits.contains(id))
            throw std::runtime_error("Unknown view");
        return refs.try_emplace(id, assetDir + id).first->second;
    }

    QJsonObject inspect(const QString &path, QString view) {
        cv::Mat im;
        cv::cvtColor(readImage(path, cv::IMREAD_COLOR), im, cv::COLOR_BGR2GRAY);
        if (view.isEmpty()) {
            cv::Mat thumb;
            cv::resize(im, thumb, {128, 96}, 0, 0, cv::INTER_AREA);
            double best = 1e9;
            for (auto v : cfg["auto_views"].toArray()) {
                auto id = v.toString();
                double distance = cv::norm(thumb, reference(id).thumb, cv::NORM_L1) / thumb.total();
                if (distance < best) {
                    best = distance;
                    view = id;
                }
            }
            if (best > cfg["view_distance"].toDouble())
                return {{"decision", "VIEW_REVIEW"}};
        }
        auto &ref = reference(view);
        if (im.size() != ref.t.size())
            return {{"decision", "SIZE_REVIEW"}};
        auto aligned = ref.align(im, cfg["min_ecc"].toDouble());
        if (aligned.empty())
            return {{"decision", "ALIGN_REVIEW"}};
        double limit = limits[view].toDouble();
        QJsonArray boxes, scores;
        bool alarm = false;
        for (const auto &region : propose(ref, aligned, cfg)) {
            auto r = region.rect;
            boxes.append(QJsonArray{r.x, r.y, r.width, r.height, region.area});
            float value = encoder.score(ref.med, aligned, region);
            scores.append(double(value));
            alarm |= value > limit;
        }
        return {{"decision", alarm ? "SUSPECT" : "NO_ALARM"},
                {"view", view},
                {"threshold", limit},
                {"boxes", boxes},
                {"scores", scores}};
    }

  public:
    bool initAlgoparam(const QString &root, const QString &backend) override {
        try {
            cv::setNumThreads(4);
            cfg = QJsonDocument::fromJson(readBytes(root + "/config/detector.json")).object();
            limits = cfg["limits"].toObject();
            for (auto it = limits.begin(); it != limits.end(); ++it)
                if (!it.value().isDouble() || it.value().toDouble() < 0 ||
                    it.value().toDouble() > 2)
                    throw std::runtime_error("Invalid anomaly threshold");
            if (limits.isEmpty() || cfg["max_primary"].toInt() <= 0 ||
                cfg["min_area"].toInt() < 30 || cfg["threshold"].toInt() <= 0 ||
                cfg["threshold"].toInt() > 255 || !cfg["min_ecc"].isDouble() ||
                !cfg["view_distance"].isDouble())
                throw std::runtime_error("Invalid config");
            assetDir = root + "/assets/";
            refs.clear();
            encoder.initialize(assetDir + "dino.onnx", backend);
            return true;
        } catch (const std::exception &ex) {
            qCritical() << ex.what();
            return false;
        }
    }
    QJsonObject doing(const QString &image, const QString &view) override {
        QElapsedTimer timer;
        timer.start();
        QJsonObject reply;
        try {
            reply = inspect(image, view);
        } catch (const std::exception &ex) {
            reply = {{"decision", "ERROR"}, {"message", ex.what()}};
        }
        reply["ms"] = timer.nsecsElapsed() / 1e6;
        reply["image"] = image;
        reply["provider"] = encoder.backend();
        return reply;
    }
};
extern "C" Q_DECL_EXPORT IBaseAlg *CreateExportAlgObj() { return new Detector; }
extern "C" Q_DECL_EXPORT void DeleteExportAlgObj(IBaseAlg *obj) { delete obj; }
