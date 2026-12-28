#include "ibasealgorithm.h"
#include <QProcess>
#include <QJsonDocument>
#include <QElapsedTimer>

class Detector final : public IBaseAlg {
    QProcess worker;
public:
    ~Detector() override {
        worker.closeWriteChannel();
        if (!worker.waitForFinished(3000)) {
            worker.kill();
            worker.waitForFinished();
        }
    }
    bool initAlgoparam(const QString& root, const QString& python) override {
        worker.setWorkingDirectory(root);
        worker.setProcessChannelMode(QProcess::ForwardedErrorChannel);
        worker.start(python, {"-X","utf8","-u","-m","engine.detect","--worker"});
        return worker.waitForStarted();
    }
    QJsonObject doing(const QString& image, const QString& view) override {
        const QJsonObject request{{"image",image},{"view",view}};
        auto line = QJsonDocument(request).toJson(QJsonDocument::Compact) + '\n';
        if (worker.state()!=QProcess::Running || worker.write(line)!=line.size())
            return {{"decision","ERROR"},{"message","Worker unavailable"}};
        QElapsedTimer timer;
        timer.start();
        while (!worker.canReadLine()) {
            int left = 120000 - int(timer.elapsed());
            if (left<=0 || !worker.waitForReadyRead(left)) {
                worker.kill();
                return {{"decision","ERROR"},{"message","Worker exited or timed out"}};
            }
        }
        auto response = QJsonDocument::fromJson(worker.readLine()).object();
        if (response.value("decision").toString().isEmpty())
            return {{"decision","ERROR"},{"message","Invalid worker response"}};
        response["ms"] = double(timer.elapsed());
        return response;
    }
};
extern "C" Q_DECL_EXPORT IBaseAlg* CreateExportAlgObj() { return new Detector; }
extern "C" Q_DECL_EXPORT void DeleteExportAlgObj(IBaseAlg* p) { delete p; }
