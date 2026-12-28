#pragma once
#include "ibasealgorithm.h"
#include <QCoreApplication>
#include <QLibrary>
#include <QFileInfo>
#include <QDir>
#include <QJsonDocument>
#include <memory>

inline QStringList inspectBatch(const QStringList& paths, const QString& view) {
    auto error=[](QString msg) {
        return QStringList{QString::fromUtf8(QJsonDocument(QJsonObject{
            {"decision","ERROR"},{"message",msg}}).toJson(QJsonDocument::Compact))};
    };
    QLibrary dll(QCoreApplication::applicationDirPath()+"/VitAlgo");
    auto create = reinterpret_cast<CreateAlgorithm>(dll.resolve("CreateExportAlgObj"));
    auto destroy = reinterpret_cast<DeleteAlgorithm>(dll.resolve("DeleteExportAlgObj"));
    if (!create || !destroy) return error(dll.errorString());
    std::unique_ptr<IBaseAlg,DeleteAlgorithm> alg(create(),destroy);
    QDir root(QCoreApplication::applicationDirPath());
    while (!root.exists("engine/detect.py") && root.cdUp()) {}
    if (!root.exists("engine/detect.py")) root=QDir::current();
    if (!alg || !alg->initAlgoparam(root.absolutePath(),qEnvironmentVariable("VIT_PYTHON","python")))
        return error("Check VIT_PYTHON and the project directory");
    QStringList results;
    for (const auto& path : paths) {
        auto reply=alg->doing(QFileInfo(path).absoluteFilePath(),view);
        results.append(QString::fromUtf8(QJsonDocument(reply).toJson(QJsonDocument::Compact)));
    }
    return results;
}
