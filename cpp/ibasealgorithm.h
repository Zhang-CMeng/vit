#pragma once
#include <QJsonObject>
#include <QString>

// Adapted from the WIKKY plugin interface. File input, not ABI-compatible.
struct IBaseAlg {
    virtual ~IBaseAlg() = default;
    virtual bool initAlgoparam(const QString &root, const QString &backend) = 0;
    virtual QJsonObject doing(const QString &image, const QString &view) = 0;
};
using CreateAlgorithm = IBaseAlg *(*)();
using DeleteAlgorithm = void (*)(IBaseAlg *);
