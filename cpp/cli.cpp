#include "client.h"
#include <QCommandLineParser>
#include <iostream>
int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    QCommandLineParser parser;
    parser.addHelpOption();
    parser.addOption({"view", "Template ID", "id"});
    parser.addPositionalArgument("images", "Files to inspect", "images...");
    parser.process(app);
    if (parser.positionalArguments().isEmpty())
        parser.showHelp(2);
    int status = 0;
    for (const auto &line : inspectBatch(parser.positionalArguments(), parser.value("view"))) {
        std::cout << line.toUtf8().constData() << std::endl;
        if (QJsonDocument::fromJson(line.toUtf8()).object()["decision"] == "ERROR")
            status = 1;
    }
    return status;
}
