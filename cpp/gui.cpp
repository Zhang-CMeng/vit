#include "client.h"
#include <QtWidgets>
#include <QtConcurrent>
int main(int argc, char **argv) {
    QApplication app(argc, argv);
    QWidget window;
    window.setWindowTitle("ViT | Offline inspection");
    auto layout = new QVBoxLayout(&window);
    auto view = new QComboBox;
    view->addItems({"Auto", "1_0", "1_1", "2_0", "3_0", "3_1"});
    auto open = new QPushButton("Inspect images...");
    auto output = new QPlainTextEdit;
    output->setReadOnly(true);
    layout->addWidget(view);
    layout->addWidget(open);
    layout->addWidget(output);
    QFutureWatcher<QStringList> watcher;
    QObject::connect(open, &QPushButton::clicked, [&] {
        auto files = QFileDialog::getOpenFileNames(&window, "Select images", {},
                                                   "Images (*.png *.jpg *.bmp *.tif)");
        if (files.isEmpty())
            return;
        open->setEnabled(false);
        output->setPlainText("Inspecting...");
        auto id = view->currentIndex() ? view->currentText() : QString();
        watcher.setFuture(QtConcurrent::run([files, id] { return inspectBatch(files, id); }));
    });
    QObject::connect(&watcher, &QFutureWatcher<QStringList>::finished, [&] {
        output->setPlainText(watcher.result().join("\n"));
        open->setEnabled(true);
    });
    window.resize(850, 480);
    window.show();
    int rc = app.exec();
    watcher.waitForFinished();
    return rc;
}
