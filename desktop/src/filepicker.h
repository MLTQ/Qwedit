#pragma once

#include <QObject>
#include <QString>

class FilePicker : public QObject {
    Q_OBJECT

public:
    explicit FilePicker(QObject *parent = nullptr) : QObject(parent) {}
    ~FilePicker() override = default;

    virtual void savePng(const QString &title, const QString &suggestedName) = 0;

signals:
    void saveSelected(const QString &path);
    void failed(const QString &message);
};
