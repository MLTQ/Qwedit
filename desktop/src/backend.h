#pragma once

#include "filepicker.h"

#include <QNetworkAccessManager>
#include <QObject>
#include <QPointer>
#include <QProcess>
#include <QStringList>
#include <QTimer>
#include <QVariantList>

class Backend : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString serverUrl READ serverUrl WRITE setServerUrl NOTIFY serverUrlChanged)
    Q_PROPERTY(bool serverOnline READ serverOnline NOTIFY statusChanged)
    Q_PROPERTY(bool serverOwned READ serverOwned NOTIFY statusChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded NOTIFY statusChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY statusChanged)
    Q_PROPERTY(QString modelId READ modelId NOTIFY statusChanged)
    Q_PROPERTY(QString modelFamily READ modelFamily NOTIFY statusChanged)
    Q_PROPERTY(QString quantMode READ quantMode NOTIFY statusChanged)
    Q_PROPERTY(QString gpuName READ gpuName NOTIFY statusChanged)
    Q_PROPERTY(double vramTotalMib READ vramTotalMib NOTIFY statusChanged)
    Q_PROPERTY(double vramUsedMib READ vramUsedMib NOTIFY statusChanged)
    Q_PROPERTY(double vramEngineMib READ vramEngineMib NOTIFY statusChanged)
    Q_PROPERTY(QString progressStage READ progressStage NOTIFY statusChanged)
    Q_PROPERTY(int progressStep READ progressStep NOTIFY statusChanged)
    Q_PROPERTY(int progressTotal READ progressTotal NOTIFY statusChanged)
    Q_PROPERTY(QString progressMessage READ progressMessage NOTIFY statusChanged)
    Q_PROPERTY(QString errorText READ errorText NOTIFY errorChanged)
    Q_PROPERTY(QString currentImagePath READ currentImagePath NOTIFY imageChanged)
    Q_PROPERTY(QString currentMeta READ currentMeta NOTIFY imageChanged)
    Q_PROPERTY(QString lastSeed READ lastSeed NOTIFY imageChanged)
    Q_PROPERTY(QVariantList history READ history NOTIFY historyChanged)
    Q_PROPERTY(int historyIndex READ historyIndex NOTIFY historyChanged)
    Q_PROPERTY(QStringList availableModels READ availableModels NOTIFY modelsChanged)
    Q_PROPERTY(int selectedModelIndex READ selectedModelIndex WRITE setSelectedModelIndex NOTIFY modelsChanged)
    Q_PROPERTY(QStringList availableDevices READ availableDevices NOTIFY devicesChanged)
    Q_PROPERTY(int selectedDeviceIndex READ selectedDeviceIndex WRITE setSelectedDeviceIndex NOTIFY devicesChanged)
    Q_PROPERTY(QString consoleLog READ consoleLog NOTIFY consoleChanged)

    // Autobrane properties
    Q_PROPERTY(QStringList autobranePacks READ autobranePacks NOTIFY autobraneChanged)
    Q_PROPERTY(QString autobranePath READ autobranePath WRITE setAutobranePath NOTIFY autobraneChanged)
    Q_PROPERTY(int autobraneLockCount READ autobraneLockCount NOTIFY autobraneChanged)
    Q_PROPERTY(QString autobranePrompt READ autobranePrompt NOTIFY autobraneChanged)
    Q_PROPERTY(QString autobraneImagePath READ autobraneImagePath NOTIFY autobraneChanged)
    Q_PROPERTY(QString autobraneSeed READ autobraneSeed NOTIFY autobraneChanged)
    Q_PROPERTY(int autobraneStepCount READ autobraneStepCount NOTIFY autobraneChanged)

public:
    explicit Backend(FilePicker *picker = nullptr, const QString &repoRoot = {},
                     bool enablePolling = true, QObject *parent = nullptr);
    ~Backend() override;

    QString serverUrl() const { return m_serverUrl; }
    void setServerUrl(const QString &url);

    bool serverOnline() const { return m_serverOnline; }
    bool serverOwned() const { return m_serverProcess.state() != QProcess::NotRunning; }
    bool modelLoaded() const { return m_modelLoaded; }
    bool busy() const { return m_busy; }
    QString modelId() const { return m_modelId; }
    QString modelFamily() const { return m_modelFamily; }
    QString quantMode() const { return m_quantMode; }
    QString gpuName() const { return m_gpuName; }
    double vramTotalMib() const { return m_vramTotalMib; }
    double vramUsedMib() const { return m_vramUsedMib; }
    double vramEngineMib() const { return m_vramEngineMib; }
    QString progressStage() const { return m_progressStage; }
    int progressStep() const { return m_progressStep; }
    int progressTotal() const { return m_progressTotal; }
    QString progressMessage() const { return m_progressMessage; }
    QString errorText() const { return m_errorText; }
    QString currentImagePath() const { return m_currentImagePath; }
    QString currentMeta() const { return m_currentMeta; }
    QString lastSeed() const { return m_lastSeed; }
    QVariantList history() const { return m_history; }
    int historyIndex() const { return m_historyIndex; }
    QStringList availableModels() const { return m_availableModelNames; }
    int selectedModelIndex() const { return m_selectedModelIndex; }
    void setSelectedModelIndex(int idx);
    QStringList availableDevices() const { return m_availableDeviceLabels; }
    int selectedDeviceIndex() const { return m_selectedDeviceIndex; }
    void setSelectedDeviceIndex(int idx);
    QString consoleLog() const { return m_consoleLog; }

    QStringList autobranePacks() const { return m_autobranePacks; }
    QString autobranePath() const { return m_autobranePath; }
    void setAutobranePath(const QString &path);
    int autobraneLockCount() const { return m_autobraneLockCount; }
    QString autobranePrompt() const { return m_autobranePrompt; }
    QString autobraneImagePath() const { return m_autobraneImagePath; }
    QString autobraneSeed() const { return m_autobraneSeed; }
    int autobraneStepCount() const { return m_abFetchedSteps; }

    Q_INVOKABLE void refreshModels();
    Q_INVOKABLE void refreshDevices();
    Q_INVOKABLE void refreshAutobranePacks();
    Q_INVOKABLE void attachAutobraneViewer(QObject *viewerObj);
    Q_INVOKABLE void fetchAutobraneRun(bool forceFull = false);
    Q_INVOKABLE void toggleServer();
    Q_INVOKABLE void startServer();
    Q_INVOKABLE void stopServer();
    Q_INVOKABLE void toggleVramLoad();
    Q_INVOKABLE void generate(const QString &prompt, const QString &negativePrompt,
                              int width, int height, int steps, double cfg,
                              const QString &seedText);
    Q_INVOKABLE void cancelGeneration();
    Q_INVOKABLE void saveCurrentImage();
    Q_INVOKABLE void selectHistory(int index);
    Q_INVOKABLE void stepHistory(int delta);
    Q_INVOKABLE void copyApiCurl(const QString &prompt, int width, int height, int steps,
                                 double cfg, const QString &seedText);
    Q_INVOKABLE QString sampleJsonLayout() const;
    Q_INVOKABLE void clearError();

    // Testable helpers
    static bool copyFileAtomically(const QString &srcPath, const QString &dstPath, QString *errOut = nullptr);
    static QStringList parseNvidiaSmiCsv(const QString &csv, QVector<int> *idsOut = nullptr);

signals:
    void serverUrlChanged();
    void statusChanged();
    void errorChanged();
    void imageChanged();
    void historyChanged();
    void modelsChanged();
    void devicesChanged();
    void consoleChanged();
    void autobraneChanged();
    void historyPromptSelected(const QString &prompt, const QString &seedText);
    void toastMessage(const QString &text);

private:
    void pollHealth();
    void selectBestPackForModel(const QString &modelId);
    void appendLog(const QString &chunk);
    QString findServerBinary() const;
    void handleSavePath(const QString &dstPath);

    FilePicker *m_picker = nullptr;
    QString m_repoRoot;
    QString m_serverUrl = "http://127.0.0.1:8006";

    QNetworkAccessManager m_nam;
    QTimer m_pollTimer;
    QProcess m_serverProcess;

    bool m_serverOnline = false;
    bool m_modelLoaded = false;
    bool m_busy = false;
    bool m_healthInFlight = false;
    QString m_modelId;
    QString m_modelFamily;
    QString m_quantMode;
    QString m_gpuName = "GPU";
    double m_vramTotalMib = 0.0;
    double m_vramUsedMib = 0.0;
    double m_vramEngineMib = 0.0;
    QString m_progressStage;
    int m_progressStep = 0;
    int m_progressTotal = 0;
    QString m_progressMessage;
    QString m_errorText;

    QString m_currentImagePath;
    QString m_currentMeta;
    QString m_lastSeed;
    QVariantList m_history;
    int m_historyIndex = -1;

    QStringList m_availableModelNames;
    QStringList m_availableModelPaths;
    int m_selectedModelIndex = 0;
    QStringList m_availableDeviceLabels;
    QVector<int> m_availableDeviceIds;
    int m_selectedDeviceIndex = 0;
    bool m_deviceSwitchInFlight = false;
    QString m_consoleLog;

    // Autobrane live telemetry & pack management
    QPointer<QObject> m_abViewerObj;
    QStringList m_autobranePacks;
    QString m_autobranePath;
    bool m_userPinnedPack = false;
    QString m_lastPackModelId;
    int m_autobraneLockCount = 0;
    quint64 m_abRunId = 0;
    int m_abFetchedSteps = 0;
    bool m_abFetchedSpatial = false;
    bool m_abFetchInFlight = false;
    QString m_autobranePrompt;
    QString m_autobraneImagePath;
    QString m_autobraneSeed;
};
