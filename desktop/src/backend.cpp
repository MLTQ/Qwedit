#include "backend.h"
#include "xenobrane_flight.h"

#include <QClipboard>
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QProcessEnvironment>
#include <QStandardPaths>
#include <QUrl>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

QString detectRepoRoot(const QString &explicitRoot) {
    if (!explicitRoot.isEmpty())
        return explicitRoot;
    const QString envRoot = qEnvironmentVariable("QWEDIT_ROOT");
    if (!envRoot.isEmpty() && QDir(envRoot).exists())
        return envRoot;

    // Walk up from executable directory looking for `models/` or `build/apps/serve/qwedit-serve`
    QDir dir(QCoreApplication::applicationDirPath());
    for (int i = 0; i < 5; ++i) {
        if (dir.exists("models") || dir.exists("build/apps/serve/qwedit-serve"))
            return dir.absolutePath();
        if (!dir.cdUp())
            break;
    }
    return QDir::currentPath();
}

}  // namespace

Backend::Backend(FilePicker *picker, const QString &repoRoot, bool enablePolling, QObject *parent)
    : QObject(parent),
      m_picker(picker),
      m_repoRoot(detectRepoRoot(repoRoot)) {
    if (m_picker) {
        connect(m_picker, &FilePicker::saveSelected, this, &Backend::handleSavePath);
        connect(m_picker, &FilePicker::failed, this, [this](const QString &msg) {
            m_errorText = msg;
            emit errorChanged();
        });
    }

    m_serverProcess.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_serverProcess, &QProcess::readyReadStandardOutput, this, [this] {
        appendLog(QString::fromUtf8(m_serverProcess.readAllStandardOutput()));
    });
    connect(&m_serverProcess, &QProcess::started, this, [this] { emit statusChanged(); });
    connect(&m_serverProcess, &QProcess::finished, this,
            [this](int code, QProcess::ExitStatus) {
                appendLog(QString("\n[qwedit-serve exited with code %1]\n").arg(code));
                emit statusChanged();
            });
    connect(&m_serverProcess, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
        m_errorText = tr("Failed to launch qwedit-serve: %1").arg(m_serverProcess.errorString());
        emit errorChanged();
        emit statusChanged();
    });

    refreshModels();
    refreshDevices();
    refreshAutobranePacks();

    m_pollTimer.setInterval(800);
    connect(&m_pollTimer, &QTimer::timeout, this, &Backend::pollHealth);
    if (enablePolling) {
        m_pollTimer.start();
        pollHealth();
    }
}

Backend::~Backend() {
    m_pollTimer.stop();
    if (m_serverProcess.state() != QProcess::NotRunning) {
        m_serverProcess.terminate();
        if (!m_serverProcess.waitForFinished(2500)) {
            m_serverProcess.kill();
            m_serverProcess.waitForFinished(1000);
        }
    }
}

void Backend::setServerUrl(const QString &url) {
    QString trimmed = url.trimmed();
    while (trimmed.endsWith('/'))
        trimmed.chop(1);
    if (trimmed.isEmpty() || trimmed == m_serverUrl)
        return;
    m_serverUrl = trimmed;
    emit serverUrlChanged();
    pollHealth();
}

void Backend::setSelectedModelIndex(int idx) {
    if (idx < 0 || idx >= m_availableModelPaths.size() || idx == m_selectedModelIndex)
        return;
    m_selectedModelIndex = idx;
    emit modelsChanged();
}

QStringList Backend::parseNvidiaSmiCsv(const QString &csv, QVector<int> *idsOut) {
    QStringList labels;
    QVector<int> ids;
    const QStringList lines = csv.split('\n', Qt::SkipEmptyParts);
    for (const QString &rawLine : lines) {
        const QStringList cols = rawLine.split(',');
        if (cols.size() < 2)
            continue;
        bool okIdx = false;
        const int devIdx = cols[0].trimmed().toInt(&okIdx);
        if (!okIdx)
            continue;
        QString name = cols[1].trimmed();
        name.remove(QStringLiteral("NVIDIA GeForce "));
        name.remove(QStringLiteral("NVIDIA "));
        QString label;
        if (cols.size() >= 3) {
            bool okMem = false;
            const double mib = cols[2].trimmed().toDouble(&okMem);
            if (okMem && mib > 0.0) {
                label = QString("GPU %1 · %2 (%3 GiB)")
                            .arg(devIdx)
                            .arg(name)
                            .arg(mib / 1024.0, 0, 'f', 0);
            }
        }
        if (label.isEmpty()) {
            label = QString("GPU %1 · %2").arg(devIdx).arg(name);
        }
        ids.push_back(devIdx);
        labels.push_back(label);
    }
    if (idsOut)
        *idsOut = ids;
    return labels;
}

void Backend::refreshDevices() {
    QProcess proc;
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    proc.setProcessEnvironment(env);
    proc.start(QStringLiteral("nvidia-smi"),
               {QStringLiteral("--query-gpu=index,name,memory.total"),
                QStringLiteral("--format=csv,noheader,nounits")});
    QVector<int> ids;
    QStringList labels;
    if (proc.waitForFinished(1500) && proc.exitCode() == 0) {
        labels = parseNvidiaSmiCsv(QString::fromUtf8(proc.readAllStandardOutput()), &ids);
    }
    if (labels.isEmpty()) {
        ids = {0};
        labels = {QStringLiteral("GPU 0")};
    }
    const int prevId = (m_selectedDeviceIndex >= 0 && m_selectedDeviceIndex < m_availableDeviceIds.size())
                           ? m_availableDeviceIds[m_selectedDeviceIndex]
                           : 0;
    m_availableDeviceIds = ids;
    m_availableDeviceLabels = labels;
    const int nextPos = m_availableDeviceIds.indexOf(prevId);
    m_selectedDeviceIndex = (nextPos >= 0) ? nextPos : 0;
    emit devicesChanged();
}

void Backend::setSelectedDeviceIndex(int idx) {
    if (idx < 0 || idx >= m_availableDeviceIds.size())
        return;
    const int targetDev = m_availableDeviceIds[idx];
    const bool changed = (idx != m_selectedDeviceIndex);
    m_selectedDeviceIndex = idx;
    if (changed)
        emit devicesChanged();

    if (!m_serverOnline || m_busy || m_deviceSwitchInFlight)
        return;

    clearError();
    m_deviceSwitchInFlight = true;
    const bool wantLoad = m_modelLoaded;
    QJsonObject body;
    body.insert("device", targetDev);
    body.insert("load", wantLoad);

    QNetworkRequest req(QUrl(m_serverUrl + "/v1/device"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);
    auto *reply = m_nam.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, targetDev] {
        m_deviceSwitchInFlight = false;
        const QByteArray raw = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        if (netErr == QNetworkReply::NoError && obj.value("ok").toBool(false)) {
            const QString gpu = obj.value("name").toString(QString("GPU %1").arg(targetDev));
            emit toastMessage(tr("Switched to GPU %1 · %2").arg(targetDev).arg(gpu));
        } else {
            const QString err = obj.value("error").toString(reply->errorString());
            m_errorText = tr("GPU switch failed: %1").arg(err);
            emit errorChanged();
        }
        pollHealth();
    });
}

void Backend::refreshModels() {
    m_availableModelNames.clear();
    m_availableModelPaths.clear();

    const QDir modelsDir(m_repoRoot + "/models");
    if (modelsDir.exists()) {
        const auto entries = modelsDir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name);
        for (const auto &fi : entries) {
            if (QFileInfo::exists(fi.absoluteFilePath() + "/manifest.json")) {
                m_availableModelNames.append(fi.fileName());
                m_availableModelPaths.append(fi.absoluteFilePath());
            }
        }
    }
    if (m_selectedModelIndex >= m_availableModelPaths.size())
        m_selectedModelIndex = 0;
    emit modelsChanged();
}

QString Backend::findServerBinary() const {
    const QStringList candidates = {
        m_repoRoot + "/build/apps/serve/qwedit-serve",
        QStandardPaths::findExecutable("qwedit-serve"),
    };
    for (const auto &c : candidates) {
        if (!c.isEmpty() && QFileInfo(c).isExecutable())
            return c;
    }
    return {};
}

void Backend::toggleServer() {
    if (serverOwned())
        stopServer();
    else
        startServer();
}

void Backend::startServer() {
    if (serverOwned())
        return;
    const QString bin = findServerBinary();
    if (bin.isEmpty()) {
        m_errorText = tr("qwedit-serve binary not found in %1/build/apps/serve").arg(m_repoRoot);
        emit errorChanged();
        return;
    }
    if (m_availableModelPaths.isEmpty()) {
        refreshModels();
        if (m_availableModelPaths.isEmpty()) {
            m_errorText = tr("No packed models with manifest.json found in %1/models").arg(m_repoRoot);
            emit errorChanged();
            return;
        }
    }

    clearError();
    const QString modelPath = m_availableModelPaths.at(m_selectedModelIndex);
    const QUrl url(m_serverUrl);
    const QString host = url.host().isEmpty() ? "127.0.0.1" : url.host();
    const int port = url.port(8006);

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    m_serverProcess.setProcessEnvironment(env);
    m_serverProcess.setWorkingDirectory(m_repoRoot);

    const int deviceId = (m_selectedDeviceIndex >= 0 && m_selectedDeviceIndex < m_availableDeviceIds.size())
                             ? m_availableDeviceIds[m_selectedDeviceIndex]
                             : 0;
    const QStringList args = {
        "--model-dir", modelPath,
        "--host", host,
        "--port", QString::number(port),
        "--device", QString::number(deviceId),
        "--output-dir", m_repoRoot + "/outputs",
    };
    appendLog(QString("$ %1 %2\n").arg(bin, args.join(' ')));
    m_serverProcess.start(bin, args);
    emit statusChanged();
}

void Backend::stopServer() {
    if (!serverOwned())
        return;
    m_serverProcess.terminate();
    emit statusChanged();
}

void Backend::toggleVramLoad() {
    if (!m_serverOnline)
        return;
    clearError();
    const QString endpoint = m_modelLoaded ? "/v1/unload" : "/v1/load";
    QNetworkRequest req(QUrl(m_serverUrl + endpoint));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_nam.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            m_errorText = reply->errorString();
            emit errorChanged();
        }
        pollHealth();
    });
}

void Backend::generate(const QString &prompt, const QString &negativePrompt,
                       int width, int height, int steps, double cfg, const QString &seedText) {
    const QString trimmed = prompt.trimmed();
    if (trimmed.isEmpty()) {
        m_errorText = tr("Enter a prompt first.");
        emit errorChanged();
        return;
    }
    if (!m_serverOnline) {
        m_errorText = tr("Server is offline. Click Start Server first.");
        emit errorChanged();
        return;
    }
    if (m_busy)
        return;

    clearError();
    m_busy = true;
    m_progressStage = "encode";
    m_progressStep = 0;
    m_progressTotal = steps;
    m_progressMessage = tr("Submitting generation request...");
    emit statusChanged();

    QJsonObject body;
    body.insert("prompt", trimmed);
    if (!negativePrompt.trimmed().isEmpty())
        body.insert("negative_prompt", negativePrompt.trimmed());
    body.insert("width", width);
    body.insert("height", height);
    body.insert("steps", steps);
    body.insert("guidance_scale", cfg);
    body.insert("response_format", "file");

    bool okSeed = false;
    const qulonglong parsedSeed = seedText.trimmed().toULongLong(&okSeed);
    if (!seedText.trimmed().isEmpty() && okSeed) {
        body.insert("seed", static_cast<qint64>(parsedSeed));
    }

    QNetworkRequest req(QUrl(m_serverUrl + "/v1/images/generations"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(600000);  // 10 min generous ceiling for 50-step CFG runs
    auto *reply = m_nam.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));

    connect(reply, &QNetworkReply::finished, this, [this, reply, trimmed] {
        reply->deleteLater();
        m_busy = false;
        const QByteArray raw = reply->readAll();
        const auto doc = QJsonDocument::fromJson(raw);
        if (reply->error() != QNetworkReply::NoError) {
            QString msg = doc.object().value("error").toObject().value("message").toString();
            if (msg.isEmpty())
                msg = reply->errorString();
            m_errorText = msg;
            emit errorChanged();
            emit statusChanged();
            return;
        }

        const auto obj = doc.object();
        const auto dataArr = obj.value("data").toArray();
        const auto meta = obj.value("qwedit").toObject();
        if (dataArr.isEmpty()) {
            m_errorText = tr("Server returned no image data.");
            emit errorChanged();
            emit statusChanged();
            return;
        }

        const QString path = dataArr.first().toObject().value("path").toString();
        const QString seedStr = QString::number(meta.value("seed").toVariant().toULongLong());
        const int w = meta.value("width").toInt();
        const int h = meta.value("height").toInt();
        const int st = meta.value("steps").toInt();
        const double encS = meta.value("encode_ms").toDouble() / 1000.0;
        const double denS = meta.value("denoise_ms").toDouble() / 1000.0;
        const double decS = meta.value("decode_ms").toDouble() / 1000.0;
        const double totS = meta.value("total_ms").toDouble() / 1000.0;
        const double peakGib = meta.value("peak_vram_mib").toDouble() / 1024.0;

        const QString metaStr = QString("%1×%2 · seed %3 · %4s (enc %5s / dit %6s / vae %7s) · %8 steps · peak %9 GiB")
                                    .arg(w)
                                    .arg(h)
                                    .arg(seedStr)
                                    .arg(totS, 0, 'f', 1)
                                    .arg(encS, 0, 'f', 1)
                                    .arg(denS, 0, 'f', 1)
                                    .arg(decS, 0, 'f', 1)
                                    .arg(st)
                                    .arg(peakGib, 0, 'f', 2);

        m_currentImagePath = path;
        m_currentMeta = metaStr;
        m_lastSeed = seedStr;

        QVariantMap entry;
        entry.insert("path", path);
        entry.insert("prompt", trimmed);
        entry.insert("seed", seedStr);
        entry.insert("meta", metaStr);
        m_history.prepend(entry);
        while (m_history.size() > 32)
            m_history.removeLast();
        m_historyIndex = 0;

        emit imageChanged();
        emit historyChanged();
        emit statusChanged();
        pollHealth();
    });
}

void Backend::cancelGeneration() {
    if (!m_serverOnline || !m_busy)
        return;
    QNetworkRequest req(QUrl(m_serverUrl + "/v1/cancel"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_nam.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, reply, &QObject::deleteLater);
}

void Backend::saveCurrentImage() {
    if (m_currentImagePath.isEmpty() || !QFileInfo::exists(m_currentImagePath)) {
        m_errorText = tr("No generated image to save yet.");
        emit errorChanged();
        return;
    }
    if (!m_picker) {
        m_errorText = tr("File picker is not configured.");
        emit errorChanged();
        return;
    }
    const QString suggested = QFileInfo(m_currentImagePath).fileName();
    m_picker->savePng(tr("Save Generated Image"), suggested);
}

bool Backend::copyFileAtomically(const QString &srcPath, const QString &dstPath, QString *errOut) {
    QFile src(srcPath);
    if (!src.open(QIODevice::ReadOnly)) {
        if (errOut) *errOut = src.errorString();
        return false;
    }
    const QByteArray bytes = src.readAll();
    const QString tmpPath = dstPath + ".tmp";
    QFile tmp(tmpPath);
    if (!tmp.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        if (errOut) *errOut = tmp.errorString();
        return false;
    }
    if (tmp.write(bytes) != bytes.size() || !tmp.flush()) {
        if (errOut) *errOut = tmp.errorString();
        tmp.close();
        QFile::remove(tmpPath);
        return false;
    }
    tmp.close();
    if (QFile::exists(dstPath))
        QFile::remove(dstPath);
    if (!QFile::rename(tmpPath, dstPath)) {
        if (errOut) *errOut = "Failed renaming temporary file into destination.";
        QFile::remove(tmpPath);
        return false;
    }
    return true;
}

void Backend::handleSavePath(const QString &dstPath) {
    if (m_currentImagePath.isEmpty() || dstPath.isEmpty())
        return;
    QString err;
    if (!copyFileAtomically(m_currentImagePath, dstPath, &err)) {
        m_errorText = tr("Could not save image: %1").arg(err);
        emit errorChanged();
        return;
    }
    emit toastMessage(tr("Saved to %1").arg(QFileInfo(dstPath).fileName()));
}

void Backend::selectHistory(int index) {
    if (index < 0 || index >= m_history.size())
        return;
    m_historyIndex = index;
    const auto entry = m_history.at(index).toMap();
    m_currentImagePath = entry.value("path").toString();
    m_currentMeta = entry.value("meta").toString();
    m_lastSeed = entry.value("seed").toString();
    emit imageChanged();
    emit historyChanged();
    emit historyPromptSelected(entry.value("prompt").toString(), m_lastSeed);
}

void Backend::stepHistory(int delta) {
    if (m_history.isEmpty())
        return;
    int next = m_historyIndex + delta;
    if (next < 0) next = 0;
    if (next >= m_history.size()) next = m_history.size() - 1;
    selectHistory(next);
}

void Backend::copyApiCurl(const QString &prompt, int width, int height, int steps,
                          double cfg, const QString &seedText) {
    QJsonObject body;
    body.insert("prompt", prompt.trimmed().isEmpty() ? "A neon shop sign reading OPEN 24H" : prompt.trimmed());
    body.insert("size", QString("%1x%2").arg(width).arg(height));
    body.insert("steps", steps);
    body.insert("guidance_scale", cfg);
    body.insert("out_path", "/tmp/qwedit_out.png");
    bool okSeed = false;
    const qulonglong s = seedText.trimmed().toULongLong(&okSeed);
    if (!seedText.trimmed().isEmpty() && okSeed)
        body.insert("seed", static_cast<qint64>(s));

    const QString jsonStr = QString::fromUtf8(QJsonDocument(body).toJson(QJsonDocument::Compact));
    const QString cmd = QString("curl -s %1/v1/images/generations -H 'Content-Type: application/json' -d '%2'")
                            .arg(m_serverUrl, QString(jsonStr).replace("'", "'\\''"));
    if (auto *cb = QGuiApplication::clipboard())
        cb->setText(cmd);
    emit toastMessage(tr("Copied agent curl command to clipboard"));
}

QString Backend::sampleJsonLayout() const {
    return QString::fromUtf8(
        "{\"summary\":{\"caption\":\"Minimal dark Swiss poster with crisp white typography, "
        "an amber monospace subtitle, and a softly glowing retro CRT monitor centered below.\"},"
        "\"items\":["
        "{\"label\":\"text\",\"caption\":\"Bold geometric sans-serif white headline at top.\","
        "\"text\":\"QWEDIT\",\"bbox\":[-432,-400,-288,400]},"
        "{\"label\":\"text\",\"caption\":\"Monospace glowing amber subtitle below headline.\","
        "\"text\":\"MOSS · 4 GiB VRAM\",\"bbox\":[-256,-384,-176,384]},"
        "{\"label\":\"object\",\"caption\":\"A sleek retro CRT computer monitor with warm amber screen glow on a dark matte desk.\","
        "\"bbox\":[-112,-320,416,320]}"
        "],\"bbox_coord_space\":\"abs_centralized\",\"bbox_format\":\"yxyx\"}");
}

void Backend::clearError() {
    if (!m_errorText.isEmpty()) {
        m_errorText.clear();
        emit errorChanged();
    }
}

void Backend::appendLog(const QString &chunk) {
    m_consoleLog.append(chunk);
    if (m_consoleLog.size() > 32000)
        m_consoleLog = m_consoleLog.right(24000);
    emit consoleChanged();
}

namespace {

inline float f16BitsToFloat(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16;
    const std::uint32_t exp = (std::uint32_t(h) >> 10) & 0x1Fu;
    const std::uint32_t mant = std::uint32_t(h) & 0x03FFu;
    std::uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            std::uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &f, sizeof(out));
    return std::isfinite(out) ? out : 0.f;
}

}  // namespace

void Backend::setAutobranePath(const QString &path) {
    if (path == m_autobranePath)
        return;
    m_autobranePath = path;
    m_userPinnedPack = true;
    emit autobraneChanged();
}

void Backend::refreshAutobranePacks() {
    m_autobranePacks.clear();
    const QDir dir(m_repoRoot + "/results/autobrane");
    if (dir.exists()) {
        const auto entries = dir.entryInfoList(QStringList{"*.bin"}, QDir::Files, QDir::Name);
        for (const auto &fi : entries) {
            const QString fn = fi.fileName();
            if (fn.startsWith("bridge_", Qt::CaseInsensitive))
                continue;  // XBRG cross-species SelfIE bridge, not an XBRN brane pack
            m_autobranePacks.append(fi.absoluteFilePath());
        }
    }
    if (!m_autobranePath.isEmpty() && !QFileInfo::exists(m_autobranePath)) {
        m_autobranePath.clear();
    }
    if (m_autobranePath.isEmpty() && !m_autobranePacks.isEmpty()) {
        selectBestPackForModel(m_modelId);
    }
    emit autobraneChanged();
}

void Backend::selectBestPackForModel(const QString &modelId) {
    if (m_autobranePacks.isEmpty())
        return;
    const bool isSft4 = modelId.contains("sft", Qt::CaseInsensitive) ||
                        modelId.contains("4step", Qt::CaseInsensitive);
    const QString wantPrefix = isSft4 ? QStringLiteral("moss-sft-4step") : QStringLiteral("moss-v12-dmd");
    QString picked;
    // Prefer the 10,000-concept intrinsic visual Autobrane pack for the active model first!
    for (const auto &p : m_autobranePacks) {
        const QString fn = QFileInfo(p).fileName();
        if (fn.startsWith(wantPrefix) && fn.contains("visual-10k-autobrane")) {
            picked = p;
            break;
        }
    }
    if (picked.isEmpty()) {
        for (const auto &p : m_autobranePacks) {
            if (QFileInfo(p).fileName().contains("visual-10k-autobrane")) {
                picked = p;
                break;
            }
        }
    }
    if (picked.isEmpty()) {
        for (const auto &p : m_autobranePacks) {
            const QString fn = QFileInfo(p).fileName();
            if (fn.startsWith(wantPrefix) && fn.contains("visual-autobrane")) {
                picked = p;
                break;
            }
        }
    }
    if (picked.isEmpty()) {
        for (const auto &p : m_autobranePacks) {
            if (QFileInfo(p).fileName().contains("visual-autobrane")) {
                picked = p;
                break;
            }
        }
    }
    if (picked.isEmpty())
        picked = m_autobranePacks.first();
    if (picked != m_autobranePath) {
        m_autobranePath = picked;
        emit autobraneChanged();
    }
}

void Backend::attachAutobraneViewer(QObject *viewerObj) {
    m_abViewerObj = viewerObj;
    if (m_abViewerObj && m_serverOnline) {
        fetchAutobraneRun(/*forceFull=*/true);
    }
}

void Backend::fetchAutobraneRun(bool forceFull) {
    if (!m_serverOnline || m_abFetchInFlight)
        return;
    auto *viewer = qobject_cast<XenobraneFlightItem *>(m_abViewerObj.data());
    if (!viewer)
        return;

    m_abFetchInFlight = true;
    const int sinceStep = forceFull ? 0 : m_abFetchedSteps;
    const bool wantSpatial = forceFull || !m_abFetchedSpatial;
    const QString url = QString("%1/v1/autobrane/last_run?since_step=%2&include_spatial=%3")
                            .arg(m_serverUrl)
                            .arg(sinceStep)
                            .arg(wantSpatial ? 1 : 0);
    QNetworkRequest req{QUrl(url)};
    req.setTransferTimeout(8000);
    auto *reply = m_nam.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, forceFull] {
        m_abFetchInFlight = false;
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;

        auto *viewer = qobject_cast<XenobraneFlightItem *>(m_abViewerObj.data());
        if (!viewer)
            return;

        const QJsonObject obj = QJsonDocument::fromJson(reply->readAll()).object();
        const quint64 runId = obj.value("run_id").toVariant().toULongLong();
        if (runId == 0)
            return;

        const int H = obj.value("hidden_dim").toInt(3072);
        const QJsonArray tapLayers = obj.value("tap_layers").toArray();
        const int nTaps = tapLayers.size();
        if (H <= 0 || nTaps <= 0)
            return;

        if (runId != m_abRunId || forceFull) {
            viewer->clearFlight();
            m_abRunId = runId;
            m_abFetchedSteps = 0;
            m_abFetchedSpatial = false;
        }

        m_autobranePrompt = obj.value("prompt").toString();
        const QString imgPath = obj.value("image_path").toString();
        if (!imgPath.isEmpty())
            m_autobraneImagePath = imgPath;
        m_autobraneSeed = QString::number(obj.value("seed").toVariant().toULongLong());

        const QJsonArray frames = obj.value("frames").toArray();
        for (const auto &fv : frames) {
            const QJsonObject f = fv.toObject();
            const int stepIdx = f.value("step").toInt();
            if (stepIdx < m_abFetchedSteps)
                continue;
            const double sigma = f.value("sigma").toDouble();
            const QByteArray raw = QByteArray::fromBase64(f.value("taps_f16_b64").toString().toLatin1());
            const int needElems = nTaps * H;
            if (raw.size() < static_cast<int>(sizeof(std::uint16_t)) * needElems)
                continue;
            std::vector<float> tapsF32(static_cast<std::size_t>(needElems));
            const auto *src16 = reinterpret_cast<const std::uint16_t *>(raw.constData());
            for (int i = 0; i < needElems; ++i) {
                tapsF32[static_cast<std::size_t>(i)] = f16BitsToFloat(src16[i]);
            }
            const QString label = QString("S%1 σ=%2").arg(stepIdx + 1).arg(sigma, 0, 'f', 2);
            viewer->ingestLiveTap(tapsF32, nTaps, H, stepIdx, label, stepIdx, false, false);
            m_abFetchedSteps = std::max(m_abFetchedSteps, stepIdx + 1);
        }

        const QString spB64 = obj.value("spatial_grid_f16_b64").toString();
        if (!spB64.isEmpty()) {
            const int gh = obj.value("spatial_grid_h").toInt(16);
            const int gw = obj.value("spatial_grid_w").toInt(16);
            const int spLayer = obj.value("spatial_layer").toInt(22);
            const QByteArray raw = QByteArray::fromBase64(spB64.toLatin1());
            const int needElems = gh * gw * H;
            if (gh > 0 && gw > 0 && raw.size() >= static_cast<int>(sizeof(std::uint16_t)) * needElems) {
                std::vector<float> gridF32(static_cast<std::size_t>(needElems));
                const auto *src16 = reinterpret_cast<const std::uint16_t *>(raw.constData());
                for (int i = 0; i < needElems; ++i) {
                    gridF32[static_cast<std::size_t>(i)] = f16BitsToFloat(src16[i]);
                }
                viewer->setSpatialGrid(gridF32, gh, gw, H, spLayer);
                m_abFetchedSpatial = true;
            }
        }
        emit autobraneChanged();
    });
}

void Backend::pollHealth() {
    if (m_healthInFlight)
        return;
    m_healthInFlight = true;
    QNetworkRequest req(QUrl(m_serverUrl + "/health"));
    req.setTransferTimeout(1500);
    auto *reply = m_nam.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_healthInFlight = false;
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            if (m_serverOnline) {
                m_serverOnline = false;
                m_modelLoaded = false;
                m_vramEngineMib = 0.0;
                emit statusChanged();
            }
            return;
        }
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        m_serverOnline = true;
        m_modelLoaded = obj.value("loaded").toBool();
        const bool srvBusy = obj.value("busy").toBool();
        m_busy = srvBusy || m_busy;
        m_modelId = obj.value("model_id").toString();
        m_modelFamily = obj.value("model_family").toString();
        m_quantMode = obj.value("quant_mode").toString();

        // Faster 250 ms polling during generation so live denoising steps animate smoothly!
        const int wantMs = m_busy ? 250 : 800;
        if (m_pollTimer.isActive() && m_pollTimer.interval() != wantMs) {
            m_pollTimer.setInterval(wantMs);
        }

        if (!m_userPinnedPack && !m_modelId.isEmpty() && m_modelId != m_lastPackModelId) {
            m_lastPackModelId = m_modelId;
            selectBestPackForModel(m_modelId);
        }

        const auto gpu = obj.value("gpu").toObject();
        m_gpuName = gpu.value("name").toString(m_gpuName);
        m_vramTotalMib = gpu.value("total_mib").toDouble(m_vramTotalMib);
        m_vramUsedMib = gpu.value("used_mib").toDouble(0.0);
        m_vramEngineMib = gpu.value("engine_mib").toDouble(0.0);

        const auto devsArr = obj.value("devices").toArray();
        if (!devsArr.isEmpty()) {
            QVector<int> ids;
            QStringList labels;
            for (const auto &dv : devsArr) {
                const auto d = dv.toObject();
                const int dIdx = d.value("index").toInt(0);
                QString dName = d.value("name").toString(QString("GPU %1").arg(dIdx));
                dName.remove(QStringLiteral("NVIDIA GeForce "));
                dName.remove(QStringLiteral("NVIDIA "));
                const double totMib = d.value("total_mib").toDouble(0.0);
                const QString lbl = totMib > 0.0
                                        ? QString("GPU %1 · %2 (%3 GiB)")
                                              .arg(dIdx)
                                              .arg(dName)
                                              .arg(totMib / 1024.0, 0, 'f', 0)
                                        : QString("GPU %1 · %2").arg(dIdx).arg(dName);
                ids.push_back(dIdx);
                labels.push_back(lbl);
            }
            bool changed = (ids != m_availableDeviceIds || labels != m_availableDeviceLabels);
            m_availableDeviceIds = ids;
            m_availableDeviceLabels = labels;
            if (!m_deviceSwitchInFlight && gpu.contains("index")) {
                const int activeId = gpu.value("index").toInt(0);
                const int pos = m_availableDeviceIds.indexOf(activeId);
                if (pos >= 0 && pos != m_selectedDeviceIndex) {
                    m_selectedDeviceIndex = pos;
                    changed = true;
                }
            }
            if (changed)
                emit devicesChanged();
        }

        const auto prog = obj.value("progress").toObject();
        m_progressStage = prog.value("stage").toString();
        m_progressStep = prog.value("step").toInt();
        m_progressTotal = prog.value("total_steps").toInt();
        m_progressMessage = prog.value("message").toString();

        // Sync live Autobrane telemetry from /health summary
        const auto ab = obj.value("autobrane").toObject();
        const int lockCount = ab.value("lock_count").toInt(0);
        if (lockCount != m_autobraneLockCount) {
            m_autobraneLockCount = lockCount;
            emit autobraneChanged();
        }
        const quint64 runId = ab.value("run_id").toVariant().toULongLong();
        const int stepCount = ab.value("step_count").toInt(0);
        const bool hasSpatial = ab.value("has_spatial_grid").toBool(false);
        if (runId > 0 && m_abViewerObj) {
            if (runId != m_abRunId) {
                fetchAutobraneRun(/*forceFull=*/true);
            } else if (stepCount > m_abFetchedSteps || (hasSpatial && !m_abFetchedSpatial)) {
                fetchAutobraneRun(/*forceFull=*/false);
            }
        }
        emit statusChanged();
    });
}
