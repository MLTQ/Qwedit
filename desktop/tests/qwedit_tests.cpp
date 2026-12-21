#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QtTest>

#include "backend.h"
#include "theme.h"
#include "translator.h"
#include "xenobrane_flight.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

class FakeFilePicker : public FilePicker {
    Q_OBJECT
public:
    QString lastSuggested;
    void savePng(const QString &, const QString &suggestedName) override {
        lastSuggested = suggestedName;
    }
};

class QweditTests : public QObject {
    Q_OBJECT

private slots:
    void themeFallsBack() {
        QTemporaryDir dir;
        Theme theme(dir.path());
        QCOMPARE(theme.accent(), QString("#FFD60A"));
        QCOMPARE(theme.accentForeground(), QString("black"));
    }

    void themeReadsAccent() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath("theme");
        write(dir.path() + "/theme/colors.toml", "accent = \"#112233\"\n");

        Theme theme(dir.path());
        QCOMPARE(theme.accent(), QString("#112233"));
        QCOMPARE(theme.accentForeground(), QString("white"));
    }

    void themeFollowsHyprlandRounding() {
        QTemporaryDir dir;
        const QString response = dir.filePath("response.json");
        const QString command = dir.filePath("hyprctl");
        write(command, "#!/bin/sh\ncat '" + response.toUtf8() + "'\n");
        QVERIFY(QFile::setPermissions(command, QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner));
        write(response, "{\"int\":0}");

        Theme theme(dir.path(), nullptr, command);
        QCOMPARE(theme.radius(), 0);
        write(response, "{\"int\":8}");
        QTRY_COMPARE(theme.radius(), 8);
    }

    void translatorFollowsLanguageAndPlurals() {
        QTemporaryDir dir;
        write(dir.path() + "/language", "da\n");
        write(dir.path() + "/en.json", R"({"%n steps": {"one": "%n step", "other": "%n steps"}})");
        write(dir.path() + "/da.json", R"({"Generate": "Generer", "%n steps": {"one": "%n trin", "other": "%n trin"}})");

        Translator translator(dir.path() + "/language", dir.path());
        QCOMPARE(translator.language(), QString("da"));
        QCOMPARE(translator.translate("Main", "Generate"), QString("Generer"));
        QCOMPARE(translator.translate("Main", "%n steps", nullptr, 4), QString("%n trin"));
        QVERIFY(translator.translate("Main", "UnknownKey").isNull());
    }

    void backendDiscoversPackedModelsAndAtomicCopy() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath("models/moss-sft-4step-q6");
        write(dir.path() + "/models/moss-sft-4step-q6/manifest.json", "{\"model_family\":\"moss_image\"}");
        QDir(dir.path()).mkpath("models/ignored-raw");

        FakeFilePicker picker;
        Backend backend(&picker, dir.path(), /*enablePolling=*/false);
        QCOMPARE(backend.availableModels(), QStringList{"moss-sft-4step-q6"});

        const QString src = dir.filePath("src.png");
        const QString dst = dir.filePath("dst.png");
        write(src, "PNGDATA");
        QString err;
        QVERIFY(Backend::copyFileAtomically(src, dst, &err));
        QFile f(dst);
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(f.readAll(), QByteArray("PNGDATA"));
    }

    void autobranePackLoadsAndSpatialProbeSeparatesRegions() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath("results/autobrane");
        const QString packPath = dir.path() + "/results/autobrane/moss-v12-dmd-visual-autobrane.bin";

        // Build a minimal valid XBRN v1 pack (C=16, K=64, nTaps=8, H=64) with identity W_pk
        const std::uint32_t C = 16, K = 64, nTaps = 8, H = 64, flags = 1;
        const std::int32_t tapBlocks[8] = {3, 9, 15, 21, 22, 27, 33, 39};
        std::vector<float> probeCos(nTaps, 0.92f);
        std::vector<float> lon(C), lat(C), canopy(C, 0.5f);
        std::vector<float> uXeno(C * K, 0.0f);
        QJsonArray cArr;
        for (std::uint32_t i = 0; i < C; ++i) {
            lon[i] = -0.9f + 1.8f * float(i) / float(C - 1);
            lat[i] = (i % 2 == 0) ? 0.3f : -0.3f;
            uXeno[i * K + i] = 1.0f;  // Concept i sits cleanly along basis axis i
            QJsonObject co;
            co["n"] = QString("VisualConcept_%1").arg(i);
            co["fn"] = QString("VisualConcept_%1").arg(i);
            co["d"] = (i < 8) ? "Wildlife" : "Architecture";
            co["x"] = 0;
            cArr.push_back(co);
        }
        QJsonObject meta;
        meta["fam_tag"] = "MOSS-v12-DMD Visual Autobrane Test";
        meta["mode"] = "Unit test";
        meta["tap_labels"] = QJsonArray{"L3/42", "L9/42", "L15/42", "L21/42", "L22/42", "L27/42", "L33/42", "L39/42"};
        meta["domains"] = QJsonArray{
            QJsonObject{{"n", "Wildlife"}, {"c", "#38bdf8"}, {"lon", -0.5}, {"lat", 0.2}},
            QJsonObject{{"n", "Architecture"}, {"c", "#a78bfa"}, {"lon", 0.5}, {"lat", -0.2}},
        };
        meta["concepts"] = cArr;
        const QByteArray metaBytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);

        std::vector<float> muX(nTaps * H, 0.0f);
        std::vector<float> wPk(nTaps * H * K, 0.0f);
        for (std::uint32_t d = 0; d < nTaps; ++d) {
            for (std::uint32_t k = 0; k < K; ++k) {
                wPk[(d * H + k) * K + k] = 1.0f;
            }
        }
        std::vector<float> muT(nTaps * K, 0.0f);

        QFile pf(packPath);
        QVERIFY(pf.open(QIODevice::WriteOnly));
        pf.write("XBRN", 4);
        const std::uint32_t hdr[7] = {1u, C, K, nTaps, H, flags, std::uint32_t(metaBytes.size())};
        pf.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        pf.write(reinterpret_cast<const char *>(tapBlocks), sizeof(tapBlocks));
        pf.write(reinterpret_cast<const char *>(probeCos.data()), probeCos.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(lon.data()), lon.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(lat.data()), lat.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(canopy.data()), canopy.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(uXeno.data()), uXeno.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(muX.data()), muX.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(wPk.data()), wPk.size() * sizeof(float));
        pf.write(reinterpret_cast<const char *>(muT.data()), muT.size() * sizeof(float));
        pf.write(metaBytes);
        pf.close();

        // Verify Backend discovers the pack automatically
        FakeFilePicker picker;
        Backend backend(&picker, dir.path(), /*enablePolling=*/false);
        QCOMPARE(backend.autobranePacks().size(), 1);
        QCOMPARE(backend.autobranePath(), packPath);

        // Load pack into XenobraneFlightItem & test live tap + spatial region separation
        XenobraneFlightItem viewer;
        viewer.setPackPath(packPath);
        QVERIFY(viewer.loaded());
        QCOMPARE(viewer.numTaps(), 8);
        QCOMPARE(viewer.conceptCount(), 16);
        QCOMPARE(qRound(viewer.depthT()), 4);  // Defaults straight to L22/42 (index 4)!

        // Build 4x4 spatial grid: left half = concept 2, right half = concept 11
        std::vector<float> grid(4 * 4 * H, 0.0f);
        for (int gy = 0; gy < 4; ++gy) {
            for (int gx = 0; gx < 4; ++gx) {
                const int target = (gx < 2) ? 2 : 11;
                grid[(gy * 4 + gx) * H + target] = 1.0f;
            }
        }
        viewer.setSpatialGrid(grid, 4, 4, H, 22);
        QVERIFY(viewer.hasSpatialGrid());

        viewer.probeSpatialBox(0.0, 0.0, 0.45, 1.0);
        QVERIFY(viewer.spatialProbeActive());
        QVERIFY(!viewer.topConcepts().isEmpty());
        QCOMPARE(viewer.topConcepts().first().toMap().value("id").toInt(), 2);

        viewer.probeSpatialBox(0.55, 0.0, 1.0, 1.0);
        QCOMPARE(viewer.topConcepts().first().toMap().value("id").toInt(), 11);

        viewer.clearSpatialProbe();
        QVERIFY(!viewer.spatialProbeActive());
    }

    void terrainDetailSliderSharpensPeaksAndXbrgBridgeProjects() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath("results/autobrane");
        const QString pack1k = dir.path() + "/results/autobrane/moss-v12-dmd-visual-autobrane.bin";
        const QString pack10k = dir.path() + "/results/autobrane/moss-v12-dmd-visual-10k-autobrane.bin";
        const QString bridgePath = dir.path() + "/results/autobrane/bridge_moss_to_lechaton.bin";

        // Build minimal XBRN v1 packs (C=32) to verify both 10k preference and Detail peak sharpness
        const std::uint32_t C = 32, K = 64, nTaps = 8, H = 64, flags = 1;
        const std::int32_t tapBlocks[8] = {3, 9, 15, 21, 22, 27, 33, 39};
        std::vector<float> probeCos(nTaps, 0.94f);
        std::vector<float> lon(C), lat(C), canopy(C, 0.25f);
        std::vector<float> uXeno(C * K, 0.0f);
        QJsonArray cArr;
        for (std::uint32_t i = 0; i < C; ++i) {
            lon[i] = -0.9f + 1.8f * float(i) / float(C - 1);
            lat[i] = -0.5f + float(i % 5) * 0.25f;
            uXeno[i * K + (i % K)] = 1.0f;
            cArr.push_back(QJsonObject{{"n", QString("C%1").arg(i)}, {"fn", QString("C%1").arg(i)}, {"d", "Art"}, {"x", 0}});
        }
        QJsonObject meta{
            {"fam_tag", "Test 10K"},
            {"mode", "Unit"},
            {"tap_labels", QJsonArray{"L3/42", "L9/42", "L15/42", "L21/42", "L22/42", "L27/42", "L33/42", "L39/42"}},
            {"domains", QJsonArray{QJsonObject{{"n", "Art"}, {"c", "#e879f9"}, {"lon", 0.0}, {"lat", 0.0}}}},
            {"concepts", cArr},
        };
        const QByteArray metaBytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);
        std::vector<float> muX(nTaps * H, 0.0f), wPk(nTaps * H * K, 0.0f), muT(nTaps * K, 0.0f);
        for (std::uint32_t d = 0; d < nTaps; ++d)
            for (std::uint32_t k = 0; k < K; ++k)
                wPk[(d * H + k) * K + k] = 1.0f;

        auto writePack = [&](const QString &dst) {
            QFile pf(dst);
            QVERIFY(pf.open(QIODevice::WriteOnly));
            pf.write("XBRN", 4);
            const std::uint32_t hdr[7] = {1u, C, K, nTaps, H, flags, std::uint32_t(metaBytes.size())};
            pf.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            pf.write(reinterpret_cast<const char *>(tapBlocks), sizeof(tapBlocks));
            pf.write(reinterpret_cast<const char *>(probeCos.data()), probeCos.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(lon.data()), lon.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(lat.data()), lat.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(canopy.data()), canopy.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(uXeno.data()), uXeno.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(muX.data()), muX.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(wPk.data()), wPk.size() * sizeof(float));
            pf.write(reinterpret_cast<const char *>(muT.data()), muT.size() * sizeof(float));
            pf.write(metaBytes);
            pf.close();
        };
        writePack(pack1k);
        writePack(pack10k);

        // Write synthetic XBRG v1 bridge: srcDim=64, dstDim=32, rank=16, mapping axis 0 -> axis 3
        const std::uint32_t srcDim = 64, dstDim = 32, rank = 16, injBlk = 8, srcLay = 22;
        std::vector<float> bMuSrc(srcDim, 0.0f), bU(srcDim * rank, 0.0f), bV(rank * dstDim, 0.0f), bMuDst(dstDim, 0.0f);
        bU[0 * rank + 0] = 1.0f;
        bV[0 * dstDim + 3] = 2.0f;
        bMuDst[5] = 0.0f;
        const QByteArray bMeta = QJsonDocument(QJsonObject{
            {"id", "lechaton"},
            {"name", "LeChatonFat Test"},
            {"short_name", "LeChaton :8007"},
            {"url", "http://127.0.0.1:8007/v1/xenobrane/decode_peak"},
            {"inject_block", 8},
        }).toJson(QJsonDocument::Compact);
        {
            QFile bf(bridgePath);
            QVERIFY(bf.open(QIODevice::WriteOnly));
            bf.write("XBRG", 4);
            const std::uint32_t bhdr[7] = {1u, srcDim, dstDim, rank, injBlk, srcLay, std::uint32_t(bMeta.size())};
            bf.write(reinterpret_cast<const char *>(bhdr), sizeof(bhdr));
            bf.write(reinterpret_cast<const char *>(bMuSrc.data()), bMuSrc.size() * sizeof(float));
            bf.write(reinterpret_cast<const char *>(bU.data()), bU.size() * sizeof(float));
            bf.write(reinterpret_cast<const char *>(bV.data()), bV.size() * sizeof(float));
            bf.write(reinterpret_cast<const char *>(bMuDst.data()), bMuDst.size() * sizeof(float));
            bf.write(bMeta);
            bf.close();
        }

        // Backend must ignore bridge_*.bin and prefer visual-10k-autobrane.bin over 1k!
        FakeFilePicker picker;
        Backend backend(&picker, dir.path(), /*enablePolling=*/false);
        QCOMPARE(backend.autobranePacks().size(), 2);
        QCOMPARE(backend.autobranePath(), pack10k);

        // Load into XenobraneFlightItem -> auto-discovers XBRG bridge + verify projection + Detail contrast!
        XenobraneFlightItem viewer;
        viewer.setPackPath(pack10k);
        QVERIFY(viewer.loaded());
        QCOMPARE(viewer.availableTextSelfieBridges(), QStringList{"LeChaton :8007"});

        std::vector<float> hSrc(srcDim, 0.0f);
        hSrc[0] = 1.0f;
        const auto hDst = viewer.projectThroughActiveBridge(hSrc);
        QCOMPARE(int(hDst.size()), int(dstDim));
        QVERIFY(std::abs(hDst[3] - 1.0f) < 1e-5f);

        // Ingest live tap activating concept 5 -> compare terrainDetail 0.0 vs 1.0 peak-to-mean sharpness!
        std::vector<float> taps(nTaps * H, 0.0f);
        for (std::uint32_t d = 0; d < nTaps; ++d) taps[d * H + 5] = 1.0f;
        viewer.ingestLiveTap(taps, int(nTaps), int(H), 0, "S1", 0, false, false);

        viewer.setTerrainDetail(0.0);
        const double smoothContrast = viewer.activeTerrainPeakContrast();
        viewer.setTerrainDetail(1.0);
        const double sharpContrast = viewer.activeTerrainPeakContrast();
        QVERIFY2(sharpContrast > smoothContrast * 2.0,
                 qPrintable(QString("Expected sharp contrast (%1) > 2x smooth (%2)").arg(sharpContrast).arg(smoothContrast)));
    }

    void gpuDeviceListParsesNvidiaSmiCsv() {
        QVector<int> ids;
        const QString csv = QStringLiteral("0, NVIDIA GeForce GPU A, 8192\n1, NVIDIA GeForce GPU B, 24564\n");
        const QStringList labels = Backend::parseNvidiaSmiCsv(csv, &ids);
        QCOMPARE(ids, (QVector<int>{0, 1}));
        QCOMPARE(labels.size(), 2);
        QVERIFY(labels[0].contains("GPU 0") && labels[0].contains("8 GiB"));
        QVERIFY(labels[1].contains("GPU 1") && labels[1].contains("24 GiB"));
    }

private:
    static void write(const QString &path, const QByteArray &contents) {
        QFile file(path);
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write(contents);
    }
};

QTEST_MAIN(QweditTests)
#include "qwedit_tests.moc"
