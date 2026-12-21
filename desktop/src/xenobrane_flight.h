#pragma once

#include <QColor>
#include <QElapsedTimer>
#include <QHash>
#include <QImage>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVector>

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#ifndef DIRECT_XENOBRANE_SOURCE
#include "tap_scope.h"
#endif

// Native 60 FPS C++20 3D Xenobrane Cortical Brane Stack & Live Activation Flight Monitor.
// Model-agnostic, arbitrary-depth (numTaps in [1..64]) XBRN v1 renderer scaling effortlessly
// from C = 1,000 to C = 10,000+ Full Human Knowledge concepts via sparse Gaussian kernel splatting:
//   - Full-Model Cortical Stack: renders luminous orchid (lower) & lavender (higher) wireframes across
//     the full model depth with clickable rim layer tags and smooth mouse-wheel layer scrolling
//   - Exact Per-Pixel 3D Surface Pick Buffer: hover over ANY spike on the active 3D brane to
//     focus that exact mountain peak and see the concept(s) driving it (no scattered point clutter)
//   - Dual-Mode Localized Patchscopes / SelfIE Peak Decoding: instant 0 ms 10K atlas on quiet terrain,
//     full H-dim SelfIE decoding on primary peaks (with cross-layer Plato's Key bridging on late layers),
//     and W_PK^+ lifted localized decoding on secondary sub-peaks
//   - Smooth Flat Brane <-> 3D Planet Concentric Cortical Shells morph + Side Stack preset
//   - Live Concept Search, Click-to-Pin ★ Beacon, & Top-10 Live Neuralese Mind Reader
class XenobraneFlightItem : public QQuickPaintedItem {
    Q_OBJECT
#ifndef DIRECT_XENOBRANE_SOURCE
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
#endif
    Q_PROPERTY(QString packPath READ packPath WRITE setPackPath NOTIFY packPathChanged)
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiBaseUrlChanged)
    Q_PROPERTY(QString decodeEndpoint READ decodeEndpoint WRITE setDecodeEndpoint NOTIFY decodeEndpointChanged)
    Q_PROPERTY(bool selfIeEnabled READ selfIeEnabled WRITE setSelfIeEnabled NOTIFY viewChanged)
    Q_PROPERTY(bool generationBusy READ generationBusy WRITE setGenerationBusy NOTIFY viewChanged)
    Q_PROPERTY(bool peakDecodeBusy READ peakDecodeBusy NOTIFY hoverChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)

    Q_PROPERTY(bool loaded READ loaded NOTIFY packChanged)
    Q_PROPERTY(bool isLiveFit READ isLiveFit NOTIFY packChanged)
    Q_PROPERTY(int conceptCount READ conceptCount NOTIFY packChanged)
    Q_PROPERTY(int numTaps READ numTaps NOTIFY packChanged)
    Q_PROPERTY(QStringList tapLabels READ tapLabels NOTIFY packChanged)
    Q_PROPERTY(QString famTag READ famTag NOTIFY packChanged)
    Q_PROPERTY(QString modeText READ modeText NOTIFY packChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY packChanged)
    Q_PROPERTY(QString probeCosSummary READ probeCosSummary NOTIFY packChanged)

    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY viewChanged)
    Q_PROPERTY(double depthT READ depthT WRITE setDepthT NOTIFY flightChanged)
    Q_PROPERTY(double emaBeta READ emaBeta WRITE setEmaBeta NOTIFY viewChanged)
    Q_PROPERTY(double fmriSharpness READ fmriSharpness WRITE setFmriSharpness NOTIFY viewChanged)
    Q_PROPERTY(double terrainDetail READ terrainDetail WRITE setTerrainDetail NOTIFY viewChanged)
    Q_PROPERTY(double flightSpeed READ flightSpeed WRITE setFlightSpeed NOTIFY viewChanged)
    Q_PROPERTY(double wireBoldness READ wireBoldness WRITE setWireBoldness NOTIFY viewChanged)
    Q_PROPERTY(bool showRibbon READ showRibbon WRITE setShowRibbon NOTIFY viewChanged)
    Q_PROPERTY(bool showOrbit READ showOrbit WRITE setShowOrbit NOTIFY viewChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY viewChanged)
    Q_PROPERTY(bool showAdjGhosts READ showAdjGhosts WRITE setShowAdjGhosts NOTIFY viewChanged)
    Q_PROPERTY(bool fullStack READ fullStack WRITE setFullStack NOTIFY viewChanged)
    Q_PROPERTY(double stackGap READ stackGap WRITE setStackGap NOTIFY viewChanged)
    Q_PROPERTY(bool showDomainLabels READ showDomainLabels WRITE setShowDomainLabels NOTIFY viewChanged)
    Q_PROPERTY(bool showPeakPins READ showPeakPins WRITE setShowPeakPins NOTIFY viewChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool liveFollow READ liveFollow WRITE setLiveFollow NOTIFY flightChanged)
    Q_PROPERTY(bool loopPlayback READ loopPlayback WRITE setLoopPlayback NOTIFY viewChanged)

    Q_PROPERTY(bool playingFlight READ playingFlight NOTIFY flightChanged)
    Q_PROPERTY(bool playingOrbit READ playingOrbit NOTIFY flightChanged)
    Q_PROPERTY(bool sweepingLayers READ sweepingLayers NOTIFY flightChanged)
    Q_PROPERTY(double playT READ playT WRITE setPlayT NOTIFY flightChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY flightChanged)
    Q_PROPERTY(QString hudTitle READ hudTitle NOTIFY flightChanged)
    Q_PROPERTY(QString stepLabel READ stepLabel NOTIFY flightChanged)
    Q_PROPERTY(QVariantList topConcepts READ topConcepts NOTIFY flightChanged)
    Q_PROPERTY(QVariantList flightTokens READ flightTokens NOTIFY flightTokensChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)
    Q_PROPERTY(QVariantList hoverConcepts READ hoverConcepts NOTIFY hoverChanged)
    Q_PROPERTY(int hoveredConceptId READ hoveredConceptId WRITE setHoveredConceptId NOTIFY hoverChanged)

    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchChanged)
    Q_PROPERTY(QVariantList searchResults READ searchResults NOTIFY searchChanged)
    Q_PROPERTY(int pinnedConceptId READ pinnedConceptId WRITE setPinnedConceptId NOTIFY viewChanged)

    // Interactive Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch-Steer
    Q_PROPERTY(QVariantList extractedMatches READ extractedMatches NOTIFY sculptChanged)
    Q_PROPERTY(QVariantList sculptPins READ sculptPins NOTIFY sculptPinsChanged)
    Q_PROPERTY(int lockedPinCount READ lockedPinCount NOTIFY sculptChanged)
    Q_PROPERTY(QString sculptMode READ sculptMode WRITE setSculptMode NOTIFY sculptChanged)
    Q_PROPERTY(bool extractBusy READ extractBusy NOTIFY sculptChanged)
    Q_PROPERTY(bool branchBusy READ branchBusy NOTIFY sculptChanged)
    Q_PROPERTY(bool hasGhostFork READ hasGhostFork NOTIFY sculptChanged)
    Q_PROPERTY(QString sculptStatus READ sculptStatus NOTIFY sculptChanged)

    // MOSS-Image Autobrane exclusives: Spatial Region Probing + Dual SelfIE (Hover Visual + Cross-Species Text)
    Q_PROPERTY(bool hasSpatialGrid READ hasSpatialGrid NOTIFY spatialChanged)
    Q_PROPERTY(bool spatialProbeActive READ spatialProbeActive NOTIFY spatialChanged)
    Q_PROPERTY(QString spatialProbeLabel READ spatialProbeLabel NOTIFY spatialChanged)
    Q_PROPERTY(bool spatialSculptScoped READ spatialSculptScoped WRITE setSpatialSculptScoped NOTIFY spatialChanged)
    Q_PROPERTY(bool visualSelfieBusy READ visualSelfieBusy NOTIFY visualSelfieChanged)
    Q_PROPERTY(QString visualSelfiePath READ visualSelfiePath NOTIFY visualSelfieChanged)
    Q_PROPERTY(QString visualSelfieLabel READ visualSelfieLabel NOTIFY visualSelfieChanged)
    Q_PROPERTY(bool visualSelfieHoverEnabled READ visualSelfieHoverEnabled WRITE setVisualSelfieHoverEnabled NOTIFY viewChanged)
    Q_PROPERTY(bool textSelfieEnabled READ textSelfieEnabled WRITE setTextSelfieEnabled NOTIFY viewChanged)
    Q_PROPERTY(QStringList availableTextSelfieBridges READ availableTextSelfieBridges NOTIFY bridgesChanged)
    Q_PROPERTY(int selectedBridgeIndex READ selectedBridgeIndex WRITE setSelectedBridgeIndex NOTIFY bridgesChanged)
    Q_PROPERTY(QString activeTextSelfieBridgeName READ activeTextSelfieBridgeName NOTIFY bridgesChanged)

public:
    static constexpr int kMaxTaps = 64;

    explicit XenobraneFlightItem(QQuickItem *parent = nullptr);
    ~XenobraneFlightItem() override;

    void paint(QPainter *painter) override;

#ifndef DIRECT_XENOBRANE_SOURCE
    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);
#endif

    QString packPath() const { return m_packPath; }
    void setPackPath(const QString &path);

    QString apiBaseUrl() const { return m_apiBaseUrl; }
    void setApiBaseUrl(const QString &url);

    QString decodeEndpoint() const { return m_decodeEndpoint; }
    void setDecodeEndpoint(const QString &url);

    bool selfIeEnabled() const { return m_selfIeEnabled; }
    void setSelfIeEnabled(bool v);

    bool generationBusy() const { return m_generationBusy; }
    void setGenerationBusy(bool v);

    bool peakDecodeBusy() const { return m_peakReply != nullptr; }

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    bool loaded() const { return m_pack != nullptr; }
    bool isLiveFit() const;
    int conceptCount() const;
    int numTaps() const;
    QStringList tapLabels() const;
    QString famTag() const;
    QString modeText() const;
    QString statusText() const { return m_statusText; }
    QString probeCosSummary() const;

    bool wrapGlobe() const { return m_wrapTarget > 0.5; }
    void setWrapGlobe(bool v);

    double depthT() const { return m_depthT; }
    void setDepthT(double v);

    double emaBeta() const { return m_emaBeta; }
    void setEmaBeta(double v);

    double fmriSharpness() const { return m_fmriSharpness; }
    void setFmriSharpness(double v);

    double terrainDetail() const { return m_terrainDetail; }
    void setTerrainDetail(double v);

    double flightSpeed() const { return m_flightSpeed; }
    void setFlightSpeed(double v);

    double wireBoldness() const { return m_wireBoldness; }
    void setWireBoldness(double v);

    bool showRibbon() const { return m_showRibbon; }
    void setShowRibbon(bool v);

    bool showOrbit() const { return m_showOrbit; }
    void setShowOrbit(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool showAdjGhosts() const { return m_showAdjGhosts; }
    void setShowAdjGhosts(bool v);

    bool fullStack() const { return m_fullStack; }
    void setFullStack(bool v);

    double stackGap() const { return m_stackGap; }
    void setStackGap(double v);

    bool showDomainLabels() const { return m_showDomainLabels; }
    void setShowDomainLabels(bool v);

    bool showPeakPins() const { return m_showPeakPins; }
    void setShowPeakPins(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool liveFollow() const { return m_liveFollow; }
    void setLiveFollow(bool v);

    bool loopPlayback() const { return m_loopPlayback; }
    void setLoopPlayback(bool v);

    bool playingFlight() const { return m_playingFlight; }
    bool playingOrbit() const { return m_playingOrbit; }
    bool sweepingLayers() const { return m_sweepingLayers; }
    double playT() const { return m_playT; }
    void setPlayT(double v);

    int tokenCount() const { return static_cast<int>(m_steps.size()); }
    QString hudTitle() const { return m_hudTitle; }
    QString stepLabel() const { return m_stepLabel; }
    QVariantList topConcepts() const { return m_topConcepts; }
    QVariantList flightTokens() const { return m_flightTokens; }
    QString hoverText() const { return m_hoverText; }
    QVariantList hoverConcepts() const { return m_hoverConcepts; }
    int hoveredConceptId() const {
        if (m_sidebarHoverId >= 0) return m_sidebarHoverId;
        return m_hoverFocus.active ? m_hoverFocus.primaryId : -1;
    }
    void setHoveredConceptId(int conceptId);

    QString searchQuery() const { return m_searchQuery; }
    void setSearchQuery(const QString &q);
    QVariantList searchResults() const { return m_searchResults; }
    int pinnedConceptId() const { return m_pinnedConceptId; }
    void setPinnedConceptId(int id);

    QVariantList extractedMatches() const { return m_extractedMatches; }
    QVariantList sculptPins() const;
    int lockedPinCount() const;
    QString sculptMode() const { return m_sculptMode; }
    void setSculptMode(const QString &mode);
    bool extractBusy() const { return m_extractReply != nullptr; }
    bool branchBusy() const { return m_branchReply != nullptr; }
    bool hasGhostFork() const { return !m_ghostRibbon.empty() && m_branchStepIdx >= 0; }
    QString sculptStatus() const { return m_sculptStatus; }

    Q_INVOKABLE void reloadPack();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void togglePlayFlight();
    Q_INVOKABLE void togglePlayOrbit();
    Q_INVOKABLE void toggleSweepLayers();
    Q_INVOKABLE void scrollLayer(double deltaSteps);
    Q_INVOKABLE void jumpToToken(int idx);
    Q_INVOKABLE void clearFlight();
    Q_INVOKABLE void clearSearch();

    // Concept Sculpting, Global Excitation/Ablation Locking & Counterfactual Branching
    Q_INVOKABLE void extractConceptQuery(const QString &queryText);
    Q_INVOKABLE void addSculptPinFromConcept(int conceptId, double initialStrength = 1.0);
    Q_INVOKABLE void addSculptPinFromExtracted(double initialStrength = 1.0);
    Q_INVOKABLE void setSculptPinStrength(const QString &pinId, double strength, bool commitLock = true);
    Q_INVOKABLE void toggleSculptPinLock(const QString &pinId);
    Q_INVOKABLE void removeSculptPin(const QString &pinId);
    Q_INVOKABLE void clearSculptPins();
    Q_INVOKABLE void clearGhostFork();
    Q_INVOKABLE void runBranchFromCurrentToken();

    // MOSS-Image Spatial Region Probing & Visual SelfIE ("Render Peak")
    bool hasSpatialGrid() const { return !m_spatialGrid.empty() && m_spatialGridH > 0 && m_spatialGridW > 0; }
    bool spatialProbeActive() const { return m_spatialProbeActive; }
    QString spatialProbeLabel() const { return m_spatialProbeLabel; }
    bool spatialSculptScoped() const { return m_spatialSculptScoped; }
    void setSpatialSculptScoped(bool v);
    bool visualSelfieBusy() const { return m_visualSelfieReply != nullptr; }
    QString visualSelfiePath() const { return m_visualSelfiePath; }
    QString visualSelfieLabel() const { return m_visualSelfieLabel; }
    bool visualSelfieHoverEnabled() const { return m_visualSelfieHoverEnabled; }
    void setVisualSelfieHoverEnabled(bool v);
    bool textSelfieEnabled() const { return m_textSelfieEnabled; }
    void setTextSelfieEnabled(bool v);
    QStringList availableTextSelfieBridges() const;
    int selectedBridgeIndex() const { return m_selectedBridgeIdx; }
    void setSelectedBridgeIndex(int idx);
    QString activeTextSelfieBridgeName() const;

    void setSpatialGrid(const std::vector<float> &gridNxH, int gridH, int gridW, int hiddenDim, int layerIdx);
    Q_INVOKABLE void probeSpatialPoint(double nx, double ny, double radius = 0.14);
    Q_INVOKABLE void probeSpatialBox(double x0, double y0, double x1, double y1);
    Q_INVOKABLE void clearSpatialProbe();
    Q_INVOKABLE void renderVisualSelfieConcept(int conceptId);
    Q_INVOKABLE void renderVisualSelfieActivePeak();
    Q_INVOKABLE void clearVisualSelfie();
    Q_INVOKABLE void scanTextSelfieBridges(const QString &dirPath = {});
    bool loadTextSelfieBridgeFile(const QString &path);
    std::vector<float> projectThroughActiveBridge(const std::vector<float> &hSrcUnit) const;
    double activeTerrainPeakContrast() const;  // Test helper: peak-to-median contrast of m_curZAct

    // Testable surface hover helper: resolves exact active-brane spike concept at pixel (x, y)
    Q_INVOKABLE void inspectSurfaceAt(double x, double y);

    // Direct ingestion slot for arbitrary-depth taps [numTaps * hiddenDim] FP32
    void ingestLiveTap(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                       int tokenId, const QString &tokText, int pos,
                       bool inThinking, bool isPrefill);

signals:
#ifndef DIRECT_XENOBRANE_SOURCE
    void sourceChanged();
#endif
    void packPathChanged();
    void apiBaseUrlChanged();
    void decodeEndpointChanged();
    void accentColorChanged();
    void packChanged();
    void viewChanged();
    void flightChanged();
    void flightTokensChanged();
    void hoverChanged();
    void searchChanged();
    void sculptChanged();
    void sculptPinsChanged();
    void sculptPinStrengthChanged(const QString &pinId, double strength);
    void spatialChanged();
    void visualSelfieChanged();
    void bridgesChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    static constexpr int kCoarseLon = 64;
    static constexpr int kCoarseLat = 32;
    static constexpr int kCoarseGrid = kCoarseLon * kCoarseLat;
    static constexpr int kNLon = 120;
    static constexpr int kNLat = 60;
    static constexpr int kNGrid = kNLon * kNLat;
    static constexpr int kMaxSteps = 512;
    static constexpr float kSelfIeSpikeThreshold = 0.28f;

    struct ConceptMeta {
        QString name;
        QString fullName;
        QString domain;
        QString searchKey;
        int domainIdx = 0;
        bool isXeno = false;
    };

    struct DomainMeta {
        QString name;
        QString shortName;
        QColor color;
        float lon = 0.f;
        float lat = 0.f;
    };

    struct XenoPack {
        int numConcepts = 0;
        int kDim = 64;
        int numTaps = 4;
        int hiddenDim = 2048;
        bool isLiveFit = false;
        QString famTag;
        QString modeText;
        std::vector<int> tapBlocks;
        std::vector<float> probeCos;
        QStringList tapLabels;

        std::vector<DomainMeta> domains;
        std::vector<ConceptMeta> concepts;
        std::vector<float> lon;       // [C]
        std::vector<float> lat;       // [C]
        std::vector<float> canopyH;   // [C]
        std::vector<float> cU3;       // [C * 3]
        std::vector<float> uXeno;     // [C * K]
        std::vector<float> muX;       // [numTaps * H]
        std::vector<float> wPk;       // [numTaps * H * K]
        std::vector<float> muT;       // [numTaps * K]
    };

    struct FlightStep {
        int seq = 0;
        int tokenId = -1;
        QString tokText;
        int pos = 0;
        bool inThinking = false;
        bool isPrefill = false;
        std::vector<std::array<float, 64>> rawZ;         // [numTaps]
        std::vector<std::array<float, 64>> emaZ;         // [numTaps]
        std::vector<std::array<float, 3>> pos3;          // [numTaps]
        std::vector<std::vector<std::uint16_t>> rawH16;  // [numTaps][H] unit-normed native residual (FP16)
    };

    struct PeakDecodeEntry {
        QString conceptText;
        QString raw;
        QString statusNote;
        double latencyMs = 0.0;
        bool isSubPeak = false;
        bool isBridged = false;
        bool pending = false;
        bool busy = false;
        bool unloaded = false;
        bool failed = false;
    };

    struct HoverVisualEntry {
        QImage thumb;
        double latencyMs = 0.0;
        bool isSubPeak = false;
        bool pending = false;
        bool busy = false;
        bool failed = false;
    };

    struct SelfieBridge {
        QString id;
        QString name;
        QString shortName;
        QString endpointUrl;
        QString healthUrl;
        QString dstLayer;
        QString style = QStringLiteral("identity");
        int srcDim = 0;
        int dstDim = 0;
        int rank = 0;
        int injectBlock = 8;
        int srcLayer = 22;
        float patchScale = 1.0f;
        float patchBlend = 1.0f;
        std::vector<float> muSrc;
        std::vector<float> uLeft;
        std::vector<float> vRight;
        std::vector<float> muDst;
    };

    struct GhostBrane {
        std::vector<float> coarseH;  // [kCoarseGrid]
        float yOff = 0.f;
        float hScale = 0.68f;
        int cr = 196, cg = 181, cb = 253, alpha = 155;
        int layerIdx = 0;
        QString label;
    };

    struct HoverNeighbor {
        int conceptId = -1;
        QString name;
        QString domain;
        QColor color;
        float cosVal = 0.f;
        float score = 0.f;
        float heightFrac = 0.f;
    };

    struct HoverFocus {
        bool active = false;
        float hitLon = 0.f;
        float hitLat = 0.f;
        float hitH = 0.f;
        float hitSx = 0.f;
        float hitSy = 0.f;
        int primaryId = -1;
        int primaryRank = -1;
        float primaryCos = 0.f;
        float primaryPeakH = 0.f;
        std::vector<HoverNeighbor> cluster;
    };

    struct LayerHitRect {
        QRectF box;
        int layerIdx = 0;
    };

    struct SculptPin {
        QString id;
        QString label;
        int conceptId = -1;
        float lon = 0.f;
        float lat = 0.f;
        QColor color{"#34d399"};
        float strength = 1.0f;
        bool locked = false;
        bool hasNativeVec = false;
        std::array<float, 64> z64{};
        std::vector<float> steerVec;   // [H] zero-centered unit-RMS contrastive direction
        // Screen-space 3D handle hit geometry (updated during paint)
        QPointF baseScr;
        QPointF handleScr;
        QRectF pillRect;
        bool handleVisible = false;
    };

    void initUnitGrids();
    void loadPackFile();
    void ensureSparseKernel(float deg);
    void ensureFineSparseKernel(float deg);
    float activeFineKernelDeg() const;
    void evalCoarseField(const std::vector<float> &weights, std::vector<float> &outCoarse) const;
    void evalFineField(const std::vector<float> &weights, std::vector<float> &outFine) const;
    void evalZ64ToCoarse(const float *z64, std::vector<float> &outCoarse, bool captureResAndTop10);
    void evalZ64ToFine(const float *z64, std::vector<float> &outFine, bool captureResAndTop10);
    void sampleZ64(double tVal, double lVal, float outZ[64]) const;
    void rebuildCanopyGrid();
    void rebuildAllEma();
    void computeAttractorFromZ(const float *z64, float out3[3]) const;
    void syncFrame(bool forceUi);
    void updateSearchResults();
    void resolveHoverFocus(const QPointF &pos, bool triggerRepaint = true);
    float effectiveStackGap() const;
    float sampleGrid(const std::vector<float> &grid, float lonN, float latN) const;
    void tickAnimation();
    void rebuildTokenList();

    // Dual-Mode Localized Patchscopes / SelfIE peak decoding helpers
    void ensureTapPinv(int tapIdx);
    int semanticAnchorTap() const;
    int sculptAnchorTap() const;
    void clearPeakDecodeState();
    bool isHoverSubPeak(int primaryId, const std::vector<HoverNeighbor> &cluster, float localSpikeH) const;
    QString makePeakDecodeKey(int stepIdx, int dIdx, int primaryId, bool isSubPeak) const;
    std::vector<float> buildPeakResidualVector(int stepIdx, int dIdx, bool isSubPeak,
                                               const std::vector<HoverNeighbor> &cluster,
                                               bool *outBridged = nullptr);
    void schedulePeakDecode(int stepIdx, int dIdx, int primaryId, float localSpikeH,
                            const std::vector<HoverNeighbor> &cluster, bool immediate);
    void firePeakDecodeNow();
    void refreshHoverTextFromPeakCache();
    void drawFocusInspectorCard(QPainter *painter, int W, int H, const QPointF &anchorPt,
                                int primaryId, const std::vector<HoverNeighbor> &cluster,
                                float localSpikeH, bool fromCanvas);

    // Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch helpers
    QString resolvedApiBaseUrl() const;
    std::vector<float> buildContrastiveVecFromZ64(const float z64[64]);
    QJsonObject serializeSculptPinJson(const SculptPin &pin) const;
    void syncSculptLocksToServer(bool forceClear = false);
    int hitTestSculptHandle(const QPointF &pos) const;
    void drawSculptHandles(QPainter *painter, int W, int H, float wEase);

    // 3D Vertical Stack math & fast z-buffered rasterizer helpers
    void mapWorldPos(float lonN, float latN, float h, float yOff, float hScale, float wAmt,
                     float &wx, float &wy, float &wz) const;
    void rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const;
    bool projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                   float &sx, float &sy, float &zDepth) const;
    void rasterizeBackdrop(int W, int H);
    void rasterizeTerrain(int W, int H, float wEase, int terrainAlpha);
    void rasterizeCoarseWireframe(int W, int H, float wEase, const std::vector<float> &coarseH,
                                  float yOff, float hScale, int cr, int cg, int cb, int alpha,
                                  float widthScale, bool testZBuf, float behindXrayScale);

#ifndef DIRECT_XENOBRANE_SOURCE
    QPointer<TapScopeItem> m_source;
#endif
    QString m_packPath;
    QString m_apiBaseUrl;
    QString m_decodeEndpoint;
    bool m_selfIeEnabled = false;
    QColor m_accent = QColor("#a855f7");
    QString m_statusText = "No Xenobrane pack loaded — click FIT or run tools/fit_xenobrane.py";

    std::shared_ptr<const XenoPack> m_pack;
    std::vector<float> m_vCoarse;    // [kCoarseGrid * 3]
    std::vector<float> m_vFine;      // [kNGrid * 3]

    // Precomputed sparse Gaussian concept -> 64x32 coarse grid table (for fast translucent ghost stacks)
    const XenoPack *m_kernPack = nullptr;
    float m_kernSigDeg = -1.f;
    std::vector<int> m_kernOff;      // [C + 1]
    std::vector<int> m_kernCell;
    std::vector<float> m_kernW;
    std::vector<float> m_kernDen;    // [kCoarseGrid]

    // High-resolution direct 120x60 sparse kernel table for active brane (controlled by terrainDetail!)
    const XenoPack *m_fineKernPack = nullptr;
    float m_fineKernSigDeg = -1.f;
    std::vector<int> m_fineKernOff;  // [C + 1]
    std::vector<int> m_fineKernCell;
    std::vector<float> m_fineKernW;
    std::vector<float> m_fineKernDen; // [kNGrid]

    std::vector<float> m_coarseCan;  // [kCoarseGrid]
    std::vector<float> m_coarseAct;  // [kCoarseGrid]
    std::vector<float> m_curZCan;    // [kNGrid]
    std::vector<float> m_curZAct;    // [kNGrid]
    std::vector<float> m_curRes;     // [C]
    std::vector<float> m_rawSims;    // [C]
    std::vector<float> m_tmpSims;    // [C] scratch buffer for ghost layers
    std::vector<float> m_tmpRes;     // [C] scratch buffer for ghost layers
    std::vector<GhostBrane> m_activeGhosts;

    std::deque<FlightStep> m_steps;
    int m_nextStepSeq = 1;
    std::uint64_t m_flightGen = 1;
    int m_lastIngestedPos = -1;
    std::vector<int> m_attrLandmarks;           // <=512 stratified concept indices for fast ribbon attractor
    std::vector<std::vector<float>> m_tapPinv;  // [numTaps][64 * H] lazy ridge pseudoinverse W_PK^+
    bool m_generationBusy = false;
    bool m_liveFrameDirty = false;
    bool m_tokenListDirty = false;
    QElapsedTimer m_lastFrameSyncTimer;
    QElapsedTimer m_lastTokenListTimer;
    std::array<float, 3> m_curBeaconU3{1.f, 0.f, 0.f};
    std::vector<int> m_top10;

    // Exact per-pixel 3D active-brane pick buffer & hover-to-focus state
    std::vector<float> m_pickLon;
    std::vector<float> m_pickLat;
    std::vector<float> m_pickH;
    HoverFocus m_hoverFocus;
    bool m_hoverInside = false;
    int m_sidebarHoverId = -1;
    std::vector<LayerHitRect> m_layerHitRects;

    // Visual & playback parameters (uncluttered active brane by default!)
    double m_wrapTarget = 0.0;
    double m_wrapAmt = 0.0;
    double m_depthT = 1.0;           // Default near mid-depth conceptual apex
    double m_emaBeta = 0.55;
    double m_fmriSharpness = 8.5;    // degrees (coarse ghost reference)
    double m_terrainDetail = 0.68;   // 0.0 (smooth continents) .. 1.0 (razor-sharp 120x60 peaks)
    double m_flightSpeed = 1.0;
    double m_wireBoldness = 1.2;
    bool m_showRibbon = true;
    bool m_showOrbit = true;
    bool m_showWire = true;
    bool m_showAdjGhosts = true;
    bool m_fullStack = false;
    double m_stackGap = 0.30;        // 0.08..0.58
    bool m_showDomainLabels = false; // Clean surface by default; toggleable via DOMAINS pill
    bool m_showPeakPins = false;     // Clean surface by default; hover any spike to focus!
    bool m_autoSpin = false;
    bool m_liveFollow = true;
    bool m_loopPlayback = true;
    bool m_playingFlight = false;
    bool m_playingOrbit = false;
    bool m_sweepingLayers = false;
    double m_sweepDir = 1.0;
    double m_playT = 0.0;

    // Search & pinned concept beacon
    QString m_searchQuery;
    QVariantList m_searchResults;
    int m_pinnedConceptId = -1;

    // Camera state (tilted nicely into the 3D cortical stack!)
    double m_yaw = -0.20;
    double m_pitch = 0.46;
    double m_zoom = 1.00;
    bool m_dragging = false;
    QPointF m_pressMouse;
    QPointF m_lastMouse;

    // Framebuffer, cached backdrop & Z-buffer for 60 FPS Phong terrain + cortical ghost stacks
    QImage m_fb;
    std::vector<std::uint32_t> m_backdrop;
    std::vector<float> m_zbuf;
    double m_animSec = 0.0;
    bool m_fbDirty = true;
    bool m_canopyDirty = true;

    // Exposed UI readouts
    QString m_hudTitle = "3D Xenobrane Cortical Brane Stack · Hover any spike to inspect";
    QString m_stepLabel = "Idle · D1";
    QVariantList m_topConcepts;
    QVariantList m_flightTokens;
    QVariantList m_hoverConcepts;
    QString m_hoverText;
    QPointF m_hoverPos{-1.0, -1.0};

    // Localized Patchscopes / SelfIE peak decoding state (non-blocking hover dwell + cache)
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_peakReply;
    QTimer m_peakDwellTimer;
    QHash<QString, PeakDecodeEntry> m_peakDecodeCache;
    QString m_activePeakKey;
    QString m_dwellTargetKey;
    QString m_inFlightPeakKey;
    int m_pendingPeakStep = -1;
    int m_pendingPeakDepth = 0;
    int m_pendingPeakPrimaryId = -1;
    bool m_pendingPeakSub = false;
    std::vector<HoverNeighbor> m_pendingPeakCluster;

    // Interactive Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch-Steer
    static constexpr double kSculptMinStrength = -1.8;
    static constexpr double kSculptMaxStrength = 2.0;
    std::vector<SculptPin> m_sculptPins;
    int m_nextSculptId = 1;
    QString m_sculptMode = QStringLiteral("sustained");
    QString m_sculptStatus;
    bool m_sculptPreviewActive = false;
    int m_draggingPinIdx = -1;
    int m_hoveredPinIdx = -1;
    double m_dragPinStartStrength = 0.0;
    // Most recent free-form extracted concept (via POST /v1/xenobrane/extract)
    bool m_hasLastExtracted = false;
    QString m_lastExtractedLabel;
    float m_lastExtractedLon = 0.f;
    float m_lastExtractedLat = 0.f;
    std::array<float, 64> m_lastExtractedZ64{};
    std::vector<float> m_lastExtractedVec;
    QVariantList m_extractedMatches;
    // Counterfactual ghost fork trajectory
    int m_branchStepIdx = -1;
    QString m_branchSummary;
    std::vector<std::vector<std::array<float, 3>>> m_ghostRibbon;  // [origStepIdx][tapIdx] unit3
    // Async network replies for extract, sculpt_locks, and branch_steer
    QPointer<QNetworkReply> m_extractReply;
    QPointer<QNetworkReply> m_lockReply;
    QPointer<QNetworkReply> m_branchReply;

    // MOSS-Image 16x16 L22 spatial patch grid & interactive region probing
    std::vector<float> m_spatialGrid;  // [gridH * gridW * hiddenDim]
    int m_spatialGridH = 0;
    int m_spatialGridW = 0;
    int m_spatialHiddenDim = 0;
    int m_spatialLayerIdx = 22;
    bool m_spatialProbeActive = false;
    bool m_spatialSculptScoped = false;
    float m_spatialBoxX0 = 0.f;
    float m_spatialBoxY0 = 0.f;
    float m_spatialBoxX1 = 1.f;
    float m_spatialBoxY1 = 1.f;
    QString m_spatialProbeLabel;
    std::array<float, 64> m_spatialProbeZ64{};
    std::vector<float> m_spatialProbeRawH;  // [H] exact unit-L2 pooled spatial patch activation

    // Visual SelfIE ("Render Peak") + Hover-Dwell Visual SelfIE & Cross-Species XBRG Text SelfIE
    bool m_visualSelfieHoverEnabled = true;
    bool m_textSelfieEnabled = true;
    QPointer<QNetworkReply> m_visualSelfieReply;
    QPointer<QNetworkReply> m_hoverVisualReply;
    QString m_inFlightHoverVisKey;
    QHash<QString, HoverVisualEntry> m_hoverVisualCache;
    QString m_visualSelfiePath;
    QString m_visualSelfieLabel;
    std::vector<SelfieBridge> m_bridges;
    int m_selectedBridgeIdx = 0;
    void renderVisualSelfieFromZ64(const float z64[64], const QString &label);
    void fireHoverVisualSelfie(const QString &visKey, const std::vector<float> &hUnitAnchor,
                               int anchorTap, bool isSub);
    void fireCrossSpeciesTextSelfie(const QString &txtKey, const std::vector<float> &hUnitAnchor,
                                    bool isSub, bool isBridged);
    const SelfieBridge *activeBridge() const;

    QTimer m_timer;
};
