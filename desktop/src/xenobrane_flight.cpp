#include "xenobrane_flight.h"
#ifndef DIRECT_XENOBRANE_SOURCE
#include "tap_scope.h"
#endif

#include <QCursor>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMouseEvent>
#include <QNetworkRequest>
#include <QPainter>
#include <QPainterPath>
#include <QUrl>
#include <QVariantMap>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>
#include <unordered_map>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLatScale = 0.46f * kPi;
constexpr float kSX = 1.68f;
constexpr float kSZ = 0.94f;
constexpr float kYBase = -0.30f;
constexpr float kActHScale = 0.86f;
constexpr float kCanopyYOff = 0.12f;
constexpr float kCanopyHScale = 0.44f;
constexpr float kGhostHScale = 0.68f;

// MOSS-Image 42-layer DiT Autobrane calibration (8 tapped layers [3,9,15,21,22,27,33,39], H=3072):
//   - Semantic core sits right around L22 (MOSS's uncond_skip_layers=[22] sweet spot!)
//   - Calibrated mid-semantic steering span L14..L28 for clean visual sculpting & orthogonal ablation
constexpr int kSemanticAnchorTargetBlock = 22;
constexpr int kDirectSelfIeMaxBlock = 28;
constexpr int kSculptAnchorTargetBlock = 22;
constexpr int kSculptDefaultLayerStart = 14;
constexpr int kSculptDefaultLayerEnd = 28;

// Curated 20-shade jewel purple spectrum (deep iris -> royal violet -> amethyst -> grape -> orchid -> magenta-plum -> lavender -> lilac)
const char *kPurpleDomainColors[20] = {
    "#7c3aed", "#c026d3", "#818cf8", "#e879f9", "#9333ea",
    "#c084fc", "#6366f1", "#d946ef", "#a855f7", "#a21caf",
    "#a78bfa", "#86198f", "#f0abfc", "#8b5cf6", "#b845ed",
    "#6d28d9", "#d8b4fe", "#c4b5fd", "#9d4edd", "#e9d5ff",
};

inline QString compactLayerLabel(const QString &lbl) {
    const int slash = lbl.indexOf('/');
    return (slash > 0) ? lbl.left(slash) : lbl;
}

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float smoothstepf(float e0, float e1, float x) {
    const float t = clampf((x - e0) / std::max(1e-5f, e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

inline void unitToLonLat(float ux, float uy, float uz, float &lonN, float &latN) {
    lonN = std::atan2(uy, ux) / kPi;
    latN = clampf(std::asin(clampf(uz, -1.f, 1.f)) / kLatScale, -1.f, 1.f);
}

inline void lonLatToUnit(float lonN, float latN, float &ux, float &uy, float &uz) {
    const float lon = lonN * kPi;
    const float lat = latN * kLatScale;
    const float cl = std::cos(lat);
    ux = cl * std::cos(lon);
    uy = cl * std::sin(lon);
    uz = std::sin(lat);
}

// Ultraviolet Amethyst cortical palette:
// Deep Void Indigo -> Royal Violet -> Vivid Amethyst -> Radiant Orchid -> Incandescent Pearl-Lilac
inline void fmriColor(float z, float &r, float &g, float &b) {
    const float t = clampf(z, 0.f, 1.f);
    if (t < 0.24f) {
        const float u = t / 0.24f;
        r = 0.07f + (0.22f - 0.07f) * u;
        g = 0.03f + (0.10f - 0.03f) * u;
        b = 0.15f + (0.46f - 0.15f) * u;
    } else if (t < 0.50f) {
        const float u = (t - 0.24f) / 0.26f;
        r = 0.22f + (0.49f - 0.22f) * u;
        g = 0.10f + (0.23f - 0.10f) * u;
        b = 0.46f + (0.93f - 0.46f) * u;
    } else if (t < 0.76f) {
        const float u = (t - 0.50f) / 0.26f;
        r = 0.49f + (0.85f - 0.49f) * u;
        g = 0.23f + (0.27f - 0.23f) * u;
        b = 0.93f + (0.94f - 0.93f) * u;
    } else {
        const float u = (t - 0.76f) / 0.24f;
        r = 0.85f + (0.97f - 0.85f) * u;
        g = 0.27f + (0.91f - 0.27f) * u;
        b = 0.94f + (1.00f - 0.94f) * u;
    }
}

inline void shadeVertex(float hAct, float nx, float ny, float nz, float &outR, float &outG, float &outB) {
    if (nz < 0.f) {
        nx = -nx; ny = -ny; nz = -nz;
    }
    const float invN = 1.f / std::max(1e-6f, std::sqrt(nx * nx + ny * ny + nz * nz));
    nx *= invN; ny *= invN; nz *= invN;

    const float d1 = std::max(0.f, nx * -0.4259f + ny * 0.7382f + nz * 0.5205f);
    const float d2 = std::max(0.f, nx * 0.7574f + ny * -0.2705f + nz * -0.5951f);
    const float nh = std::max(0.f, nx * -0.2512f + ny * 0.4354f + nz * 0.8652f);
    const float spec = std::pow(nh, 28.f) * 0.30f;

    float br, bg, bb;
    fmriColor(hAct, br, bg, bb);
    const float glow = smoothstepf(0.52f, 1.0f, hAct) * 0.46f;
    const float lit = 0.28f + 0.76f * d1 + glow;
    outR = clampf(br * lit + 0.14f * d2 + spec * 1.00f, 0.f, 1.f);
    outG = clampf(bg * lit + 0.06f * d2 + spec * 0.90f, 0.f, 1.f);
    outB = clampf(bb * lit + 0.26f * d2 + spec * 1.05f, 0.f, 1.f);
}

inline void blendPixel(std::uint32_t *dst, int r, int g, int b, int a) {
    if (a <= 0) return;
    if (a >= 254) {
        *dst = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
        return;
    }
    const std::uint32_t bg = *dst;
    const int br = int((bg >> 16) & 0xFFu);
    const int bgc = int((bg >> 8) & 0xFFu);
    const int bb = int(bg & 0xFFu);
    const int inv = 255 - a;
    const int nr = (r * a + br * inv) >> 8;
    const int ng = (g * a + bgc * inv) >> 8;
    const int nb = (b * a + bb * inv) >> 8;
    *dst = 0xFF000000u | (std::uint32_t(nr) << 16) | (std::uint32_t(ng) << 8) | std::uint32_t(nb);
}

QString cleanTokChip(const QString &s) {
    QString out = s;
    out.replace('\n', QString::fromUtf8("↵"));
    out.replace('\r', "");
    out.replace('\t', QString::fromUtf8("⇥"));
    if (out.trimmed().isEmpty()) return QString::fromUtf8("␣");
    return out;
}

QString shortDomainName(const QString &d) {
    const int amp = d.indexOf('&');
    if (amp > 0) return d.left(amp).trimmed();
    return d.left(18).trimmed();
}

inline std::uint16_t f32ToF16Bits(float v) {
    if (!std::isfinite(v)) return 0u;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(float));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = int((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const std::uint32_t sub = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<std::uint16_t>(sign | sub);
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16
    }
    std::uint32_t halfMant = (mant + 0x1000u) >> 13;
    if (halfMant == 0x400u) {
        halfMant = 0u;
        ++exp;
        if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<std::uint16_t>(sign | (std::uint32_t(exp) << 10) | halfMant);
}

inline float f16BitsToF32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float f = std::ldexp(float(mant), -24);
            return (sign != 0u) ? -f : f;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

}  // namespace

XenobraneFlightItem::XenobraneFlightItem(QQuickItem *parent)
    : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setRenderTarget(QQuickPaintedItem::Image);
    setAntialiasing(true);

    initUnitGrids();
    m_coarseCan.assign(kCoarseGrid, 0.f);
    m_coarseAct.assign(kCoarseGrid, 0.f);
    m_curZCan.assign(kNGrid, 0.f);
    m_curZAct.assign(kNGrid, 0.f);
    m_kernDen.assign(kCoarseGrid, 0.f);
    m_fineKernDen.assign(kNGrid, 0.f);

    m_peakDwellTimer.setSingleShot(true);
    connect(&m_peakDwellTimer, &QTimer::timeout, this, &XenobraneFlightItem::firePeakDecodeNow);

    m_timer.setInterval(16);  // ~60 FPS smooth morph, layer sweep, orbit, beacon pulse, and live flight
    connect(&m_timer, &QTimer::timeout, this, &XenobraneFlightItem::tickAnimation);
    m_timer.start();
}

XenobraneFlightItem::~XenobraneFlightItem() {
    clearPeakDecodeState();
    auto abortReply = [](QPointer<QNetworkReply> &r) {
        if (r) {
            r->disconnect();
            r->abort();
            r->deleteLater();
            r = nullptr;
        }
    };
    abortReply(m_extractReply);
    abortReply(m_lockReply);
    abortReply(m_branchReply);
    abortReply(m_visualSelfieReply);
    abortReply(m_hoverVisualReply);
}

void XenobraneFlightItem::initUnitGrids() {
    m_vCoarse.resize(static_cast<std::size_t>(kCoarseGrid * 3));
    for (int j = 0; j < kCoarseLat; ++j) {
        const float lat = (-0.46f + (0.92f * float(j)) / float(kCoarseLat - 1)) * kPi;
        const float cl = std::cos(lat), sl = std::sin(lat);
        for (int i = 0; i < kCoarseLon; ++i) {
            const float lon = (-1.f + (2.f * float(i)) / float(kCoarseLon - 1)) * kPi;
            const int g = (j * kCoarseLon + i) * 3;
            m_vCoarse[g + 0] = cl * std::cos(lon);
            m_vCoarse[g + 1] = cl * std::sin(lon);
            m_vCoarse[g + 2] = sl;
        }
    }
    m_vFine.resize(static_cast<std::size_t>(kNGrid * 3));
    for (int j = 0; j < kNLat; ++j) {
        const float lat = (-0.46f + (0.92f * float(j)) / float(kNLat - 1)) * kPi;
        const float cl = std::cos(lat), sl = std::sin(lat);
        for (int i = 0; i < kNLon; ++i) {
            const float lon = (-1.f + (2.f * float(i)) / float(kNLon - 1)) * kPi;
            const int g = (j * kNLon + i) * 3;
            m_vFine[g + 0] = cl * std::cos(lon);
            m_vFine[g + 1] = cl * std::sin(lon);
            m_vFine[g + 2] = sl;
        }
    }
}

#ifndef DIRECT_XENOBRANE_SOURCE
void XenobraneFlightItem::setSource(TapScopeItem *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (m_source) {
        connect(m_source, &TapScopeItem::xenobraneTapReady, this,
                [this](const std::vector<float> &taps, int nTaps, int hDim, int tokId,
                       const QString &tokText, int pos, bool inThinking, bool isPrefill) {
                    ingestLiveTap(taps, nTaps, hDim, tokId, tokText, pos, inThinking, isPrefill);
                });
    }
    emit sourceChanged();
}
#endif

void XenobraneFlightItem::setPackPath(const QString &path) {
    if (m_packPath == path) return;
    m_packPath = path;
    emit packPathChanged();
    loadPackFile();
}

void XenobraneFlightItem::setApiBaseUrl(const QString &url) {
    QString trimmed = url.trimmed();
    while (trimmed.endsWith('/')) trimmed.chop(1);
    if (m_apiBaseUrl == trimmed) return;
    m_apiBaseUrl = trimmed;
    emit apiBaseUrlChanged();
    if (!m_apiBaseUrl.isEmpty() && lockedPinCount() > 0) {
        syncSculptLocksToServer();
    }
}

QString XenobraneFlightItem::resolvedApiBaseUrl() const {
    if (!m_apiBaseUrl.isEmpty()) return m_apiBaseUrl;
    QString ep = m_decodeEndpoint.trimmed();
    const int idx = ep.indexOf(QStringLiteral("/v1/"));
    if (idx > 0) return ep.left(idx);
    while (ep.endsWith('/')) ep.chop(1);
    return ep;
}

void XenobraneFlightItem::setDecodeEndpoint(const QString &url) {
    const QString trimmed = url.trimmed();
    if (m_decodeEndpoint == trimmed) return;
    m_decodeEndpoint = trimmed;
    if (m_decodeEndpoint.isEmpty()) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
    }
    emit decodeEndpointChanged();
    if (m_hoverInside && m_hoverFocus.active && !m_decodeEndpoint.isEmpty()) {
        resolveHoverFocus(m_hoverPos, true);
    }
}

void XenobraneFlightItem::setSelfIeEnabled(bool v) {
    if (m_selfIeEnabled == v) return;
    m_selfIeEnabled = v;
    if (!m_selfIeEnabled) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
    }
    emit viewChanged();
    if (m_hoverInside && m_hoverFocus.active) {
        resolveHoverFocus(m_hoverPos, true);
    } else {
        update();
    }
}

void XenobraneFlightItem::setGenerationBusy(bool v) {
    if (m_generationBusy == v) return;
    m_generationBusy = v;
    emit viewChanged();
    if (!m_generationBusy) {
        // Generation just completed: flush any throttled ribbon/frame updates immediately
        if (m_tokenListDirty) {
            m_tokenListDirty = false;
            rebuildTokenList();
        }
        if (m_liveFrameDirty && m_liveFollow && !m_playingFlight) {
            m_liveFrameDirty = false;
            syncFrame(true);
            update();
        }
        // If user is currently hovering an active peak, kick off SelfIE decode right away now that GPU is idle!
        if (m_hoverInside && m_hoverFocus.active && m_selfIeEnabled && !m_decodeEndpoint.isEmpty()) {
            resolveHoverFocus(m_hoverPos, true);
        }
    } else {
        // Pause pending dwell timer while GPU is busy generating so we don't spam busy HTTP probes
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        if (m_hoverInside && m_hoverFocus.active) update();
    }
}

void XenobraneFlightItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    m_fbDirty = true;
    emit accentColorChanged();
    update();
}

bool XenobraneFlightItem::isLiveFit() const {
    return m_pack && m_pack->isLiveFit;
}

int XenobraneFlightItem::conceptCount() const {
    return m_pack ? m_pack->numConcepts : 0;
}

int XenobraneFlightItem::numTaps() const {
    return m_pack ? m_pack->numTaps : 4;
}

QStringList XenobraneFlightItem::tapLabels() const {
    if (m_pack && !m_pack->tapLabels.isEmpty()) return m_pack->tapLabels;
    return {"D0·L9", "D1·L19", "D2·L29", "D3·L39"};
}

QString XenobraneFlightItem::famTag() const {
    return m_pack ? m_pack->famTag : QString("Full Human Knowledge Xenobrane");
}

QString XenobraneFlightItem::modeText() const {
    return m_pack ? m_pack->modeText : QString("Unloaded");
}

QString XenobraneFlightItem::probeCosSummary() const {
    if (!m_pack || m_pack->probeCos.empty()) return "";
    QStringList parts;
    const int nt = m_pack->numTaps;
    const int stride = nt > 6 ? std::max(1, (nt - 1) / 3) : 1;
    for (int d = 0; d < nt; ++d) {
        if (nt > 6 && d > 0 && d < nt - 1 && (d % stride != 0)) continue;
        const QString lbl = (d < m_pack->tapLabels.size()) ? m_pack->tapLabels[d] : QString("D%1").arg(d);
        parts.push_back(QString("%1:%2").arg(lbl).arg(m_pack->probeCos[static_cast<std::size_t>(d)], 0, 'f', 2));
    }
    return parts.join(QString::fromUtf8(" · "));
}

float XenobraneFlightItem::effectiveStackGap() const {
    const int nt = numTaps();
    const float g = float(m_stackGap);
    if (!m_fullStack || nt <= 7) return g;
    // Scale gap gently for deep 10..40-layer stacks so the entire cortical tower fits cleanly in view!
    return g * (6.2f / float(nt - 1));
}

void XenobraneFlightItem::reloadPack() { loadPackFile(); }

void XenobraneFlightItem::loadPackFile() {
    if (m_packPath.isEmpty() || !QFileInfo::exists(m_packPath)) {
        clearPeakDecodeState();
        m_pack.reset();
        m_tapPinv.clear();
        m_attrLandmarks.clear();
        m_kernPack = nullptr;
        m_kernSigDeg = -1.f;
        m_fineKernPack = nullptr;
        m_fineKernSigDeg = -1.f;
        m_pinnedConceptId = -1;
        m_sidebarHoverId = -1;
        m_hoverFocus = HoverFocus{};
        m_hoverConcepts.clear();
        m_hoverText.clear();
        m_searchResults.clear();
        m_fbDirty = true;
        m_statusText = "No Xenobrane pack found — click FIT or run tools/fit_xenobrane.py";
        emit packChanged();
        emit searchChanged();
        emit hoverChanged();
        update();
        return;
    }

    QFile f(m_packPath);
    if (!f.open(QIODevice::ReadOnly)) {
        m_statusText = "Failed to open Xenobrane pack: " + m_packPath;
        emit packChanged();
        return;
    }
    const QByteArray raw = f.readAll();
    if (raw.size() < 32) {
        m_statusText = "Invalid Xenobrane pack (too small)";
        emit packChanged();
        return;
    }

    const auto *p = reinterpret_cast<const std::uint8_t *>(raw.constData());
    const auto *end = p + raw.size();
    if (std::memcmp(p, "XBRN", 4) != 0) {
        m_statusText = "Invalid Xenobrane magic (expected XBRN)";
        emit packChanged();
        return;
    }

    auto readU32 = [&](std::uint32_t &v) -> bool {
        if (p + 4 > end) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };
    p += 4;
    std::uint32_t ver = 0, nConcepts = 0, kDim = 0, nTaps = 0, hDim = 0, flags = 0, metaBytes = 0;
    if (!readU32(ver) || !readU32(nConcepts) || !readU32(kDim) || !readU32(nTaps) ||
        !readU32(hDim) || !readU32(flags) || !readU32(metaBytes) || ver != 1 ||
        nConcepts == 0 || kDim != 64 || nTaps == 0 || nTaps > static_cast<std::uint32_t>(kMaxTaps) ||
        hDim == 0) {
        m_statusText = "Unsupported XBRN header version or dimensions";
        emit packChanged();
        return;
    }

    auto pk = std::make_shared<XenoPack>();
    pk->numConcepts = int(nConcepts);
    pk->kDim = int(kDim);
    pk->numTaps = int(nTaps);
    pk->hiddenDim = int(hDim);
    pk->isLiveFit = (flags & 1u) != 0u;

    auto readBytes = [&](void *dst, std::size_t nBytes) -> bool {
        if (p + nBytes > end) return false;
        if (nBytes > 0) std::memcpy(dst, p, nBytes);
        p += nBytes;
        return true;
    };

    const std::size_t C = nConcepts;
    const std::size_t K = kDim;
    const std::size_t NT = nTaps;
    const std::size_t H = hDim;
    pk->tapBlocks.resize(NT);
    pk->probeCos.resize(NT);
    pk->lon.resize(C);
    pk->lat.resize(C);
    pk->canopyH.resize(C);
    pk->uXeno.resize(C * K);
    pk->muX.resize(NT * H);
    pk->wPk.resize(NT * H * K);
    pk->muT.resize(NT * K);

    if (!readBytes(pk->tapBlocks.data(), NT * sizeof(int)) ||
        !readBytes(pk->probeCos.data(), NT * sizeof(float)) ||
        !readBytes(pk->lon.data(), C * sizeof(float)) ||
        !readBytes(pk->lat.data(), C * sizeof(float)) ||
        !readBytes(pk->canopyH.data(), C * sizeof(float)) ||
        !readBytes(pk->uXeno.data(), C * K * sizeof(float)) ||
        !readBytes(pk->muX.data(), NT * H * sizeof(float)) ||
        !readBytes(pk->wPk.data(), NT * H * K * sizeof(float)) ||
        !readBytes(pk->muT.data(), NT * K * sizeof(float)) ||
        p + metaBytes > end) {
        m_statusText = "Truncated XBRN pack";
        emit packChanged();
        return;
    }

    const QJsonObject meta =
        QJsonDocument::fromJson(QByteArray(reinterpret_cast<const char *>(p), int(metaBytes))).object();
    pk->famTag = meta.value("fam_tag").toString("Full Human Knowledge Xenobrane");
    pk->modeText = meta.value("mode").toString(pk->isLiveFit ? "Live Plato's Key" : "Cached / Bootstrap");

    const QJsonArray tarr = meta.value("tap_labels").toArray();
    pk->tapLabels.clear();
    if (tarr.size() == int(NT)) {
        for (int d = 0; d < int(NT); ++d) {
            pk->tapLabels.push_back(tarr[d].toString(QString("L%1").arg(pk->tapBlocks[static_cast<std::size_t>(d)])));
        }
    } else {
        for (int d = 0; d < int(NT); ++d) {
            pk->tapLabels.push_back(QString("D%1·L%2").arg(d).arg(pk->tapBlocks[static_cast<std::size_t>(d)]));
        }
    }

    pk->cU3.resize(C * 3);
    for (std::size_t i = 0; i < C; ++i) {
        lonLatToUnit(pk->lon[i], pk->lat[i], pk->cU3[i * 3 + 0], pk->cU3[i * 3 + 1], pk->cU3[i * 3 + 2]);
    }

    std::unordered_map<std::string, int> domNameToIdx;
    const QJsonArray darr = meta.value("domains").toArray();
    for (int i = 0; i < darr.size(); ++i) {
        const QJsonObject dobj = darr[i].toObject();
        DomainMeta dm;
        dm.name = dobj.value("n").toString();
        dm.shortName = shortDomainName(dm.name);
        const QString colStr = dobj.value("c").toString();
        dm.color = QColor(colStr).isValid() ? QColor(colStr) : QColor(kPurpleDomainColors[i % 20]);
        dm.lon = float(dobj.value("lon").toDouble(0.0));
        dm.lat = float(dobj.value("lat").toDouble(0.0));
        domNameToIdx[dm.name.toStdString()] = int(pk->domains.size());
        domNameToIdx[dm.name.left(24).toStdString()] = int(pk->domains.size());
        pk->domains.push_back(std::move(dm));
    }

    const QJsonArray carr = meta.value("concepts").toArray();
    pk->concepts.resize(C);
    for (std::size_t i = 0; i < C; ++i) {
        const auto obj = (int(i) < carr.size()) ? carr[int(i)].toObject() : QJsonObject{};
        auto &cm = pk->concepts[i];
        cm.name = obj.value("n").toString(QString("Concept %1").arg(i));
        cm.fullName = obj.value("fn").toString(cm.name);
        cm.domain = obj.value("d").toString("General");
        cm.isXeno = obj.value("x").toInt(0) != 0;
        cm.searchKey = (cm.name + " " + cm.fullName + " " + cm.domain).toLower();

        const std::string dk = cm.domain.toStdString();
        auto it = domNameToIdx.find(dk);
        if (it == domNameToIdx.end()) {
            for (int di = 0; di < int(pk->domains.size()); ++di) {
                if (pk->domains[static_cast<std::size_t>(di)].name.startsWith(cm.domain, Qt::CaseInsensitive)) {
                    it = domNameToIdx.emplace(dk, di).first;
                    break;
                }
            }
        }
        if (it != domNameToIdx.end()) {
            cm.domainIdx = it->second;
        } else {
            const int newIdx = int(pk->domains.size());
            DomainMeta dm;
            dm.name = cm.domain;
            dm.shortName = shortDomainName(cm.domain);
            dm.color = QColor(kPurpleDomainColors[newIdx % 20]);
            pk->domains.push_back(std::move(dm));
            domNameToIdx[dk] = newIdx;
            cm.domainIdx = newIdx;
        }
    }

    if (darr.isEmpty() && !pk->domains.empty()) {
        std::vector<float> sx(pk->domains.size(), 0.f);
        std::vector<float> sy(pk->domains.size(), 0.f);
        std::vector<float> sz(pk->domains.size(), 0.f);
        for (std::size_t i = 0; i < C; ++i) {
            const int di = pk->concepts[i].domainIdx;
            if (di >= 0 && di < int(pk->domains.size())) {
                sx[static_cast<std::size_t>(di)] += pk->cU3[i * 3 + 0];
                sy[static_cast<std::size_t>(di)] += pk->cU3[i * 3 + 1];
                sz[static_cast<std::size_t>(di)] += pk->cU3[i * 3 + 2];
            }
        }
        for (std::size_t di = 0; di < pk->domains.size(); ++di) {
            const float nrm = std::max(1e-6f, std::sqrt(sx[di] * sx[di] + sy[di] * sy[di] + sz[di] * sz[di]));
            unitToLonLat(sx[di] / nrm, sy[di] / nrm, sz[di] / nrm, pk->domains[di].lon, pk->domains[di].lat);
        }
    }

    clearPeakDecodeState();
    m_tapPinv.assign(NT, {});
    m_liveFrameDirty = false;
    m_tokenListDirty = false;
    bool clearedSteps = false;
    if (!m_steps.empty() && int(m_steps[0].rawZ.size()) != pk->numTaps) {
        m_steps.clear();
        m_playT = 0.0;
        m_flightTokens.clear();
        m_lastIngestedPos = -1;
        clearedSteps = true;
    }

    // Precompute <=512 stratified landmark concept indices for fast O(512) token-ribbon attractor updates
    m_attrLandmarks.clear();
    if (C <= 512) {
        m_attrLandmarks.resize(C);
        std::iota(m_attrLandmarks.begin(), m_attrLandmarks.end(), 0);
    } else {
        m_attrLandmarks.reserve(512);
        const double step = double(C) / 512.0;
        for (int m = 0; m < 512; ++m) {
            m_attrLandmarks.push_back(std::min(int(C) - 1, int(std::floor(m * step))));
        }
    }

    m_pack = pk;
    m_curRes.assign(C, 0.f);
    m_rawSims.assign(C, 0.f);
    m_tmpSims.assign(C, 0.f);
    m_tmpRes.assign(C, 0.f);
    m_kernPack = nullptr;
    m_kernSigDeg = -1.f;
    m_sidebarHoverId = -1;
    m_hoverFocus = HoverFocus{};
    m_hoverConcepts.clear();
    m_hoverText.clear();
    m_sculptPins.clear();
    m_extractedMatches.clear();
    m_hasLastExtracted = false;
    m_sculptPreviewActive = false;
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();
    m_sculptStatus.clear();
    if (m_pinnedConceptId >= int(C)) m_pinnedConceptId = -1;

    // Default depthT directly at MOSS's semantic core anchor (L22/42)!
    if (m_steps.empty()) {
        int anchorD = (pk->numTaps > 2) ? int(std::round(double(pk->numTaps - 1) * 0.50)) : 0;
        int bestDist = 9999;
        for (int di = 0; di < int(pk->tapBlocks.size()); ++di) {
            const int dist = std::abs(pk->tapBlocks[static_cast<std::size_t>(di)] - kSculptAnchorTargetBlock);
            if (dist < bestDist) {
                bestDist = dist;
                anchorD = di;
            }
        }
        m_depthT = std::clamp(double(anchorD), 0.0, double(pk->numTaps - 1));
    } else {
        m_depthT = std::clamp(m_depthT, 0.0, double(pk->numTaps - 1));
    }

    m_statusText = QString("%1 · %2 concepts · %3 layers · %4")
                       .arg(QFileInfo(m_packPath).fileName())
                       .arg(C)
                       .arg(pk->numTaps)
                       .arg(pk->isLiveFit ? "LIVE CORTICAL FIT" : "CACHED / BOOTSTRAP");
    m_fineKernPack = nullptr;
    m_fineKernSigDeg = -1.f;
    m_canopyDirty = true;
    m_fbDirty = true;
    rebuildCanopyGrid();
    updateSearchResults();
    scanTextSelfieBridges(QFileInfo(m_packPath).absolutePath());
    syncFrame(true);
    if (clearedSteps) emit flightTokensChanged();
    emit packChanged();
    emit viewChanged();
    emit hoverChanged();
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void XenobraneFlightItem::ensureSparseKernel(float deg) {
    if (!m_pack) return;
    if (m_kernPack == m_pack.get() && std::abs(m_kernSigDeg - deg) < 1e-3f && !m_kernOff.empty()) {
        return;
    }
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    m_kernPack = m_pack.get();
    m_kernSigDeg = deg;

    const float rad = deg * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    const float thetaCut = std::min(0.65f, rad * 2.65f);
    const float dCut = std::cos(thetaCut);
    const int rLat = std::min(kCoarseLat / 2, int(std::ceil(thetaCut / (0.92f * kPi / float(kCoarseLat - 1)))) + 1);

    m_kernDen.assign(kCoarseGrid, 0.f);
    m_kernOff.assign(static_cast<std::size_t>(C + 1), 0);
    m_kernCell.clear();
    m_kernW.clear();
    m_kernCell.reserve(static_cast<std::size_t>(C) * 24);
    m_kernW.reserve(static_cast<std::size_t>(C) * 24);

    for (int p = 0; p < C; ++p) {
        m_kernOff[static_cast<std::size_t>(p)] = int(m_kernCell.size());
        const float ux = pk.cU3[static_cast<std::size_t>(p) * 3 + 0];
        const float uy = pk.cU3[static_cast<std::size_t>(p) * 3 + 1];
        const float uz = pk.cU3[static_cast<std::size_t>(p) * 3 + 2];
        const int j0 = std::clamp(int(std::round((pk.lat[static_cast<std::size_t>(p)] + 1.f) * 0.5f * float(kCoarseLat - 1))),
                                  0, kCoarseLat - 1);
        const int i0 = std::clamp(int(std::round((pk.lon[static_cast<std::size_t>(p)] + 1.f) * 0.5f * float(kCoarseLon - 1))),
                                  0, kCoarseLon - 1);
        const float cosL = std::max(0.18f, std::cos(pk.lat[static_cast<std::size_t>(p)] * kLatScale));
        const int rLon = std::min(kCoarseLon / 2,
                                  int(std::ceil(thetaCut / ((2.f * kPi / float(kCoarseLon - 1)) * cosL))) + 1);
        const int jMin = std::max(0, j0 - rLat);
        const int jMax = std::min(kCoarseLat - 1, j0 + rLat);
        const bool fullRing = (2 * rLon + 1 >= kCoarseLon);

        const int before = int(m_kernCell.size());
        for (int j = jMin; j <= jMax; ++j) {
            const int row = j * kCoarseLon;
            if (fullRing) {
                for (int i = 0; i < kCoarseLon; ++i) {
                    const int g = row + i;
                    const float d = ux * m_vCoarse[static_cast<std::size_t>(g) * 3 + 0] +
                                    uy * m_vCoarse[static_cast<std::size_t>(g) * 3 + 1] +
                                    uz * m_vCoarse[static_cast<std::size_t>(g) * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.012f) {
                            m_kernCell.push_back(g);
                            m_kernW.push_back(w);
                            m_kernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            } else {
                for (int di = -rLon; di <= rLon; ++di) {
                    const int i = (i0 + di + kCoarseLon) % kCoarseLon;
                    const int g = row + i;
                    const float d = ux * m_vCoarse[static_cast<std::size_t>(g) * 3 + 0] +
                                    uy * m_vCoarse[static_cast<std::size_t>(g) * 3 + 1] +
                                    uz * m_vCoarse[static_cast<std::size_t>(g) * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.012f) {
                            m_kernCell.push_back(g);
                            m_kernW.push_back(w);
                            m_kernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            }
        }
        if (int(m_kernCell.size()) == before) {
            const int g = j0 * kCoarseLon + i0;
            m_kernCell.push_back(g);
            m_kernW.push_back(1.f);
            m_kernDen[static_cast<std::size_t>(g)] += 1.f;
        }
    }
    m_kernOff[static_cast<std::size_t>(C)] = int(m_kernCell.size());
}

float XenobraneFlightItem::activeFineKernelDeg() const {
    // Maps terrainDetail in [0..1] exponentially onto angular kernel sigma [12.5 deg .. 1.75 deg]:
    //   detail=0.00 -> 12.50 deg (silky smooth continents)
    //   detail=0.50 ->  4.68 deg (balanced ridges)
    //   detail=0.68 ->  3.28 deg (crisp default!)
    //   detail=1.00 ->  1.75 deg (needle-sharp 120x60 peaks)
    return clampf(12.5f * std::pow(0.14f, float(std::clamp(m_terrainDetail, 0.0, 1.0))), 1.75f, 13.0f);
}

void XenobraneFlightItem::ensureFineSparseKernel(float deg) {
    if (!m_pack) return;
    if (m_fineKernPack == m_pack.get() && std::abs(m_fineKernSigDeg - deg) < 1e-3f && !m_fineKernOff.empty()) {
        return;
    }
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    m_fineKernPack = m_pack.get();
    m_fineKernSigDeg = deg;

    const float rad = deg * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    const float thetaCut = std::min(0.42f, rad * 2.50f);
    const float dCut = std::cos(thetaCut);
    const int rLat = std::min(kNLat / 2, int(std::ceil(thetaCut / (0.92f * kPi / float(kNLat - 1)))) + 1);

    m_fineKernDen.assign(kNGrid, 0.f);
    m_fineKernOff.assign(static_cast<std::size_t>(C + 1), 0);
    m_fineKernCell.clear();
    m_fineKernW.clear();
    m_fineKernCell.reserve(static_cast<std::size_t>(C) * 16);
    m_fineKernW.reserve(static_cast<std::size_t>(C) * 16);

    for (int p = 0; p < C; ++p) {
        m_fineKernOff[static_cast<std::size_t>(p)] = int(m_fineKernCell.size());
        const float ux = pk.cU3[static_cast<std::size_t>(p) * 3 + 0];
        const float uy = pk.cU3[static_cast<std::size_t>(p) * 3 + 1];
        const float uz = pk.cU3[static_cast<std::size_t>(p) * 3 + 2];
        const int j0 = std::clamp(int(std::round((pk.lat[static_cast<std::size_t>(p)] + 1.f) * 0.5f * float(kNLat - 1))),
                                  0, kNLat - 1);
        const int i0 = std::clamp(int(std::round((pk.lon[static_cast<std::size_t>(p)] + 1.f) * 0.5f * float(kNLon - 1))),
                                  0, kNLon - 1);
        const float cosL = std::max(0.18f, std::cos(pk.lat[static_cast<std::size_t>(p)] * kLatScale));
        const int rLon = std::min(kNLon / 2,
                                  int(std::ceil(thetaCut / ((2.f * kPi / float(kNLon - 1)) * cosL))) + 1);
        const int jMin = std::max(0, j0 - rLat);
        const int jMax = std::min(kNLat - 1, j0 + rLat);
        const bool fullRing = (2 * rLon + 1 >= kNLon);

        const int before = int(m_fineKernCell.size());
        for (int j = jMin; j <= jMax; ++j) {
            const int row = j * kNLon;
            if (fullRing) {
                for (int i = 0; i < kNLon; ++i) {
                    const int g = row + i;
                    const float d = ux * m_vFine[static_cast<std::size_t>(g) * 3 + 0] +
                                    uy * m_vFine[static_cast<std::size_t>(g) * 3 + 1] +
                                    uz * m_vFine[static_cast<std::size_t>(g) * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.015f) {
                            m_fineKernCell.push_back(g);
                            m_fineKernW.push_back(w);
                            m_fineKernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            } else {
                for (int di = -rLon; di <= rLon; ++di) {
                    const int i = (i0 + di + kNLon) % kNLon;
                    const int g = row + i;
                    const float d = ux * m_vFine[static_cast<std::size_t>(g) * 3 + 0] +
                                    uy * m_vFine[static_cast<std::size_t>(g) * 3 + 1] +
                                    uz * m_vFine[static_cast<std::size_t>(g) * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.015f) {
                            m_fineKernCell.push_back(g);
                            m_fineKernW.push_back(w);
                            m_fineKernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            }
        }
        if (int(m_fineKernCell.size()) == before) {
            const int g = j0 * kNLon + i0;
            m_fineKernCell.push_back(g);
            m_fineKernW.push_back(1.f);
            m_fineKernDen[static_cast<std::size_t>(g)] += 1.f;
        }
    }
    m_fineKernOff[static_cast<std::size_t>(C)] = int(m_fineKernCell.size());
}

void XenobraneFlightItem::evalFineField(const std::vector<float> &weights,
                                        std::vector<float> &outFine) const {
    if (!m_pack || m_fineKernOff.empty()) return;
    const int C = m_pack->numConcepts;
    outFine.assign(kNGrid, 0.f);
    std::vector<float> peakMax(kNGrid, 0.f);

    for (int p = 0; p < C; ++p) {
        const float wp = weights[static_cast<std::size_t>(p)];
        if (wp <= 1e-4f) continue;
        const int a = m_fineKernOff[static_cast<std::size_t>(p)];
        const int b = m_fineKernOff[static_cast<std::size_t>(p + 1)];
        for (int m = a; m < b; ++m) {
            const auto g = static_cast<std::size_t>(m_fineKernCell[static_cast<std::size_t>(m)]);
            const float contrib = m_fineKernW[static_cast<std::size_t>(m)] * wp;
            outFine[g] += contrib;
            if (contrib > peakMax[g]) peakMax[g] = contrib;
        }
    }

    // Peak-preserving max-vs-mean blend controlled by terrainDetail:
    // At low detail -> smooth density-weighted mean continents;
    // At high detail -> preserves crisp individual concept mountains & ridges even at C = 10,000!
    const float maxBlend = clampf(float(m_terrainDetail) * 0.76f, 0.f, 0.78f);
    float mx = 1e-5f;
    for (int g = 0; g < kNGrid; ++g) {
        const auto gs = static_cast<std::size_t>(g);
        const float meanV = outFine[gs] / (m_fineKernDen[gs] + 0.06f);
        const float v = (1.f - maxBlend) * meanV + maxBlend * peakMax[gs];
        outFine[gs] = v;
        if (v > mx) mx = v;
    }
    const float inv = 1.f / std::max(0.18f, mx);
    for (int g = 0; g < kNGrid; ++g) {
        outFine[static_cast<std::size_t>(g)] = std::min(1.08f, outFine[static_cast<std::size_t>(g)] * inv);
    }
}

void XenobraneFlightItem::evalZ64ToFine(const float *z64, std::vector<float> &outFine,
                                        bool captureResAndTop10) {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;

    if (!captureResAndTop10) {
        if (static_cast<int>(m_tmpSims.size()) != C) m_tmpSims.resize(static_cast<std::size_t>(C));
        if (static_cast<int>(m_tmpRes.size()) != C) m_tmpRes.resize(static_cast<std::size_t>(C));
    }
    float *simsPtr = captureResAndTop10 ? m_rawSims.data() : m_tmpSims.data();
    float *resPtr = captureResAndTop10 ? m_curRes.data() : m_tmpRes.data();

    float meanR = 0.f;
    for (int i = 0; i < C; ++i) {
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(i) * 64;
        float dot = 0.f;
        for (int k = 0; k < 64; ++k) dot += u[k] * z64[k];
        simsPtr[i] = dot;
        meanR += dot;
    }
    meanR /= float(C);

    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, simsPtr[i] - meanR);
        resPtr[i] = ex;
        if (ex > maxEx) maxEx = ex;
    }
    const float invE = 1.f / maxEx;
    const float pExp = 1.35f + 1.25f * float(std::clamp(m_terrainDetail, 0.0, 1.0));
    for (int i = 0; i < C; ++i) {
        const float v = resPtr[i];
        if (v > 1e-5f) {
            const float u = v * invE;
            resPtr[i] = std::pow(u, pExp);
        } else {
            resPtr[i] = 0.f;
        }
    }

    ensureFineSparseKernel(activeFineKernelDeg());
    if (captureResAndTop10) {
        evalFineField(m_curRes, outFine);
        const int Ktop = std::min(10, C);
        std::array<int, 10> topI{};
        std::array<float, 10> topV;
        topV.fill(-9.f);
        for (int i = 0; i < C; ++i) {
            const float v = m_rawSims[static_cast<std::size_t>(i)];
            if (v > topV[static_cast<std::size_t>(Ktop - 1)]) {
                int pos = Ktop - 1;
                while (pos > 0 && v > topV[static_cast<std::size_t>(pos - 1)]) {
                    topV[static_cast<std::size_t>(pos)] = topV[static_cast<std::size_t>(pos - 1)];
                    topI[static_cast<std::size_t>(pos)] = topI[static_cast<std::size_t>(pos - 1)];
                    --pos;
                }
                topV[static_cast<std::size_t>(pos)] = v;
                topI[static_cast<std::size_t>(pos)] = i;
            }
        }
        m_top10.assign(topI.begin(), topI.begin() + Ktop);
    } else {
        evalFineField(m_tmpRes, outFine);
    }
}

void XenobraneFlightItem::evalCoarseField(const std::vector<float> &weights,
                                          std::vector<float> &outCoarse) const {
    if (!m_pack || m_kernOff.empty()) return;
    const int C = m_pack->numConcepts;
    outCoarse.assign(kCoarseGrid, 0.f);
    for (int p = 0; p < C; ++p) {
        const float wp = weights[static_cast<std::size_t>(p)];
        if (wp <= 1e-4f) continue;
        const int a = m_kernOff[static_cast<std::size_t>(p)];
        const int b = m_kernOff[static_cast<std::size_t>(p + 1)];
        for (int m = a; m < b; ++m) {
            outCoarse[static_cast<std::size_t>(m_kernCell[static_cast<std::size_t>(m)])] +=
                m_kernW[static_cast<std::size_t>(m)] * wp;
        }
    }
    float mx = 1e-5f;
    for (int g = 0; g < kCoarseGrid; ++g) {
        const float v = outCoarse[static_cast<std::size_t>(g)] / (m_kernDen[static_cast<std::size_t>(g)] + 0.08f);
        outCoarse[static_cast<std::size_t>(g)] = v;
        if (v > mx) mx = v;
    }
    const float inv = 1.f / std::max(0.22f, mx);
    for (int g = 0; g < kCoarseGrid; ++g) {
        outCoarse[static_cast<std::size_t>(g)] = std::min(1.08f, outCoarse[static_cast<std::size_t>(g)] * inv);
    }
}

void XenobraneFlightItem::evalZ64ToCoarse(const float *z64, std::vector<float> &outCoarse,
                                          bool captureResAndTop10) {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;

    if (!captureResAndTop10) {
        if (static_cast<int>(m_tmpSims.size()) != C) m_tmpSims.resize(static_cast<std::size_t>(C));
        if (static_cast<int>(m_tmpRes.size()) != C) m_tmpRes.resize(static_cast<std::size_t>(C));
    }
    float *simsPtr = captureResAndTop10 ? m_rawSims.data() : m_tmpSims.data();
    float *resPtr = captureResAndTop10 ? m_curRes.data() : m_tmpRes.data();

    float meanR = 0.f;
    for (int i = 0; i < C; ++i) {
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(i) * 64;
        float dot = 0.f;
        for (int k = 0; k < 64; ++k) dot += u[k] * z64[k];
        simsPtr[i] = dot;
        meanR += dot;
    }
    meanR /= float(C);

    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, simsPtr[i] - meanR);
        resPtr[i] = ex;
        if (ex > maxEx) maxEx = ex;
    }
    const float invE = 1.f / maxEx;
    for (int i = 0; i < C; ++i) {
        const float v = resPtr[i];
        if (v > 1e-5f) {
            const float u = v * invE;
            resPtr[i] = u * std::sqrt(u);
        } else {
            resPtr[i] = 0.f;
        }
    }

    if (captureResAndTop10) {
        evalCoarseField(m_curRes, outCoarse);
        const int Ktop = std::min(10, C);
        std::array<int, 10> topI{};
        std::array<float, 10> topV;
        topV.fill(-9.f);
        for (int i = 0; i < C; ++i) {
            const float v = m_rawSims[static_cast<std::size_t>(i)];
            if (v > topV[static_cast<std::size_t>(Ktop - 1)]) {
                int pos = Ktop - 1;
                while (pos > 0 && v > topV[static_cast<std::size_t>(pos - 1)]) {
                    topV[static_cast<std::size_t>(pos)] = topV[static_cast<std::size_t>(pos - 1)];
                    topI[static_cast<std::size_t>(pos)] = topI[static_cast<std::size_t>(pos - 1)];
                    --pos;
                }
                topV[static_cast<std::size_t>(pos)] = v;
                topI[static_cast<std::size_t>(pos)] = i;
            }
        }
        m_top10.assign(topI.begin(), topI.begin() + Ktop);
    } else {
        evalCoarseField(m_tmpRes, outCoarse);
    }
}

void XenobraneFlightItem::sampleZ64(double tVal, double lVal, float outZ[64]) const {
    const int nT = static_cast<int>(m_steps.size());
    const int nL = m_pack ? m_pack->numTaps : 1;
    const double ct = std::clamp(tVal, 0.0, double(std::max(0, nT - 1)));
    const double cl = std::clamp(lVal, 0.0, double(std::max(0, nL - 1)));

    const int t0 = std::clamp(int(std::floor(ct)), 0, nT - 1);
    const int t1 = std::min(nT - 1, t0 + 1);
    const float ut = float(ct - double(t0));

    const int d0 = std::clamp(int(std::floor(cl)), 0, nL - 1);
    const int d1 = std::min(nL - 1, d0 + 1);
    const float ud = float(cl - double(d0));

    float sq = 0.f;
    for (int k = 0; k < 64; ++k) {
        const float v0 = m_steps[static_cast<std::size_t>(t0)].emaZ[static_cast<std::size_t>(d0)][k] * (1.f - ut) +
                         m_steps[static_cast<std::size_t>(t1)].emaZ[static_cast<std::size_t>(d0)][k] * ut;
        const float v1 = m_steps[static_cast<std::size_t>(t0)].emaZ[static_cast<std::size_t>(d1)][k] * (1.f - ut) +
                         m_steps[static_cast<std::size_t>(t1)].emaZ[static_cast<std::size_t>(d1)][k] * ut;
        const float v = v0 * (1.f - ud) + v1 * ud;
        outZ[k] = v;
        sq += v * v;
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
    for (int k = 0; k < 64; ++k) outZ[k] *= inv;
}

void XenobraneFlightItem::rebuildCanopyGrid() {
    if (!m_pack) return;
    ensureSparseKernel(float(m_fmriSharpness));
    evalCoarseField(m_pack->canopyH, m_coarseCan);
    ensureFineSparseKernel(activeFineKernelDeg());
    evalFineField(m_pack->canopyH, m_curZCan);
    float mx = 1e-6f;
    for (float v : m_curZCan) mx = std::max(mx, v);
    const float inv = 1.f / (mx + 1e-8f);
    for (float &v : m_curZCan) v *= inv;
    m_canopyDirty = false;
}

float XenobraneFlightItem::sampleGrid(const std::vector<float> &grid, float lonN, float latN) const {
    const float fx = clampf(((lonN + 1.f) * 0.5f) * float(kNLon - 1), 0.f, float(kNLon) - 1.0001f);
    const float fy = clampf(((latN + 1.f) * 0.5f) * float(kNLat - 1), 0.f, float(kNLat) - 1.0001f);
    const int x0 = int(fx), y0 = int(fy);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const int i00 = y0 * kNLon + x0;
    return (1.f - ty) * ((1.f - tx) * grid[static_cast<std::size_t>(i00)] +
                         tx * grid[static_cast<std::size_t>(i00 + 1)]) +
           ty * ((1.f - tx) * grid[static_cast<std::size_t>(i00 + kNLon)] +
                 tx * grid[static_cast<std::size_t>(i00 + kNLon + 1)]);
}

void XenobraneFlightItem::computeAttractorFromZ(const float *z64, float out3[3]) const {
    if (!m_pack) {
        out3[0] = 1.f; out3[1] = 0.f; out3[2] = 0.f;
        return;
    }
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int nScan = m_attrLandmarks.empty() ? C : static_cast<int>(m_attrLandmarks.size());
    const int Ktop = std::min(10, nScan);
    int topIdx[10]{};
    float topVal[10];
    for (int m = 0; m < 10; ++m) topVal[m] = -9.f;

    for (int j = 0; j < nScan; ++j) {
        const int i = m_attrLandmarks.empty() ? j : m_attrLandmarks[static_cast<std::size_t>(j)];
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(i) * 64;
        float dot = 0.f;
        for (int k = 0; k < 64; ++k) dot += u[k] * z64[k];
        if (dot > topVal[Ktop - 1]) {
            int pos = Ktop - 1;
            while (pos > 0 && dot > topVal[pos - 1]) {
                topVal[pos] = topVal[pos - 1];
                topIdx[pos] = topIdx[pos - 1];
                --pos;
            }
            topVal[pos] = dot;
            topIdx[pos] = i;
        }
    }

    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int m = 0; m < Ktop; ++m) {
        const float w = std::exp((topVal[m] - topVal[0]) * 12.f);
        const int id = topIdx[m];
        sx += w * pk.cU3[static_cast<std::size_t>(id) * 3 + 0];
        sy += w * pk.cU3[static_cast<std::size_t>(id) * 3 + 1];
        sz += w * pk.cU3[static_cast<std::size_t>(id) * 3 + 2];
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sx * sx + sy * sy + sz * sz));
    out3[0] = sx * inv;
    out3[1] = sy * inv;
    out3[2] = sz * inv;
}

void XenobraneFlightItem::ingestLiveTap(const std::vector<float> &tapsNxH, int inNumTaps,
                                        int hiddenDim, int tokenId, const QString &tokText,
                                        int pos, bool inThinking, bool isPrefill) {
    if (!m_pack || hiddenDim != m_pack->hiddenDim || inNumTaps <= 0 ||
        static_cast<int>(tapsNxH.size()) < inNumTaps * hiddenDim) {
        return;
    }

    if (pos <= m_lastIngestedPos && m_steps.size() > 1) {
        clearPeakDecodeState();
        m_steps.clear();
        m_playT = 0.0;
        if (!m_ghostRibbon.empty() || m_branchStepIdx >= 0) {
            m_ghostRibbon.clear();
            m_branchStepIdx = -1;
            m_branchSummary.clear();
            emit sculptChanged();
        }
    }
    m_lastIngestedPos = pos;

    const auto &pk = *m_pack;
    const int H = pk.hiddenDim;
    const int NT = pk.numTaps;
    const float beta = float(m_emaBeta);

    // Pre-normalize incoming taps once for fast exact plucking OR smooth inter-layer interpolation
    std::vector<float> inUnit(static_cast<std::size_t>(inNumTaps) * H);
    for (int s = 0; s < inNumTaps; ++s) {
        const float *src = tapsNxH.data() + static_cast<std::size_t>(s) * H;
        float *dst = inUnit.data() + static_cast<std::size_t>(s) * H;
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) {
            const float v = std::isfinite(src[i]) ? src[i] : 0.f;
            dst[i] = v;
            n2 += double(v) * double(v);
        }
        const float invN = 1.f / std::max(1e-8f, float(std::sqrt(n2)));
        for (int i = 0; i < H; ++i) dst[i] *= invN;
    }

    // Check whether incoming stream is a full-model layer array (e.g. 40-layer IXEN) whose
    // indices match pk.tapBlocks directly!
    bool canPluckExactBlocks = (inNumTaps >= NT);
    if (canPluckExactBlocks) {
        for (int d = 0; d < NT; ++d) {
            const int blk = pk.tapBlocks[static_cast<std::size_t>(d)];
            if (blk < 0 || blk >= inNumTaps) {
                canPluckExactBlocks = false;
                break;
            }
        }
    }

    FlightStep step;
    step.seq = m_nextStepSeq++;
    step.tokenId = tokenId;
    step.tokText = tokText.isEmpty() ? QString("#%1").arg(tokenId) : tokText;
    step.pos = pos;
    step.inThinking = inThinking;
    step.isPrefill = isPrefill;
    step.rawZ.resize(static_cast<std::size_t>(NT));
    step.emaZ.resize(static_cast<std::size_t>(NT));
    step.pos3.resize(static_cast<std::size_t>(NT));
    step.rawH16.resize(static_cast<std::size_t>(NT));

    std::vector<float> hCentered(static_cast<std::size_t>(H));
    for (int d = 0; d < NT; ++d) {
        const auto ds = static_cast<std::size_t>(d);
        const float *muX = pk.muX.data() + ds * H;
        auto &h16 = step.rawH16[ds];
        h16.resize(static_cast<std::size_t>(H));

        if (inNumTaps == NT) {
            const float *u = inUnit.data() + ds * H;
            for (int i = 0; i < H; ++i) {
                h16[static_cast<std::size_t>(i)] = f32ToF16Bits(u[i]);
                hCentered[static_cast<std::size_t>(i)] = u[i] - muX[i];
            }
        } else if (canPluckExactBlocks) {
            const int blk = pk.tapBlocks[ds];
            const float *u = inUnit.data() + static_cast<std::size_t>(blk) * H;
            for (int i = 0; i < H; ++i) {
                h16[static_cast<std::size_t>(i)] = f32ToF16Bits(u[i]);
                hCentered[static_cast<std::size_t>(i)] = u[i] - muX[i];
            }
        } else {
            // Smooth fractional depth interpolation when pack has more layers than legacy 4-tap ITAP
            const float fPos = (NT > 1)
                                   ? float(d) * float(inNumTaps - 1) / float(NT - 1)
                                   : 0.f;
            const int s0 = std::clamp(int(std::floor(fPos)), 0, inNumTaps - 1);
            const int s1 = std::min(inNumTaps - 1, s0 + 1);
            const float alpha = fPos - float(s0);
            const float *u0 = inUnit.data() + static_cast<std::size_t>(s0) * H;
            const float *u1 = inUnit.data() + static_cast<std::size_t>(s1) * H;
            double n2 = 0.0;
            for (int i = 0; i < H; ++i) {
                const float v = u0[i] * (1.f - alpha) + u1[i] * alpha;
                hCentered[static_cast<std::size_t>(i)] = v;
                n2 += double(v) * double(v);
            }
            const float inv = 1.f / std::max(1e-8f, float(std::sqrt(n2)));
            for (int i = 0; i < H; ++i) {
                const float hu = hCentered[static_cast<std::size_t>(i)] * inv;
                h16[static_cast<std::size_t>(i)] = f32ToF16Bits(hu);
                hCentered[static_cast<std::size_t>(i)] = hu - muX[i];
            }
        }

        const float *wPk = pk.wPk.data() + ds * H * 64;
        const float *muT = pk.muT.data() + ds * 64;
        float z[64];
        for (int k = 0; k < 64; ++k) z[k] = muT[k];
        for (int i = 0; i < H; ++i) {
            const float x = hCentered[static_cast<std::size_t>(i)];
            const float *wRow = wPk + static_cast<std::size_t>(i) * 64;
            for (int k = 0; k < 64; ++k) z[k] += x * wRow[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < 64; ++k) zSq += z[k] * z[k];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < 64; ++k) step.rawZ[ds][k] = z[k] * invZ;

        if (m_steps.empty() || beta < 0.01f || static_cast<int>(m_steps.back().emaZ.size()) != NT) {
            step.emaZ[ds] = step.rawZ[ds];
        } else {
            const auto &prev = m_steps.back().emaZ[ds];
            float eSq = 0.f;
            for (int k = 0; k < 64; ++k) {
                const float v = beta * prev[k] + (1.f - beta) * step.rawZ[ds][k];
                step.emaZ[ds][k] = v;
                eSq += v * v;
            }
            const float invE = 1.f / std::max(1e-8f, std::sqrt(eSq));
            for (int k = 0; k < 64; ++k) step.emaZ[ds][k] *= invE;
        }
        computeAttractorFromZ(step.emaZ[ds].data(), step.pos3[ds].data());
    }

    m_steps.push_back(std::move(step));
    if (static_cast<int>(m_steps.size()) > kMaxSteps) {
        m_steps.pop_front();
        m_playT = std::max(0.0, m_playT - 1.0);
        if (m_branchStepIdx > 0) {
            --m_branchStepIdx;
        } else if (m_branchStepIdx == 0) {
            m_ghostRibbon.clear();
            m_branchStepIdx = -1;
            m_branchSummary.clear();
            emit sculptChanged();
        }
    }

    // Coalesce expensive 10K-concept kernel sync + 120-item QML token ribbon rebuilds during 70+ tok/s streaming!
    // When reviewing an earlier token (!m_liveFollow), NEVER re-rasterize the 3D terrain on background token arrivals.
    const bool firstStep = (m_steps.size() == 1);
    if (m_steps.size() <= 2 || !m_lastTokenListTimer.isValid() || m_lastTokenListTimer.elapsed() >= 220) {
        m_tokenListDirty = false;
        rebuildTokenList();
    } else {
        m_tokenListDirty = true;
    }

    if (m_liveFollow && !m_playingFlight) {
        m_playT = double(m_steps.size() - 1);
        if (firstStep || !m_lastFrameSyncTimer.isValid() || m_lastFrameSyncTimer.elapsed() >= 65) {
            m_liveFrameDirty = false;
            syncFrame(true);
            update();
        } else {
            m_liveFrameDirty = true;
        }
    } else if (firstStep) {
        syncFrame(true);
        update();
    }
}

void XenobraneFlightItem::rebuildAllEma() {
    if (!m_pack || m_steps.empty()) return;
    const int NT = m_pack->numTaps;
    const float beta = float(m_emaBeta);
    for (std::size_t t = 0; t < m_steps.size(); ++t) {
        for (int d = 0; d < NT; ++d) {
            const auto ds = static_cast<std::size_t>(d);
            if (t == 0 || beta < 0.01f) {
                m_steps[t].emaZ[ds] = m_steps[t].rawZ[ds];
            } else {
                const auto &prev = m_steps[t - 1].emaZ[ds];
                float eSq = 0.f;
                for (int k = 0; k < 64; ++k) {
                    const float v = beta * prev[k] + (1.f - beta) * m_steps[t].rawZ[ds][k];
                    m_steps[t].emaZ[ds][k] = v;
                    eSq += v * v;
                }
                const float invE = 1.f / std::max(1e-8f, std::sqrt(eSq));
                for (int k = 0; k < 64; ++k) m_steps[t].emaZ[ds][k] *= invE;
            }
            computeAttractorFromZ(m_steps[t].emaZ[ds].data(), m_steps[t].pos3[ds].data());
        }
    }
}

void XenobraneFlightItem::rebuildTokenList() {
    QVariantList list;
    const int n = static_cast<int>(m_steps.size());
    const int start = std::max(0, n - 120);
    list.reserve(n - start);
    for (int i = start; i < n; ++i) {
        QVariantMap m;
        m["idx"] = i;
        m["tok"] = cleanTokChip(m_steps[static_cast<std::size_t>(i)].tokText);
        m["thinking"] = m_steps[static_cast<std::size_t>(i)].inThinking;
        m["prefill"] = m_steps[static_cast<std::size_t>(i)].isPrefill;
        list.push_back(m);
    }
    m_flightTokens = list;
    m_lastTokenListTimer.restart();
    emit flightTokensChanged();
}

void XenobraneFlightItem::syncFrame(bool forceUi) {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int NT = pk.numTaps;
    const float gap = effectiveStackGap();

    if (m_canopyDirty) rebuildCanopyGrid();
    ensureSparseKernel(float(m_fmriSharpness));

    m_depthT = std::clamp(m_depthT, 0.0, double(std::max(0, NT - 1)));
    const int dRnd = std::clamp(int(std::round(m_depthT)), 0, NT - 1);
    const QString dLbl = (dRnd < pk.tapLabels.size()) ? pk.tapLabels[dRnd] : QString("D%1").arg(dRnd);

    // Helper: pick which ghost layer indices to display in Full Stack mode (all layers if NT <= 14,
    // or ~14 clean representative slices spanning 0..NT-1 + immediate neighbors around depthT!)
    auto pickFullStackIndices = [&]() -> std::vector<int> {
        std::set<int> sel;
        if (NT <= 14) {
            for (int li = 0; li < NT; ++li) sel.insert(li);
        } else {
            sel.insert(0);
            sel.insert(NT - 1);
            for (int d = -2; d <= 2; ++d) {
                const int nb = std::clamp(dRnd + d, 0, NT - 1);
                sel.insert(nb);
            }
            const int targetSlices = 12;
            for (int s = 0; s < targetSlices; ++s) {
                const int li = int(std::round(double(s) * double(NT - 1) / double(targetSlices - 1)));
                sel.insert(std::clamp(li, 0, NT - 1));
            }
        }
        return std::vector<int>(sel.begin(), sel.end());
    };

    m_activeGhosts.clear();

    if (m_steps.empty()) {
        for (int g = 0; g < kNGrid; ++g) {
            m_curZAct[static_cast<std::size_t>(g)] = m_curZCan[static_cast<std::size_t>(g)] * 0.50f;
        }
        // Live 0 ms terrain sculpt preview even while idle (for setting up global LOCK excitations/ablations!)
        if (m_sculptPreviewActive && !m_sculptPins.empty()) {
            const float invSig2 = 1.f / (2.f * 0.14f * 0.14f);
            for (const auto &pin : m_sculptPins) {
                if (std::abs(pin.strength) < 0.03f) continue;
                const float s = clampf(pin.strength, float(kSculptMinStrength), float(kSculptMaxStrength));
                const float amp = (s > 0.f) ? (0.24f * s) : (0.18f * s);
                for (int j = 0; j < kNLat; ++j) {
                    const float latN = -1.f + (2.f * float(j)) / float(kNLat - 1);
                    const float dLat = latN - pin.lat;
                    const float dLat2 = dLat * dLat;
                    if (dLat2 > 0.25f) continue;
                    const int row = j * kNLon;
                    for (int i = 0; i < kNLon; ++i) {
                        const float lonN = -1.f + (2.f * float(i)) / float(kNLon - 1);
                        float dLon = std::abs(lonN - pin.lon);
                        if (dLon > 1.f) dLon = 2.f - dLon;
                        const float d2 = dLon * dLon + dLat2;
                        if (d2 > 0.25f) continue;
                        const float bump = amp * std::exp(-d2 * invSig2);
                        m_curZAct[static_cast<std::size_t>(row + i)] =
                            clampf(m_curZAct[static_cast<std::size_t>(row + i)] + bump, 0.f, 1.08f);
                    }
                }
            }
        }
        if (NT > 1) {
            auto makePreviewGhost = [&](int li, float yOff, int cr, int cg, int cb, int alpha) {
                GhostBrane gb;
                gb.coarseH.resize(kCoarseGrid);
                const float scale = 0.45f + 0.25f * float(li) / float(std::max(1, NT - 1));
                for (int g = 0; g < kCoarseGrid; ++g) {
                    gb.coarseH[static_cast<std::size_t>(g)] = m_coarseCan[static_cast<std::size_t>(g)] * scale;
                }
                gb.yOff = yOff;
                gb.hScale = kGhostHScale;
                gb.cr = cr; gb.cg = cg; gb.cb = cb; gb.alpha = alpha;
                gb.layerIdx = li;
                gb.label = pk.tapLabels[li];
                m_activeGhosts.push_back(std::move(gb));
            };
            if (m_fullStack) {
                for (int li : pickFullStackIndices()) {
                    const float diff = float(li) - float(m_depthT);
                    if (std::abs(diff) < 0.20f) continue;
                    const bool isUp = diff > 0.f;
                    const float distNorm = std::abs(diff) / float(std::max(1, NT - 1));
                    const float fade = std::max(0.28f, 0.66f - distNorm * 0.34f);
                    makePreviewGhost(li, diff * gap,
                                     isUp ? int(178 + 42 * distNorm) : int(218 - 44 * distNorm),
                                     isUp ? int(152 + 38 * distNorm) : int(76 - 26 * distNorm),
                                     isUp ? 254 : int(234 - 58 * distNorm),
                                     int(fade * 255.f));
                }
            } else if (m_showAdjGhosts) {
                if (m_depthT > 0.05) {
                    const int lDn = std::max(0, int(std::round(m_depthT - 1.0)));
                    const float fade = std::min(1.f, float(m_depthT)) * 0.52f;
                    makePreviewGhost(lDn, -gap, 217, 70, 239, int(fade * 255.f));
                }
                if (m_depthT < double(NT - 1) - 0.05) {
                    const int lUp = std::min(NT - 1, int(std::round(m_depthT + 1.0)));
                    const float fade = std::min(1.f, float(NT - 1) - float(m_depthT)) * 0.56f;
                    makePreviewGhost(lUp, +gap, 196, 181, 253, int(fade * 255.f));
                }
            }
        }

        m_top10.clear();
        m_topConcepts.clear();
        m_hudTitle = QString("%1 · %2 concepts · %3L")
                         .arg(pk.isLiveFit ? "Live PK" : "Cached PK")
                         .arg(pk.numConcepts)
                         .arg(NT);
        m_stepLabel = compactLayerLabel(dLbl);
        m_fbDirty = true;
        m_lastFrameSyncTimer.restart();
        if (forceUi) emit flightChanged();
        return;
    }

    const int nT = static_cast<int>(m_steps.size());
    const double clampedT = std::clamp(m_playT, 0.0, double(nT - 1));
    const double clampedD = std::clamp(m_depthT, 0.0, double(std::max(0, NT - 1)));

    const int t0 = std::clamp(int(std::floor(clampedT)), 0, nT - 1);
    const int t1 = std::min(nT - 1, t0 + 1);
    const float ut = float(clampedT - double(t0));

    const int d0 = std::clamp(int(std::floor(clampedD)), 0, NT - 1);
    const int d1 = std::min(NT - 1, d0 + 1);
    const float ud = float(clampedD - double(d0));

    // 1. Active scrubbed layer L(depthT) -> sparse 64x32 + bicubic 120x60 solid 3D fMRI brane
    float curZ[64];
    if (m_spatialProbeActive) {
        std::memcpy(curZ, m_spatialProbeZ64.data(), sizeof(curZ));
    } else {
        sampleZ64(clampedT, clampedD, curZ);
    }
    if (m_sculptPreviewActive && !m_sculptPins.empty()) {
        for (const auto &pin : m_sculptPins) {
            if (std::abs(pin.strength) < 0.03f) continue;
            const float s = clampf(pin.strength, float(kSculptMinStrength), float(kSculptMaxStrength));
            if (s > 0.f) {
                const float w = 0.25f * s;
                for (int k = 0; k < 64; ++k) curZ[k] += w * pin.z64[static_cast<std::size_t>(k)];
            } else {
                float dot = 0.f;
                for (int k = 0; k < 64; ++k) dot += curZ[k] * pin.z64[static_cast<std::size_t>(k)];
                const float beta = clampf(-s, 0.f, 1.85f);
                const float proj = std::max(0.f, dot) * beta + 0.14f * (-s);
                for (int k = 0; k < 64; ++k) curZ[k] -= proj * pin.z64[static_cast<std::size_t>(k)];
            }
        }
        float zSq = 0.f;
        for (int k = 0; k < 64; ++k) zSq += curZ[k] * curZ[k];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < 64; ++k) curZ[k] *= invZ;
    }
    // Direct high-resolution 120x60 active brane evaluation (zero bicubic smear, full Detail slider control!)
    evalZ64ToFine(curZ, m_curZAct, true);

    // 2. Adjacent Moving Ghost Branes (L-1 below, L+1 above) OR Full Exploded Cortical Stack!
    if (NT > 1) {
        float ghostZ[64];
        if (m_fullStack) {
            for (int li : pickFullStackIndices()) {
                const float diff = float(li) - float(clampedD);
                if (std::abs(diff) < 0.20f) continue;
                GhostBrane gb;
                sampleZ64(clampedT, double(li), ghostZ);
                evalZ64ToCoarse(ghostZ, gb.coarseH, false);
                const bool isUp = diff > 0.f;
                const float distNorm = std::abs(diff) / float(std::max(1, NT - 1));
                const float fade = std::max(0.30f, 0.74f - distNorm * 0.36f);
                gb.yOff = diff * gap;
                gb.hScale = kGhostHScale;
                gb.cr = isUp ? int(178 + 42 * distNorm) : int(218 - 44 * distNorm);
                gb.cg = isUp ? int(152 + 38 * distNorm) : int(76 - 26 * distNorm);
                gb.cb = isUp ? 254 : int(234 - 58 * distNorm);
                gb.alpha = int(fade * 255.f);
                gb.layerIdx = li;
                gb.label = pk.tapLabels[li];
                m_activeGhosts.push_back(std::move(gb));
            }
        } else if (m_showAdjGhosts) {
            if (clampedD > 0.05) {
                const double lDn = std::max(0.0, clampedD - 1.0);
                const float fadeDn = std::min(1.f, float(clampedD)) * 0.64f;
                GhostBrane gb;
                sampleZ64(clampedT, lDn, ghostZ);
                evalZ64ToCoarse(ghostZ, gb.coarseH, false);
                gb.yOff = -gap;
                gb.hScale = kGhostHScale;
                gb.cr = 217; gb.cg = 70; gb.cb = 239;
                gb.alpha = int(fadeDn * 255.f);
                gb.layerIdx = std::clamp(int(std::round(lDn)), 0, NT - 1);
                gb.label = pk.tapLabels[gb.layerIdx];
                m_activeGhosts.push_back(std::move(gb));
            }
            if (clampedD < double(NT - 1) - 0.05) {
                const double lUp = std::min(double(NT - 1), clampedD + 1.0);
                const float fadeUp = std::min(1.f, float(NT - 1) - float(clampedD)) * 0.68f;
                GhostBrane gb;
                sampleZ64(clampedT, lUp, ghostZ);
                evalZ64ToCoarse(ghostZ, gb.coarseH, false);
                gb.yOff = +gap;
                gb.hScale = kGhostHScale;
                gb.cr = 196; gb.cg = 181; gb.cb = 253;
                gb.alpha = int(fadeUp * 255.f);
                gb.layerIdx = std::clamp(int(std::round(lUp)), 0, NT - 1);
                gb.label = pk.tapLabels[gb.layerIdx];
                m_activeGhosts.push_back(std::move(gb));
            }
        }
    }

    // Sort ghosts bottom-to-top by yOff for clean painter's order
    std::sort(m_activeGhosts.begin(), m_activeGhosts.end(),
              [](const GhostBrane &a, const GhostBrane &b) { return a.yOff < b.yOff; });

    // Bilinear beacon position
    float bx = 0.f, by = 0.f, bz = 0.f;
    for (int a = 0; a < 3; ++a) {
        const float v0 = m_steps[static_cast<std::size_t>(t0)].pos3[static_cast<std::size_t>(d0)][a] * (1.f - ut) +
                         m_steps[static_cast<std::size_t>(t1)].pos3[static_cast<std::size_t>(d0)][a] * ut;
        const float v1 = m_steps[static_cast<std::size_t>(t0)].pos3[static_cast<std::size_t>(d1)][a] * (1.f - ut) +
                         m_steps[static_cast<std::size_t>(t1)].pos3[static_cast<std::size_t>(d1)][a] * ut;
        const float v = v0 * (1.f - ud) + v1 * ud;
        if (a == 0) bx = v; else if (a == 1) by = v; else bz = v;
    }
    const float bInv = 1.f / std::max(1e-8f, std::sqrt(bx * bx + by * by + bz * bz));
    m_curBeaconU3 = {bx * bInv, by * bInv, bz * bInv};

    // Top-10 Live Neuralese Mind Reader
    QVariantList topList;
    if (!m_top10.empty()) {
        const float denom = std::max(0.25f, m_rawSims[static_cast<std::size_t>(m_top10[0])]);
        for (int rank = 0; rank < static_cast<int>(m_top10.size()); ++rank) {
            const int id = m_top10[static_cast<std::size_t>(rank)];
            const float v = m_rawSims[static_cast<std::size_t>(id)];
            const auto &cm = pk.concepts[static_cast<std::size_t>(id)];
            const QString domCol = (cm.domainIdx >= 0 && cm.domainIdx < int(pk.domains.size()))
                                       ? pk.domains[static_cast<std::size_t>(cm.domainIdx)].color.name()
                                       : (rank < 3 ? "#e879f9" : (rank < 6 ? "#c084fc" : "#a78bfa"));
            QVariantMap m;
            m["id"] = id;
            m["rank"] = rank + 1;
            m["name"] = cm.name;
            m["domain"] = cm.domain;
            m["cos"] = double(v);
            m["pct"] = double(clampf(v / denom, 0.04f, 1.0f));
            m["color"] = domCol;
            topList.push_back(m);
        }
    }
    m_topConcepts = topList;

    const QString tokClean = cleanTokChip(m_steps[static_cast<std::size_t>(t0)].tokText);
    const QString shortLay = compactLayerLabel(dLbl);
    if (m_spatialProbeActive) {
        m_stepLabel = QString("SPATIAL · L%1").arg(m_spatialLayerIdx);
        if (!m_top10.empty()) {
            const int top0 = m_top10[0];
            m_hudTitle = QString("%1  →  %2")
                             .arg(m_spatialProbeLabel, pk.concepts[static_cast<std::size_t>(top0)].name);
        }
    } else {
        m_stepLabel = QString("%1/%2 · %3").arg(t0 + 1).arg(nT).arg(shortLay);
        if (!m_top10.empty()) {
            const int top0 = m_top10[0];
            m_hudTitle = QString("%1  →  %2")
                             .arg(tokClean, pk.concepts[static_cast<std::size_t>(top0)].name);
        }
    }

    m_fbDirty = true;
    m_lastFrameSyncTimer.restart();
    if (forceUi) emit flightChanged();
}

void XenobraneFlightItem::setWrapGlobe(bool v) {
    const double tgt = v ? 1.0 : 0.0;
    if (std::abs(m_wrapTarget - tgt) < 0.01) return;
    m_wrapTarget = tgt;
    if (v) {
        m_pitch = 0.26;
        m_zoom = 1.22;
        m_autoSpin = true;
    } else {
        m_yaw = -0.20;
        m_pitch = m_fullStack ? 0.26 : 0.46;
        m_zoom = m_fullStack ? 0.90 : 1.00;
        m_autoSpin = false;
    }
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneFlightItem::toggleWrapGlobe() { setWrapGlobe(!wrapGlobe()); }

void XenobraneFlightItem::setCameraPreset(const QString &preset) {
    if (preset == "iso" || preset == "panoramic") {
        m_yaw = -0.22; m_pitch = 0.72; m_zoom = 1.02;
    } else if (preset == "side_stack") {
        m_yaw = -0.18; m_pitch = 0.26; m_zoom = 0.92;
    } else if (preset == "top") {
        m_yaw = 0.0; m_pitch = 1.48; m_zoom = 1.04;
    } else {
        m_yaw = 0.0; m_pitch = 0.16; m_zoom = 1.12;
    }
    m_fbDirty = true;
    update();
}

void XenobraneFlightItem::setDepthT(double v) {
    const double maxD = double(std::max(0, numTaps() - 1));
    v = std::clamp(v, 0.0, maxD);
    if (std::abs(m_depthT - v) < 1e-4) return;
    m_depthT = v;
    if (m_sweepingLayers) m_sweepingLayers = false;
    if (m_playingOrbit) m_playingOrbit = false;
    syncFrame(true);
    update();
}

void XenobraneFlightItem::scrollLayer(double deltaSteps) {
    if (numTaps() <= 1) return;
    const double maxD = double(numTaps() - 1);
    const double next = std::clamp(m_depthT + deltaSteps, 0.0, maxD);
    setDepthT(next);
}

void XenobraneFlightItem::setEmaBeta(double v) {
    v = std::clamp(v, 0.0, 0.85);
    if (std::abs(m_emaBeta - v) < 1e-4) return;
    m_emaBeta = v;
    rebuildAllEma();
    syncFrame(true);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setFmriSharpness(double v) {
    v = std::clamp(v, 2.0, 22.0);
    if (std::abs(m_fmriSharpness - v) < 1e-4) return;
    m_fmriSharpness = v;
    m_canopyDirty = true;
    syncFrame(false);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setTerrainDetail(double v) {
    v = std::clamp(v, 0.0, 1.0);
    if (std::abs(m_terrainDetail - v) < 1e-4) return;
    m_terrainDetail = v;
    // Keep coarse ghost sharpness loosely harmonized while active 120x60 uses activeFineKernelDeg()
    m_fmriSharpness = double(clampf(activeFineKernelDeg() * 1.45f, 3.5f, 14.0f));
    m_canopyDirty = true;
    rebuildCanopyGrid();
    syncFrame(false);
    emit viewChanged();
    update();
}

double XenobraneFlightItem::activeTerrainPeakContrast() const {
    if (m_curZAct.empty()) return 0.0;
    double mx = 0.0;
    double sum = 0.0;
    for (float v : m_curZAct) {
        if (double(v) > mx) mx = double(v);
        sum += double(v);
    }
    const double mean = sum / double(m_curZAct.size());
    return mx / (mean + 1e-4);
}

void XenobraneFlightItem::setFlightSpeed(double v) {
    v = std::clamp(v, 0.2, 3.5);
    if (std::abs(m_flightSpeed - v) < 1e-4) return;
    m_flightSpeed = v;
    emit viewChanged();
}

void XenobraneFlightItem::setWireBoldness(double v) {
    v = std::clamp(v, 0.3, 3.5);
    if (std::abs(m_wireBoldness - v) < 1e-4) return;
    m_wireBoldness = v;
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setShowRibbon(bool v) { if (m_showRibbon != v) { m_showRibbon = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setShowOrbit(bool v) { if (m_showOrbit != v) { m_showOrbit = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setShowWire(bool v) { if (m_showWire != v) { m_showWire = v; m_fbDirty = true; emit viewChanged(); update(); } }
void XenobraneFlightItem::setShowDomainLabels(bool v) { if (m_showDomainLabels != v) { m_showDomainLabels = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setShowPeakPins(bool v) { if (m_showPeakPins != v) { m_showPeakPins = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setAutoSpin(bool v) { if (m_autoSpin != v) { m_autoSpin = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setLoopPlayback(bool v) { if (m_loopPlayback != v) { m_loopPlayback = v; emit viewChanged(); } }

void XenobraneFlightItem::setHoveredConceptId(int conceptId) {
    const int C = conceptCount();
    const int next = (conceptId >= 0 && conceptId < C) ? conceptId : -1;
    if (m_sidebarHoverId == next) return;
    m_sidebarHoverId = next;
    emit hoverChanged();
    update();
}

void XenobraneFlightItem::setShowAdjGhosts(bool v) {
    if (m_showAdjGhosts == v) return;
    m_showAdjGhosts = v;
    syncFrame(false);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setFullStack(bool v) {
    if (m_fullStack == v) return;
    m_fullStack = v;
    if (m_fullStack && !wrapGlobe()) {
        if (m_pitch > 0.38) m_pitch = 0.25;
        if (m_zoom > 0.96) m_zoom = 0.88;
    }
    syncFrame(false);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setStackGap(double v) {
    v = std::clamp(v, 0.08, 0.58);
    if (std::abs(m_stackGap - v) < 1e-4) return;
    m_stackGap = v;
    syncFrame(false);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setLiveFollow(bool v) {
    if (m_liveFollow == v) return;
    m_liveFollow = v;
    if (m_liveFollow && !m_steps.empty()) {
        m_playingFlight = false;
        m_playT = double(m_steps.size() - 1);
        syncFrame(true);
    } else {
        emit flightChanged();
    }
    update();
}

void XenobraneFlightItem::setPlayT(double v) {
    if (m_steps.empty()) return;
    v = std::clamp(v, 0.0, double(m_steps.size() - 1));
    if (std::abs(m_playT - v) < 1e-4) return;
    m_playT = v;
    m_liveFollow = (v >= double(m_steps.size()) - 1.05);
    syncFrame(true);
    update();
}

void XenobraneFlightItem::setSearchQuery(const QString &q) {
    if (m_searchQuery == q) return;
    m_searchQuery = q;
    updateSearchResults();
    emit searchChanged();
    emit viewChanged();
    update();
}

void XenobraneFlightItem::clearSearch() {
    bool hadPin = (m_pinnedConceptId != -1);
    bool hadQuery = !m_searchQuery.isEmpty() || !m_searchResults.isEmpty();
    m_searchQuery.clear();
    m_searchResults.clear();
    if (!m_extractedMatches.isEmpty() || m_hasLastExtracted) {
        m_extractedMatches.clear();
        m_hasLastExtracted = false;
        emit sculptChanged();
    }
    m_pinnedConceptId = -1;
    if (hadQuery) emit searchChanged();
    if (hadPin) emit viewChanged();
    update();
}

void XenobraneFlightItem::setPinnedConceptId(int id) {
    const int maxId = m_pack ? (m_pack->numConcepts - 1) : -1;
    const int clamped = (id >= 0 && id <= maxId) ? id : -1;
    if (m_pinnedConceptId == clamped) return;
    m_pinnedConceptId = clamped;
    emit viewChanged();
    update();
}

void XenobraneFlightItem::updateSearchResults() {
    m_searchResults.clear();
    if (!m_pack) {
        m_pinnedConceptId = -1;
        return;
    }
    const QString q = m_searchQuery.trimmed().toLower();
    if (q.size() < 2) {
        m_pinnedConceptId = -1;
        return;
    }
    const auto &pk = *m_pack;
    std::vector<int> prefixHits;
    std::vector<int> subHits;
    prefixHits.reserve(24);
    subHits.reserve(24);

    for (int i = 0; i < pk.numConcepts; ++i) {
        const auto &cm = pk.concepts[static_cast<std::size_t>(i)];
        if (cm.name.startsWith(q, Qt::CaseInsensitive)) {
            prefixHits.push_back(i);
            if (prefixHits.size() >= 24) break;
        } else if (subHits.size() < 24 && cm.searchKey.contains(q)) {
            subHits.push_back(i);
        }
    }

    std::vector<int> hits;
    hits.reserve(24);
    for (int id : prefixHits) {
        if (hits.size() >= 24) break;
        hits.push_back(id);
    }
    for (int id : subHits) {
        if (hits.size() >= 24) break;
        hits.push_back(id);
    }

    m_pinnedConceptId = hits.empty() ? -1 : hits[0];
    for (int id : hits) {
        const auto &cm = pk.concepts[static_cast<std::size_t>(id)];
        const QString col = (cm.domainIdx >= 0 && cm.domainIdx < int(pk.domains.size()))
                                ? pk.domains[static_cast<std::size_t>(cm.domainIdx)].color.name()
                                : QString("#38bdf8");
        const QString domShort = (cm.domainIdx >= 0 && cm.domainIdx < int(pk.domains.size()))
                                     ? pk.domains[static_cast<std::size_t>(cm.domainIdx)].shortName
                                     : shortDomainName(cm.domain);
        QVariantMap m;
        m["id"] = id;
        m["name"] = cm.name;
        m["fullName"] = cm.fullName;
        m["domain"] = domShort;
        m["color"] = col;
        m_searchResults.push_back(m);
    }
}

void XenobraneFlightItem::togglePlayFlight() {
    if (m_steps.size() < 2) return;
    m_playingFlight = !m_playingFlight;
    if (m_playingFlight) {
        m_playingOrbit = false;
        m_liveFollow = false;
        if (m_playT >= double(m_steps.size()) - 1.05) m_playT = 0.0;
    }
    emit flightChanged();
    update();
}

void XenobraneFlightItem::togglePlayOrbit() {
    if (numTaps() < 2) return;
    m_playingOrbit = !m_playingOrbit;
    if (m_playingOrbit) {
        m_sweepingLayers = false;
        m_playingFlight = false;
        if (m_depthT >= double(numTaps() - 1) - 0.05) m_depthT = 0.0;
    }
    emit flightChanged();
    update();
}

void XenobraneFlightItem::toggleSweepLayers() {
    if (numTaps() < 2) return;
    m_sweepingLayers = !m_sweepingLayers;
    if (m_sweepingLayers) {
        m_playingOrbit = false;
    }
    emit flightChanged();
    update();
}

void XenobraneFlightItem::jumpToToken(int idx) {
    if (m_steps.empty()) return;
    m_playingFlight = false;
    m_playT = std::clamp(double(idx), 0.0, double(m_steps.size() - 1));
    m_liveFollow = (idx >= static_cast<int>(m_steps.size()) - 1);
    syncFrame(true);
    update();
}

void XenobraneFlightItem::clearFlight() {
    clearPeakDecodeState();
    m_liveFrameDirty = false;
    m_tokenListDirty = false;
    m_steps.clear();
    m_lastIngestedPos = -1;
    m_playingFlight = false;
    m_playingOrbit = false;
    m_playT = 0.0;
    m_flightTokens.clear();
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();
    m_spatialGrid.clear();
    m_spatialGridH = 0;
    m_spatialGridW = 0;
    m_spatialProbeActive = false;
    m_spatialProbeLabel.clear();
    emit spatialChanged();
    emit flightTokensChanged();
    emit sculptChanged();
    syncFrame(true);
    update();
}

void XenobraneFlightItem::tickAnimation() {
    if (!isVisible()) return;
    constexpr double dt = 0.016;
    m_animSec += dt;
    bool needUpdate = false;
    bool dirtyFrame = false;
    const double maxD = double(std::max(0, numTaps() - 1));

    // Coalesce background token ribbon updates (~4.5 Hz during streaming)
    if (m_tokenListDirty && (!m_lastTokenListTimer.isValid() || m_lastTokenListTimer.elapsed() >= 220)) {
        m_tokenListDirty = false;
        rebuildTokenList();
    }

    // Coalesce live-follow 3D brane updates (~15 Hz during streaming; skipped entirely when reviewing earlier tokens!)
    if (m_liveFrameDirty && m_liveFollow && !m_playingFlight &&
        (!m_lastFrameSyncTimer.isValid() || m_lastFrameSyncTimer.elapsed() >= 65)) {
        m_liveFrameDirty = false;
        dirtyFrame = true;
    }

    if (m_playingFlight && m_steps.size() > 1) {
        m_playT += dt * 2.4 * m_flightSpeed;
        if (m_playT >= double(m_steps.size() - 1)) {
            if (m_loopPlayback) m_playT = 0.0;
            else {
                m_playT = double(m_steps.size() - 1);
                m_playingFlight = false;
            }
        }
        dirtyFrame = true;
    }
    if (m_playingOrbit && maxD > 0.0) {
        m_depthT += dt * 1.15 * m_flightSpeed;
        if (m_depthT >= maxD) {
            if (m_loopPlayback) m_depthT = 0.0;
            else {
                m_depthT = maxD;
                m_playingOrbit = false;
            }
        }
        dirtyFrame = true;
    }
    if (m_sweepingLayers && maxD > 0.0) {
        const double rate = std::max(1.15, maxD / 5.5) * m_flightSpeed;
        m_depthT += dt * rate * m_sweepDir;
        if (m_depthT >= maxD) {
            m_depthT = maxD;
            m_sweepDir = -1.0;
        } else if (m_depthT <= 0.0) {
            m_depthT = 0.0;
            m_sweepDir = 1.0;
        }
        dirtyFrame = true;
    }
    if (dirtyFrame) {
        syncFrame(true);
        needUpdate = true;
    }
    if (std::abs(m_wrapAmt - m_wrapTarget) > 0.001) {
        const double s = m_wrapTarget > m_wrapAmt ? 1.0 : -1.0;
        m_wrapAmt = std::clamp(m_wrapAmt + s * dt * 2.6, 0.0, 1.0);
        m_fbDirty = true;
        needUpdate = true;
    }
    if (m_autoSpin && !m_dragging && m_draggingPinIdx < 0) {
        m_yaw += dt * 0.24;
        m_fbDirty = true;
        needUpdate = true;
    }
    if (!needUpdate) {
        const bool hasPulse = (m_pinnedConceptId >= 0 || m_hoverFocus.active || m_sidebarHoverId >= 0 ||
                               !m_sculptPins.empty() || (m_showRibbon && !m_steps.empty()));
        // Keep pulsing rings smooth at ~30 FPS (or ~20 FPS while generating) without saturating CPU!
        if (hasPulse) {
            const int tickPhase = int(std::round(m_animSec / dt));
            const int stride = m_generationBusy ? 3 : 2;
            if ((tickPhase % stride) == 0) needUpdate = true;
        }
    }
    if (needUpdate) update();
}

void XenobraneFlightItem::mapWorldPos(float lonN, float latN, float h, float yOff, float hScale,
                                      float wAmt, float &wx, float &wy, float &wz) const {
    const float fx = lonN * kSX;
    const float fy = kYBase + yOff + h * hScale;
    const float fz = latN * kSZ;
    if (wAmt < 1e-4f) {
        wx = fx; wy = fy; wz = fz;
        return;
    }
    const float lon = lonN * kPi;
    const float lat = latN * kLatScale;
    const float cl = std::cos(lat);
    const float rad = 0.72f + yOff * 0.42f + h * (hScale * 0.62f);
    const float sx = rad * cl * std::cos(lon);
    const float sy = rad * std::sin(lat);
    const float sz = rad * cl * std::sin(lon);
    if (wAmt > 0.9999f) {
        wx = sx; wy = sy; wz = sz;
        return;
    }
    wx = fx + (sx - fx) * wAmt;
    wy = fy + (sy - fy) * wAmt;
    wz = fz + (sz - fz) * wAmt;
}

void XenobraneFlightItem::rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const {
    const float cy = std::cos(float(m_yaw)), sy = std::sin(float(m_yaw));
    const float cp = std::cos(float(m_pitch)), sp = std::sin(float(m_pitch));
    const float x1 = wx * cy - wz * sy;
    const float z1 = wx * sy + wz * cy;
    rx = x1;
    ry = wy * cp - z1 * sp;
    rz = wy * sp + z1 * cp;
}

bool XenobraneFlightItem::projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                                    float &sx, float &sy, float &zDepth) const {
    if (rz > 4.9f) return false;
    const float persp = 5.4f / (5.4f - rz);
    const float sc = std::min(W, H) * 0.305f * float(m_zoom) * persp;
    const float cyOff = 0.53f + (0.50f - 0.53f) * wAmt;
    sx = W * 0.5f + rx * sc;
    sy = H * cyOff - ry * sc;
    zDepth = rz;  // Larger rz = closer to viewer
    return true;
}

void XenobraneFlightItem::rasterizeBackdrop(int W, int H) {
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const std::size_t nPix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    if (m_backdrop.size() != nPix) {
        m_backdrop.resize(nPix);
        const float cx = W * 0.5f, cy = H * 0.44f;
        const float invR = 1.f / std::max(1.f, std::min(W, H) * 0.78f);
        for (int y = 0; y < H; ++y) {
            std::uint32_t *row = m_backdrop.data() + static_cast<std::size_t>(y) * W;
            const float dy = (y - cy) * invR;
            for (int x = 0; x < W; ++x) {
                const float dx = (x - cx) * invR;
                const float d = std::min(1.f, std::sqrt(dx * dx + dy * dy));
                const int r = int(26.f + (7.f - 26.f) * d);
                const int g = int(15.f + (4.f - 15.f) * d);
                const int b = int(44.f + (13.f - 44.f) * d);
                row[x] = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
            }
        }
    }
    std::memcpy(bits, m_backdrop.data(), nPix * sizeof(std::uint32_t));
    std::fill(m_zbuf.begin(), m_zbuf.end(), -1e9f);
    std::fill(m_pickH.begin(), m_pickH.end(), -1.f);
}

void XenobraneFlightItem::rasterizeTerrain(int W, int H, float wEase, int terrainAlpha) {
    if (!m_pack) return;
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());

    struct Vtx {
        float sx, sy, rz;
        float r, g, b, h;
        float lonN, latN;
        bool ok;
    };
    std::vector<Vtx> verts(kNGrid);

    const float dx = 2.f / float(kNLon - 1);
    const float dy = 2.f / float(kNLat - 1);
    const float cyaw = std::cos(float(m_yaw)), syaw = std::sin(float(m_yaw));
    const float cpitch = std::cos(float(m_pitch)), spitch = std::sin(float(m_pitch));
    const float sphHScale = kActHScale * 0.62f;

    for (int j = 0; j < kNLat; ++j) {
        const float latN = -1.f + 2.f * float(j) / float(kNLat - 1);
        const int jm = std::max(0, j - 1), jp = std::min(kNLat - 1, j + 1);
        const float lat = latN * kLatScale;
        const float cl = std::cos(lat), sl = std::sin(lat);

        for (int i = 0; i < kNLon; ++i) {
            const float lonN = -1.f + 2.f * float(i) / float(kNLon - 1);
            const int im = std::max(0, i - 1), ip = std::min(kNLon - 1, i + 1);
            const int g = j * kNLon + i;
            const float zb = m_curZAct[static_cast<std::size_t>(g)];
            const float dLon = (m_curZAct[static_cast<std::size_t>(j * kNLon + ip)] -
                                m_curZAct[static_cast<std::size_t>(j * kNLon + im)]) / (float(ip - im) * dx);
            const float dLat = (m_curZAct[static_cast<std::size_t>(jp * kNLon + i)] -
                                m_curZAct[static_cast<std::size_t>(jm * kNLon + i)]) / (float(jp - jm) * dy);

            float wx, wy, wz;
            mapWorldPos(lonN, latN, zb, 0.f, kActHScale, wEase, wx, wy, wz);

            const float nFx = -(dLon * kActHScale / kSX), nFy = 1.f, nFz = -(dLat * kActHScale / kSZ);
            const float invNF = 1.f / std::sqrt(nFx * nFx + nFy * nFy + nFz * nFz);
            float nX = nFx * invNF, nY = nFy * invNF, nZ = nFz * invNF;

            if (wEase > 1e-4f) {
                const float lon = lonN * kPi;
                const float co = std::cos(lon), so = std::sin(lon);
                const float eRx = cl * co, eRy = sl, eRz = cl * so;
                const float eLonX = -so, eLonZ = co;
                const float eLatX = -sl * co, eLatY = cl, eLatZ = -sl * so;
                const float rad = 0.72f + zb * sphHScale;
                const float kLon = dLon * (sphHScale / kPi) / std::max(0.16f, rad * cl);
                const float kLat = dLat * (sphHScale / kLatScale) / rad;
                float nSx = eRx - kLon * eLonX - kLat * eLatX;
                float nSy = eRy - kLat * eLatY;
                float nSz = eRz - kLon * eLonZ - kLat * eLatZ;
                const float invNS = 1.f / std::max(1e-6f, std::sqrt(nSx * nSx + nSy * nSy + nSz * nSz));
                nSx *= invNS; nSy *= invNS; nSz *= invNS;
                nX = nX + (nSx - nX) * wEase;
                nY = nY + (nSy - nY) * wEase;
                nZ = nZ + (nSz - nZ) * wEase;
            }

            const float x1 = wx * cyaw - wz * syaw;
            const float z1 = wx * syaw + wz * cyaw;
            const float ry = wy * cpitch - z1 * spitch;
            const float rz = wy * spitch + z1 * cpitch;

            const float nx1 = nX * cyaw - nZ * syaw;
            const float nz1 = nX * syaw + nZ * cyaw;
            const float nry = nY * cpitch - nz1 * spitch;
            const float nrz = nY * spitch + nz1 * cpitch;

            Vtx &v = verts[static_cast<std::size_t>(g)];
            v.ok = projectPt(x1, ry, rz, float(W), float(H), wEase, v.sx, v.sy, v.rz);
            v.h = zb;
            v.lonN = lonN;
            v.latN = latN;
            shadeVertex(zb, nx1, nry, nrz, v.r, v.g, v.b);
        }
    }

    auto drawTri = [&](const Vtx &a, const Vtx &b, const Vtx &c) {
        if (!a.ok || !b.ok || !c.ok) return;
        const float minX = std::min({a.sx, b.sx, c.sx});
        const float maxX = std::max({a.sx, b.sx, c.sx});
        const float minY = std::min({a.sy, b.sy, c.sy});
        const float maxY = std::max({a.sy, b.sy, c.sy});
        const int x0 = std::max(0, int(std::floor(minX)));
        const int x1 = std::min(W - 1, int(std::ceil(maxX)));
        const int y0 = std::max(0, int(std::floor(minY)));
        const int y1 = std::min(H - 1, int(std::ceil(maxY)));
        if (x0 > x1 || y0 > y1) return;

        const float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
        if (std::abs(area) < 1e-4f) return;
        const float invArea = 1.f / area;

        for (int y = y0; y <= y1; ++y) {
            const float py = float(y) + 0.5f;
            std::uint32_t *row = bits + y * W;
            float *zrow = m_zbuf.data() + y * W;
            float *plon = m_pickLon.data() + y * W;
            float *plat = m_pickLat.data() + y * W;
            float *phRow = m_pickH.data() + y * W;
            for (int x = x0; x <= x1; ++x) {
                const float px = float(x) + 0.5f;
                const float w0 = ((b.sx - px) * (c.sy - py) - (b.sy - py) * (c.sx - px)) * invArea;
                if (w0 < -1e-4f) continue;
                const float w1 = ((c.sx - px) * (a.sy - py) - (c.sy - py) * (a.sx - px)) * invArea;
                if (w1 < -1e-4f) continue;
                const float w2 = 1.f - w0 - w1;
                if (w2 < -1e-4f) continue;

                const float z = w0 * a.rz + w1 * b.rz + w2 * c.rz;
                if (z <= zrow[x]) continue;
                zrow[x] = z;

                const float ph = w0 * a.h + w1 * b.h + w2 * c.h;
                plon[x] = w0 * a.lonN + w1 * b.lonN + w2 * c.lonN;
                plat[x] = w0 * a.latN + w1 * b.latN + w2 * c.latN;
                phRow[x] = ph;

                const float frac = ph * 10.f + 0.5f - std::floor(ph * 10.f + 0.5f);
                const float cl = 1.f - smoothstepf(0.f, 0.055f, std::abs(frac - 0.5f));
                const float dark = 1.f - 0.28f * cl;
                const int cr = int(clampf((w0 * a.r + w1 * b.r + w2 * c.r) * dark, 0.f, 1.f) * 255.f);
                const int cg = int(clampf((w0 * a.g + w1 * b.g + w2 * c.g) * dark, 0.f, 1.f) * 255.f);
                const int cb = int(clampf((w0 * a.b + w1 * b.b + w2 * c.b) * dark, 0.f, 1.f) * 255.f);
                blendPixel(&row[x], cr, cg, cb, terrainAlpha);
            }
        }
    };

    for (int j = 0; j < kNLat - 1; ++j) {
        for (int i = 0; i < kNLon - 1; ++i) {
            const int a = j * kNLon + i;
            const int b = a + 1;
            const int c = a + kNLon;
            const int d = c + 1;
            drawTri(verts[static_cast<std::size_t>(a)], verts[static_cast<std::size_t>(c)], verts[static_cast<std::size_t>(b)]);
            drawTri(verts[static_cast<std::size_t>(b)], verts[static_cast<std::size_t>(c)], verts[static_cast<std::size_t>(d)]);
        }
    }
}

void XenobraneFlightItem::rasterizeCoarseWireframe(int W, int H, float wEase,
                                                   const std::vector<float> &coarseH,
                                                   float yOff, float hScale,
                                                   int cr, int cg, int cb, int alpha,
                                                   float widthScale, bool testZBuf,
                                                   float behindXrayScale) {
    if (!m_pack || coarseH.size() < static_cast<std::size_t>(kCoarseGrid) || alpha <= 2) return;
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const int thick = (m_wireBoldness * double(widthScale) >= 1.75) ? 1 : 0;
    const int xrayAlpha = int(float(alpha) * behindXrayScale);

    constexpr int kWLon = 37;
    constexpr int kWLat = 19;

    struct WPt {
        float sx, sy, zd;
        bool ok;
    };
    WPt pts[kWLon * kWLat];
    for (int jw = 0; jw < kWLat; ++jw) {
        const int j = int(std::round(double(jw) * (kCoarseLat - 1) / (kWLat - 1)));
        const float latN = -1.f + 2.f * float(j) / float(kCoarseLat - 1);
        for (int iw = 0; iw < kWLon; ++iw) {
            const int i = int(std::round(double(iw) * (kCoarseLon - 1) / (kWLon - 1)));
            const float lonN = -1.f + 2.f * float(i) / float(kCoarseLon - 1);
            const float h = coarseH[static_cast<std::size_t>(j * kCoarseLon + i)];
            float wx, wy, wz, rx, ry, rz;
            mapWorldPos(lonN, latN, h, yOff, hScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            WPt &pt = pts[jw * kWLon + iw];
            pt.ok = projectPt(rx, ry, rz, float(W), float(H), wEase, pt.sx, pt.sy, pt.zd);
        }
    }

    auto drawSeg = [&](const WPt &p0, const WPt &p1) {
        if (!p0.ok || !p1.ok) return;
        const float dx = p1.sx - p0.sx, dy = p1.sy - p0.sy;
        const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
        if (steps > W + H) return;
        const float inv = 1.f / float(steps);
        for (int s = 0; s <= steps; ++s) {
            const float t = float(s) * inv;
            const int x = int(p0.sx + dx * t + 0.5f);
            const int y = int(p0.sy + dy * t + 0.5f);
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            const int idx = y * W + x;
            if (!testZBuf) {
                blendPixel(&bits[idx], cr, cg, cb, alpha);
                if (thick && x + 1 < W) blendPixel(&bits[idx + 1], cr, cg, cb, alpha / 2);
            } else {
                const float z = p0.zd + (p1.zd - p0.zd) * t + 0.025f;
                if (z >= m_zbuf[static_cast<std::size_t>(idx)]) {
                    blendPixel(&bits[idx], cr, cg, cb, alpha);
                    if (thick && x + 1 < W) blendPixel(&bits[idx + 1], cr, cg, cb, alpha / 2);
                } else if (xrayAlpha > 4) {
                    blendPixel(&bits[idx], cr, cg, cb, xrayAlpha);
                }
            }
        }
    };

    for (int jw = 0; jw < kWLat; ++jw) {
        for (int iw = 0; iw < kWLon - 1; ++iw) {
            drawSeg(pts[jw * kWLon + iw], pts[jw * kWLon + iw + 1]);
        }
    }
    for (int iw = 0; iw < kWLon; ++iw) {
        for (int jw = 0; jw < kWLat - 1; ++jw) {
            drawSeg(pts[jw * kWLon + iw], pts[(jw + 1) * kWLon + iw]);
        }
    }
}

void XenobraneFlightItem::clearPeakDecodeState() {
    ++m_flightGen;
    m_peakDwellTimer.stop();
    if (m_peakReply) {
        QNetworkReply *r = m_peakReply.data();
        m_peakReply = nullptr;
        r->disconnect(this);
        r->abort();
        r->deleteLater();
    }
    if (m_hoverVisualReply) {
        QNetworkReply *r = m_hoverVisualReply.data();
        m_hoverVisualReply = nullptr;
        r->disconnect(this);
        r->abort();
        r->deleteLater();
    }
    m_peakDecodeCache.clear();
    m_hoverVisualCache.clear();
    m_activePeakKey.clear();
    m_dwellTargetKey.clear();
    m_inFlightPeakKey.clear();
    m_inFlightHoverVisKey.clear();
    m_pendingPeakStep = -1;
    m_pendingPeakPrimaryId = -1;
    m_pendingPeakCluster.clear();
}

void XenobraneFlightItem::ensureTapPinv(int tapIdx) {
    if (!m_pack || tapIdx < 0 || tapIdx >= m_pack->numTaps) return;
    if (static_cast<int>(m_tapPinv.size()) != m_pack->numTaps) {
        m_tapPinv.assign(static_cast<std::size_t>(m_pack->numTaps), {});
    }
    const int H = m_pack->hiddenDim;
    auto &pinv = m_tapPinv[static_cast<std::size_t>(tapIdx)];
    if (static_cast<int>(pinv.size()) == 64 * H) return;

    const float *wPk = m_pack->wPk.data() + static_cast<std::size_t>(tapIdx) * H * 64;
    // Build regularized Gram G = W^T W + lambda I (64 x 64 SPD) in double precision
    double G[64][64]{};
    for (int i = 0; i < H; ++i) {
        const float *row = wPk + static_cast<std::size_t>(i) * 64;
        for (int a = 0; a < 64; ++a) {
            const double ra = double(row[a]);
            for (int b = a; b < 64; ++b) {
                G[a][b] += ra * double(row[b]);
            }
        }
    }
    for (int a = 0; a < 64; ++a) {
        G[a][a] += 1e-3;
        for (int b = 0; b < a; ++b) G[a][b] = G[b][a];
    }

    // Gauss-Jordan inversion with partial pivoting -> invG = G^{-1}
    double invG[64][64]{};
    for (int a = 0; a < 64; ++a) invG[a][a] = 1.0;

    for (int col = 0; col < 64; ++col) {
        int piv = col;
        double bestAbs = std::abs(G[col][col]);
        for (int r = col + 1; r < 64; ++r) {
            const double a = std::abs(G[r][col]);
            if (a > bestAbs) {
                bestAbs = a;
                piv = r;
            }
        }
        if (piv != col) {
            for (int c = 0; c < 64; ++c) {
                std::swap(G[col][c], G[piv][c]);
                std::swap(invG[col][c], invG[piv][c]);
            }
        }
        const double invDiag = 1.0 / std::max(1e-12, std::abs(G[col][col])) * (G[col][col] >= 0.0 ? 1.0 : -1.0);
        for (int c = 0; c < 64; ++c) {
            G[col][c] *= invDiag;
            invG[col][c] *= invDiag;
        }
        for (int r = 0; r < 64; ++r) {
            if (r == col) continue;
            const double f = G[r][col];
            if (std::abs(f) < 1e-15) continue;
            for (int c = 0; c < 64; ++c) {
                G[r][c] -= f * G[col][c];
                invG[r][c] -= f * invG[col][c];
            }
        }
    }

    // P = invG @ W^T  [64 x H], row-major [k][i]
    pinv.resize(static_cast<std::size_t>(64 * H));
    for (int k = 0; k < 64; ++k) {
        float *dst = pinv.data() + static_cast<std::size_t>(k) * H;
        for (int i = 0; i < H; ++i) {
            const float *wRow = wPk + static_cast<std::size_t>(i) * 64;
            double s = 0.0;
            for (int j = 0; j < 64; ++j) s += invG[k][j] * double(wRow[j]);
            dst[i] = float(s);
        }
    }
}

int XenobraneFlightItem::semanticAnchorTap() const {
    if (!m_pack || m_pack->tapBlocks.empty()) return 0;
    // Choose the tap closest to kSemanticAnchorTargetBlock (calibrated SelfIE anchor, <= cutoff)
    // so late unembedding layers and lifted sub-peaks land squarely in Qwen4's cleanest SelfIE basis.
    int best = 0;
    int bestDist = 9999;
    for (int d = 0; d < static_cast<int>(m_pack->tapBlocks.size()); ++d) {
        const int b = m_pack->tapBlocks[static_cast<std::size_t>(d)];
        const int dist = (b <= kDirectSelfIeMaxBlock)
                             ? std::abs(b - kSemanticAnchorTargetBlock)
                             : (1000 + std::abs(b - kSemanticAnchorTargetBlock));
        if (dist < bestDist) {
            bestDist = dist;
            best = d;
        }
    }
    return best;
}

int XenobraneFlightItem::sculptAnchorTap() const {
    if (!m_pack || m_pack->tapBlocks.empty()) return 0;
    // Choose the tap closest to ~40%-50% depth (L16 on 40-layer Qwen4, peak probe_cos = 0.8963)
    // for zero-centered concept extraction and 0 ms W_PK^+ lifting!
    int best = 0;
    int bestDist = 9999;
    for (int d = 0; d < static_cast<int>(m_pack->tapBlocks.size()); ++d) {
        const int b = m_pack->tapBlocks[static_cast<std::size_t>(d)];
        const int dist = std::abs(b - kSculptAnchorTargetBlock);
        if (dist < bestDist) {
            bestDist = dist;
            best = d;
        }
    }
    return best;
}

bool XenobraneFlightItem::isHoverSubPeak(int primaryId, const std::vector<HoverNeighbor> &cluster,
                                         float localSpikeH) const {
    (void)localSpikeH;
    if (!m_pack || m_top10.empty()) return false;
    const int top0 = m_top10[0];
    if (primaryId == top0) return false;
    const int nCheck = std::min(3, static_cast<int>(cluster.size()));
    for (int k = 0; k < nCheck; ++k) {
        if (cluster[static_cast<std::size_t>(k)].conceptId == top0) return false;
    }
    // Only points on the immediate global #1 summit cone (~12 deg) decode the global residual;
    // every other elevated mountain across the map is decoded as its own localized sub-peak!
    if (primaryId >= 0 && primaryId < m_pack->numConcepts && top0 >= 0 && top0 < m_pack->numConcepts) {
        const float *u3 = m_pack->cU3.data();
        const float dot = u3[static_cast<std::size_t>(primaryId) * 3 + 0] * u3[static_cast<std::size_t>(top0) * 3 + 0] +
                          u3[static_cast<std::size_t>(primaryId) * 3 + 1] * u3[static_cast<std::size_t>(top0) * 3 + 1] +
                          u3[static_cast<std::size_t>(primaryId) * 3 + 2] * u3[static_cast<std::size_t>(top0) * 3 + 2];
        if (dot >= 0.978f) return false;
    }
    return true;
}

QString XenobraneFlightItem::makePeakDecodeKey(int stepIdx, int dIdx, int primaryId, bool isSubPeak) const {
    const int seq = (stepIdx >= 0 && stepIdx < static_cast<int>(m_steps.size()))
                        ? m_steps[static_cast<std::size_t>(stepIdx)].seq
                        : -1;
    const int emaBucket = int(std::round(m_emaBeta * 20.0));
    const QString spTag = m_spatialProbeActive
                              ? QString("sp_%1_%2_%3_%4")
                                    .arg(int(std::round(m_spatialBoxX0 * 100)))
                                    .arg(int(std::round(m_spatialBoxY0 * 100)))
                                    .arg(int(std::round(m_spatialBoxX1 * 100)))
                                    .arg(int(std::round(m_spatialBoxY1 * 100)))
                              : QStringLiteral("g");
    return QString("%1:%2:%3:%4:%5:%6")
        .arg(seq)
        .arg(dIdx)
        .arg(isSubPeak ? primaryId : -1)
        .arg(isSubPeak ? 1 : 0)
        .arg(emaBucket)
        .arg(spTag);
}

std::vector<float> XenobraneFlightItem::buildPeakResidualVector(
    int stepIdx, int dIdx, bool isSubPeak, const std::vector<HoverNeighbor> &cluster, bool *outBridged) {
    if (outBridged) *outBridged = false;
    if (!m_pack || m_steps.empty()) return {};
    const auto &pk = *m_pack;
    const int H = pk.hiddenDim;
    stepIdx = std::clamp(stepIdx, 0, static_cast<int>(m_steps.size()) - 1);
    dIdx = std::clamp(dIdx, 0, std::max(0, pk.numTaps - 1));

    auto computeTapEma = [&](int tapD) -> std::vector<float> {
        const float beta = float(m_emaBeta);
        const int tStart = (beta < 0.01f) ? stepIdx : std::max(0, stepIdx - 24);
        std::vector<float> hEma(static_cast<std::size_t>(H), 0.f);
        bool hasEma = false;
        for (int t = tStart; t <= stepIdx; ++t) {
            const auto &st = m_steps[static_cast<std::size_t>(t)];
            if (tapD >= static_cast<int>(st.rawH16.size()) ||
                static_cast<int>(st.rawH16[static_cast<std::size_t>(tapD)].size()) != H) {
                continue;
            }
            const auto &h16 = st.rawH16[static_cast<std::size_t>(tapD)];
            if (!hasEma || beta < 0.01f) {
                for (int i = 0; i < H; ++i) {
                    hEma[static_cast<std::size_t>(i)] = f16BitsToF32(h16[static_cast<std::size_t>(i)]);
                }
                hasEma = true;
            } else {
                double sq = 0.0;
                for (int i = 0; i < H; ++i) {
                    const float v = beta * hEma[static_cast<std::size_t>(i)] +
                                    (1.f - beta) * f16BitsToF32(h16[static_cast<std::size_t>(i)]);
                    hEma[static_cast<std::size_t>(i)] = v;
                    sq += double(v) * double(v);
                }
                const float inv = 1.f / std::max(1e-8f, float(std::sqrt(sq)));
                for (int i = 0; i < H; ++i) hEma[static_cast<std::size_t>(i)] *= inv;
            }
        }
        return hasEma ? hEma : std::vector<float>{};
    };

    auto liftZ64ToTap = [&](const float z64[64], int targetTap) -> std::vector<float> {
        ensureTapPinv(targetTap);
        if (targetTap >= static_cast<int>(m_tapPinv.size()) ||
            static_cast<int>(m_tapPinv[static_cast<std::size_t>(targetTap)].size()) != 64 * H) {
            return {};
        }
        const float *muX = pk.muX.data() + static_cast<std::size_t>(targetTap) * H;
        const float *muT = pk.muT.data() + static_cast<std::size_t>(targetTap) * 64;
        const float *pinv = m_tapPinv[static_cast<std::size_t>(targetTap)].data();
        float zc[64];
        for (int k = 0; k < 64; ++k) zc[k] = z64[k] - muT[k];
        std::vector<float> hLift(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) hLift[static_cast<std::size_t>(i)] = muX[i];
        for (int k = 0; k < 64; ++k) {
            const float zk = zc[k];
            const float *pRow = pinv + static_cast<std::size_t>(k) * H;
            for (int i = 0; i < H; ++i) hLift[static_cast<std::size_t>(i)] += zk * pRow[i];
        }
        double liftSq = 0.0;
        for (int i = 0; i < H; ++i) {
            liftSq += double(hLift[static_cast<std::size_t>(i)]) * double(hLift[static_cast<std::size_t>(i)]);
        }
        const float invL = 1.f / std::max(1e-8f, float(std::sqrt(liftSq)));
        for (int i = 0; i < H; ++i) hLift[static_cast<std::size_t>(i)] *= invL;
        return hLift;
    };

    std::vector<float> hEma = computeTapEma(dIdx);
    if (static_cast<int>(hEma.size()) != H) return {};

    const int dAnchor = semanticAnchorTap();
    const int srcBlock = (dIdx < static_cast<int>(pk.tapBlocks.size()))
                             ? pk.tapBlocks[static_cast<std::size_t>(dIdx)]
                             : dIdx;

    // Primary peak on early/mid semantic layers: exact full H-dim native residual!
    if (!isSubPeak || cluster.empty()) {
        if (srcBlock <= kDirectSelfIeMaxBlock || dIdx == dAnchor) {
            return hEma;
        }
        // Late unembedding layers: bridge through Plato's Key into calibrated semantic anchor
        const float *muXSrc = pk.muX.data() + static_cast<std::size_t>(dIdx) * H;
        const float *wPkSrc = pk.wPk.data() + static_cast<std::size_t>(dIdx) * H * 64;
        const float *muTSrc = pk.muT.data() + static_cast<std::size_t>(dIdx) * 64;
        float z64[64];
        for (int k = 0; k < 64; ++k) z64[k] = muTSrc[k];
        for (int i = 0; i < H; ++i) {
            const float x = hEma[static_cast<std::size_t>(i)] - muXSrc[i];
            const float *wRow = wPkSrc + static_cast<std::size_t>(i) * 64;
            for (int k = 0; k < 64; ++k) z64[k] += x * wRow[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < 64; ++k) zSq += z64[k] * z64[k];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < 64; ++k) z64[k] *= invZ;

        std::vector<float> hBridge = liftZ64ToTap(z64, dAnchor);
        if (static_cast<int>(hBridge.size()) == H) {
            if (outBridged) *outBridged = true;
            return hBridge;
        }
        return hEma;
    }

    // Secondary sub-peak: lift hovered local cluster's 64-D Xenobrane direction into semantic basis via W_PK^+
    float zLoc[64]{};
    float wSum = 0.f;
    const int nUse = std::min(4, static_cast<int>(cluster.size()));
    for (int m = 0; m < nUse; ++m) {
        const int cid = cluster[static_cast<std::size_t>(m)].conceptId;
        if (cid < 0 || cid >= pk.numConcepts) continue;
        const float w = std::max(1e-4f, cluster[static_cast<std::size_t>(m)].score);
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(cid) * 64;
        for (int k = 0; k < 64; ++k) zLoc[k] += w * u[k];
        wSum += w;
    }
    if (wSum <= 1e-6f) return hEma;

    float zSq = 0.f;
    for (int k = 0; k < 64; ++k) zSq += zLoc[k] * zLoc[k];
    const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
    for (int k = 0; k < 64; ++k) zLoc[k] *= invZ;

    // Lift hovered local 64-D cluster into calibrated semantic anchor tap (L8 on Qwen4-35B-A3B)
    // and blend 0.85 * h_lift + 0.15 * h_ctx_at_anchor so distinct mountains decode distinct concepts!
    const int liftTap = dAnchor;
    std::vector<float> hLift = liftZ64ToTap(zLoc, liftTap);
    if (static_cast<int>(hLift.size()) != H) return hEma;

    std::vector<float> hCtx = (liftTap == dIdx) ? hEma : computeTapEma(liftTap);
    if (static_cast<int>(hCtx.size()) != H) return hLift;

    // Blend lifted sub-peak residual with semantic-basis live context so distinct mountains decode distinct concepts
    std::vector<float> out(static_cast<std::size_t>(H));
    double outSq = 0.0;
    for (int i = 0; i < H; ++i) {
        const float v = 0.85f * hLift[static_cast<std::size_t>(i)] + 0.15f * hCtx[static_cast<std::size_t>(i)];
        out[static_cast<std::size_t>(i)] = v;
        outSq += double(v) * double(v);
    }
    const float invO = 1.f / std::max(1e-8f, float(std::sqrt(outSq)));
    for (int i = 0; i < H; ++i) out[static_cast<std::size_t>(i)] *= invO;
    if (outBridged && liftTap != dIdx) *outBridged = true;
    return out;
}

const XenobraneFlightItem::SelfieBridge *XenobraneFlightItem::activeBridge() const {
    if (m_bridges.empty()) return nullptr;
    const int idx = std::clamp(m_selectedBridgeIdx, 0, static_cast<int>(m_bridges.size()) - 1);
    return &m_bridges[static_cast<std::size_t>(idx)];
}

void XenobraneFlightItem::setVisualSelfieHoverEnabled(bool v) {
    if (m_visualSelfieHoverEnabled == v) return;
    m_visualSelfieHoverEnabled = v;
    if (!m_visualSelfieHoverEnabled && m_hoverVisualReply) {
        QNetworkReply *r = m_hoverVisualReply.data();
        m_hoverVisualReply = nullptr;
        m_inFlightHoverVisKey.clear();
        r->disconnect(this);
        r->abort();
        r->deleteLater();
    }
    emit viewChanged();
    if (m_hoverInside && m_hoverFocus.active) {
        resolveHoverFocus(m_hoverPos, true);
    } else {
        update();
    }
}

void XenobraneFlightItem::setTextSelfieEnabled(bool v) {
    if (m_textSelfieEnabled == v) return;
    m_textSelfieEnabled = v;
    if (!m_textSelfieEnabled && m_peakReply) {
        QNetworkReply *r = m_peakReply.data();
        m_peakReply = nullptr;
        m_inFlightPeakKey.clear();
        r->disconnect(this);
        r->abort();
        r->deleteLater();
    }
    emit viewChanged();
    if (m_hoverInside && m_hoverFocus.active) {
        resolveHoverFocus(m_hoverPos, true);
    } else {
        update();
    }
}

QStringList XenobraneFlightItem::availableTextSelfieBridges() const {
    QStringList out;
    for (const auto &b : m_bridges) out.push_back(b.shortName);
    return out;
}

void XenobraneFlightItem::setSelectedBridgeIndex(int idx) {
    if (m_bridges.empty()) return;
    const int clamped = std::clamp(idx, 0, static_cast<int>(m_bridges.size()) - 1);
    if (m_selectedBridgeIdx == clamped) return;
    m_selectedBridgeIdx = clamped;
    m_peakDecodeCache.clear();
    if (m_peakReply) {
        QNetworkReply *r = m_peakReply.data();
        m_peakReply = nullptr;
        m_inFlightPeakKey.clear();
        r->disconnect(this);
        r->abort();
        r->deleteLater();
    }
    emit bridgesChanged();
    if (m_hoverInside && m_hoverFocus.active) {
        resolveHoverFocus(m_hoverPos, true);
    } else {
        update();
    }
}

QString XenobraneFlightItem::activeTextSelfieBridgeName() const {
    const auto *b = activeBridge();
    return b ? b->shortName : QString();
}

bool XenobraneFlightItem::loadTextSelfieBridgeFile(const QString &path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return false;
    const QByteArray raw = f.readAll();
    if (raw.size() < 32) return false;
    const auto *p = reinterpret_cast<const std::uint8_t *>(raw.constData());
    const auto *end = p + raw.size();
    if (std::memcmp(p, "XBRG", 4) != 0) return false;
    p += 4;
    auto readU32 = [&](std::uint32_t &v) -> bool {
        if (p + 4 > end) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };
    std::uint32_t ver = 0, srcDim = 0, dstDim = 0, rank = 0, injBlk = 0, srcLay = 0, metaBytes = 0;
    if (!readU32(ver) || !readU32(srcDim) || !readU32(dstDim) || !readU32(rank) ||
        !readU32(injBlk) || !readU32(srcLay) || !readU32(metaBytes) ||
        ver != 1 || srcDim == 0 || dstDim == 0 || rank == 0) {
        return false;
    }
    SelfieBridge br;
    br.srcDim = int(srcDim);
    br.dstDim = int(dstDim);
    br.rank = int(rank);
    br.injectBlock = int(injBlk);
    br.srcLayer = int(srcLay);
    br.muSrc.resize(srcDim);
    br.uLeft.resize(static_cast<std::size_t>(srcDim) * rank);
    br.vRight.resize(static_cast<std::size_t>(rank) * dstDim);
    br.muDst.resize(dstDim);

    auto readBytes = [&](void *dst, std::size_t nBytes) -> bool {
        if (p + nBytes > end) return false;
        if (nBytes > 0) std::memcpy(dst, p, nBytes);
        p += nBytes;
        return true;
    };
    if (!readBytes(br.muSrc.data(), br.muSrc.size() * sizeof(float)) ||
        !readBytes(br.uLeft.data(), br.uLeft.size() * sizeof(float)) ||
        !readBytes(br.vRight.data(), br.vRight.size() * sizeof(float)) ||
        !readBytes(br.muDst.data(), br.muDst.size() * sizeof(float)) ||
        p + metaBytes > end) {
        return false;
    }
    const QJsonObject meta =
        QJsonDocument::fromJson(QByteArray(reinterpret_cast<const char *>(p), int(metaBytes))).object();
    br.id = meta.value("id").toString(QFileInfo(path).baseName());
    br.name = meta.value("name").toString(br.id);
    br.shortName = meta.value("short_name").toString(br.name);
    br.endpointUrl = meta.value("url").toString();
    br.healthUrl = meta.value("health_url").toString();
    br.dstLayer = meta.value("dst_layer").toString();
    br.style = meta.value("style").toString(QStringLiteral("identity"));
    br.patchScale = float(meta.value("patch_scale").toDouble(1.0));
    br.patchBlend = float(meta.value("patch_blend").toDouble(1.0));
    if (br.endpointUrl.isEmpty()) return false;

    for (auto &ex : m_bridges) {
        if (ex.id == br.id) {
            ex = std::move(br);
            emit bridgesChanged();
            return true;
        }
    }
    m_bridges.push_back(std::move(br));
    emit bridgesChanged();
    return true;
}

void XenobraneFlightItem::scanTextSelfieBridges(const QString &dirPath) {
    QString folder = dirPath;
    if (folder.isEmpty() && !m_packPath.isEmpty()) {
        folder = QFileInfo(m_packPath).absolutePath();
    }
    if (folder.isEmpty()) return;
    const QDir dir(folder);
    if (!dir.exists()) return;

    const QString prevId = activeBridge() ? activeBridge()->id : QString();
    m_bridges.clear();
    const auto entries = dir.entryInfoList(QStringList{"bridge_moss_to_*.bin"}, QDir::Files, QDir::Name);
    for (const auto &fi : entries) {
        loadTextSelfieBridgeFile(fi.absoluteFilePath());
    }
    // Prefer LeChatonFat (NemoChonk-95B :8007) -> Qwunner (:8004) -> Mask (:8008)
    auto prio = [](const QString &id) -> int {
        if (id == "lechaton") return 0;
        if (id == "qwunner") return 1;
        if (id == "mask") return 2;
        return 10;
    };
    std::sort(m_bridges.begin(), m_bridges.end(),
              [&](const SelfieBridge &a, const SelfieBridge &b) { return prio(a.id) < prio(b.id); });

    m_selectedBridgeIdx = 0;
    if (!prevId.isEmpty()) {
        for (int i = 0; i < int(m_bridges.size()); ++i) {
            if (m_bridges[static_cast<std::size_t>(i)].id == prevId) {
                m_selectedBridgeIdx = i;
                break;
            }
        }
    }
    emit bridgesChanged();
}

std::vector<float> XenobraneFlightItem::projectThroughActiveBridge(const std::vector<float> &hSrcUnit) const {
    const auto *br = activeBridge();
    if (!br || int(hSrcUnit.size()) != br->srcDim) return {};
    const int S = br->srcDim;
    const int D = br->dstDim;
    const int R = br->rank;

    // 1. Unit-L2 normalize input & center by muSrc
    double n2 = 0.0;
    for (int i = 0; i < S; ++i) n2 += double(hSrcUnit[static_cast<std::size_t>(i)]) * double(hSrcUnit[static_cast<std::size_t>(i)]);
    const float invS = 1.f / std::max(1e-8f, float(std::sqrt(n2)));

    std::vector<float> t(static_cast<std::size_t>(R), 0.f);
    for (int i = 0; i < S; ++i) {
        const float xc = hSrcUnit[static_cast<std::size_t>(i)] * invS - br->muSrc[static_cast<std::size_t>(i)];
        const float *uRow = br->uLeft.data() + static_cast<std::size_t>(i) * R;
        for (int r = 0; r < R; ++r) t[static_cast<std::size_t>(r)] += xc * uRow[r];
    }

    // 2. Expand into target LLM SelfIE injection space & unit-L2 normalize
    std::vector<float> y = br->muDst;
    for (int r = 0; r < R; ++r) {
        const float tr = t[static_cast<std::size_t>(r)];
        const float *vRow = br->vRight.data() + static_cast<std::size_t>(r) * D;
        for (int j = 0; j < D; ++j) y[static_cast<std::size_t>(j)] += tr * vRow[j];
    }
    double y2 = 0.0;
    for (int j = 0; j < D; ++j) y2 += double(y[static_cast<std::size_t>(j)]) * double(y[static_cast<std::size_t>(j)]);
    const float invY = 1.f / std::max(1e-8f, float(std::sqrt(y2)));
    for (int j = 0; j < D; ++j) y[static_cast<std::size_t>(j)] *= invY;
    return y;
}

void XenobraneFlightItem::schedulePeakDecode(int stepIdx, int dIdx, int primaryId, float localSpikeH,
                                             const std::vector<HoverNeighbor> &cluster, bool immediate) {
    const bool wantVis = m_visualSelfieHoverEnabled && !resolvedApiBaseUrl().isEmpty();
    const bool wantTxt = m_textSelfieEnabled && (activeBridge() != nullptr || !m_decodeEndpoint.isEmpty());
    if (!m_pack || (!wantVis && !wantTxt) || m_steps.empty() ||
        localSpikeH < kSelfIeSpikeThreshold || cluster.empty() ||
        m_playingFlight || m_playingOrbit || m_sweepingLayers) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        return;
    }

    const bool isSub = isHoverSubPeak(primaryId, cluster, localSpikeH);
    const QString key = makePeakDecodeKey(stepIdx, dIdx, primaryId, isSub);
    m_activePeakKey = key;
    m_pendingPeakStep = stepIdx;
    m_pendingPeakDepth = dIdx;
    m_pendingPeakPrimaryId = primaryId;
    m_pendingPeakSub = isSub;
    m_pendingPeakCluster = cluster;

    bool needVis = false;
    if (wantVis) {
        const auto vit = m_hoverVisualCache.constFind(key);
        if (vit == m_hoverVisualCache.constEnd() || (vit->thumb.isNull() && !vit->pending)) {
            needVis = true;
        }
    }
    bool needTxt = false;
    if (wantTxt) {
        const auto tit = m_peakDecodeCache.constFind(key);
        if (tit == m_peakDecodeCache.constEnd() || (tit->conceptText.isEmpty() && !tit->pending && !tit->unloaded)) {
            needTxt = true;
        }
    }
    if (!needVis && !needTxt) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        return;
    }

    if (m_generationBusy) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        return;
    }

    if (immediate) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey = key;
        firePeakDecodeNow();
        return;
    }

    // 380 ms hover dwell: responsive on deliberate inspection, zero GPU churn while sweeping!
    if (m_dwellTargetKey != key || !m_peakDwellTimer.isActive()) {
        m_dwellTargetKey = key;
        m_peakDwellTimer.start(380);
    }
}

void XenobraneFlightItem::firePeakDecodeNow() {
    if (!m_pack || m_steps.empty() ||
        m_pendingPeakStep < 0 || m_pendingPeakStep >= static_cast<int>(m_steps.size()) ||
        m_activePeakKey.isEmpty() || m_generationBusy) {
        return;
    }

    const QString key = m_activePeakKey;
    const int stepIdx = m_pendingPeakStep;
    const int dIdx = std::clamp(m_pendingPeakDepth, 0, std::max(0, m_pack->numTaps - 1));
    const bool isSub = m_pendingPeakSub;
    const int dAnchor = semanticAnchorTap();

    bool isBridged = false;
    std::vector<float> hUnit;
    if (m_spatialProbeActive && !isSub && static_cast<int>(m_spatialProbeRawH.size()) == m_pack->hiddenDim) {
        // Exact full 3072-D pooled spatial patch residual (zero 64-D compression!)
        hUnit = m_spatialProbeRawH;
    } else {
        hUnit = buildPeakResidualVector(stepIdx, dIdx, isSub, m_pendingPeakCluster, &isBridged);
    }
    if (static_cast<int>(hUnit.size()) != m_pack->hiddenDim) return;

    // 1. Native MOSS Visual SelfIE (256x256, 4 steps, try_lock, save_file=false)
    if (m_visualSelfieHoverEnabled && !resolvedApiBaseUrl().isEmpty()) {
        const auto vit = m_hoverVisualCache.constFind(key);
        const bool alreadyReady = (vit != m_hoverVisualCache.constEnd() && (!vit->thumb.isNull() || vit->pending));
        if (!alreadyReady && !(m_inFlightHoverVisKey == key && m_hoverVisualReply)) {
            fireHoverVisualSelfie(key, hUnit, dAnchor, isSub);
        }
    }

    // 2. Cross-Species Text SelfIE (Plato's Key XBRG bridge -> companion local LLM)
    if (m_textSelfieEnabled && (activeBridge() != nullptr || !m_decodeEndpoint.isEmpty())) {
        const auto tit = m_peakDecodeCache.constFind(key);
        const bool alreadyDone = (tit != m_peakDecodeCache.constEnd() &&
                                  (!tit->conceptText.isEmpty() || tit->pending || tit->unloaded));
        if (!alreadyDone && !(m_inFlightPeakKey == key && m_peakReply)) {
            fireCrossSpeciesTextSelfie(key, hUnit, isSub, isBridged);
        }
    }
}

void XenobraneFlightItem::fireHoverVisualSelfie(const QString &visKey, const std::vector<float> &hUnitAnchor,
                                                int anchorTap, bool isSub) {
    if (!m_pack || static_cast<int>(hUnitAnchor.size()) != m_pack->hiddenDim) return;
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) return;

    const auto &pk = *m_pack;
    const int H = pk.hiddenDim;
    const int tap = std::clamp(anchorTap, 0, std::max(0, pk.numTaps - 1));
    const float *muX = pk.muX.data() + static_cast<std::size_t>(tap) * H;

    // Zero-centered unit-L2 contrastive steering direction: delta = unit(h_unit - muX[L22])
    std::vector<float> delta(static_cast<std::size_t>(H));
    double n2 = 0.0;
    for (int i = 0; i < H; ++i) {
        const float v = hUnitAnchor[static_cast<std::size_t>(i)] - muX[i];
        delta[static_cast<std::size_t>(i)] = v;
        n2 += double(v) * double(v);
    }
    const float invN = float(1.0 / std::max(1e-8, std::sqrt(n2)));
    QByteArray raw(static_cast<int>(H * sizeof(float)), Qt::Uninitialized);
    auto *dst32 = reinterpret_cast<float *>(raw.data());
    for (int i = 0; i < H; ++i) dst32[i] = delta[static_cast<std::size_t>(i)] * invN;

    if (m_hoverVisualReply) {
        QNetworkReply *old = m_hoverVisualReply.data();
        m_hoverVisualReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    if (m_hoverVisualCache.size() > 48) {
        m_hoverVisualCache.clear();
    }
    HoverVisualEntry entry;
    entry.isSubPeak = isSub;
    entry.pending = true;
    m_hoverVisualCache.insert(visKey, entry);
    m_inFlightHoverVisKey = visKey;

    QJsonObject payload;
    payload["direction_f32_b64"] = QString::fromLatin1(raw.toBase64());
    payload["strength"] = 0.42;
    payload["width"] = 384;
    payload["height"] = 384;
    payload["seed"] = 7777;
    payload["steps"] = 4;
    payload["try_lock"] = true;
    payload["save_file"] = false;
    payload["prompt"] = QStringLiteral("A detailed photograph of a scene");
    payload["layer_min"] = 14;
    payload["layer_max"] = 28;
    payload["sigma_min"] = 0.45;
    payload["apply_image"] = true;
    payload["apply_text"] = false;

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/render_peak"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(15000);

    const std::uint64_t reqGen = m_flightGen;
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_hoverVisualReply = reply;

    connect(reply, &QNetworkReply::finished, this, [this, reply, visKey, isSub, reqGen]() {
        if (m_hoverVisualReply == reply) {
            m_hoverVisualReply = nullptr;
            m_inFlightHoverVisKey.clear();
        }
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();

        if (reqGen != m_flightGen) return;

        HoverVisualEntry res;
        res.isSubPeak = isSub;
        res.pending = false;
        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                const QByteArray pngBytes = QByteArray::fromBase64(obj.value("b64_json").toString().toLatin1());
                QImage img;
                if (img.loadFromData(pngBytes, "PNG")) {
                    res.thumb = img;
                    res.latencyMs = obj.value("total_ms").toDouble(0.0);
                } else {
                    res.failed = true;
                }
            } else if (obj.value("busy").toBool(false)) {
                res.busy = true;
            } else {
                res.failed = true;
            }
        } else {
            res.failed = true;
        }
        m_hoverVisualCache.insert(visKey, res);
        emit hoverChanged();
        update();
    });

    emit hoverChanged();
    update();
}

void XenobraneFlightItem::fireCrossSpeciesTextSelfie(const QString &txtKey, const std::vector<float> &hUnitAnchor,
                                                     bool isSub, bool isBridged) {
    const auto *br = activeBridge();
    QString endpoint = br ? br->endpointUrl : m_decodeEndpoint;
    if (endpoint.isEmpty()) return;

    std::vector<float> vec;
    if (br) {
        vec = projectThroughActiveBridge(hUnitAnchor);
        if (int(vec.size()) != br->dstDim) return;
    } else {
        vec = hUnitAnchor;
    }

    QByteArray rawBytes(static_cast<int>(vec.size() * sizeof(std::uint16_t)), Qt::Uninitialized);
    auto *dst16 = reinterpret_cast<std::uint16_t *>(rawBytes.data());
    for (std::size_t i = 0; i < vec.size(); ++i) {
        dst16[i] = f32ToF16Bits(vec[i]);
    }

    QJsonObject payload;
    payload["vec_f16_b64"] = QString::fromLatin1(rawBytes.toBase64());
    payload["max_tokens"] = 8;
    payload["wait"] = false;
    if (br) {
        payload["inject_block"] = br->injectBlock;
        payload["patch_scale"] = double(br->patchScale);
        payload["patch_blend"] = double(br->patchBlend);
        payload["style"] = br->style;
    }

    if (m_peakReply) {
        QNetworkReply *old = m_peakReply.data();
        m_peakReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    PeakDecodeEntry entry;
    entry.isSubPeak = isSub;
    entry.isBridged = isBridged || (br != nullptr);
    entry.pending = true;
    m_peakDecodeCache.insert(txtKey, entry);
    m_inFlightPeakKey = txtKey;

    QNetworkRequest req{QUrl(endpoint)};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(5000);

    const std::uint64_t reqGen = m_flightGen;
    const QString brLabel = br ? br->shortName : QStringLiteral("LLM");
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_peakReply = reply;

    connect(reply, &QNetworkReply::finished, this, [this, reply, txtKey, isSub, isBridged, reqGen, brLabel]() {
        if (m_peakReply == reply) {
            m_peakReply = nullptr;
            m_inFlightPeakKey.clear();
        }
        const int httpStatus = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();

        if (reqGen != m_flightGen) {
            emit hoverChanged();
            return;
        }

        PeakDecodeEntry res;
        res.isSubPeak = isSub;
        res.isBridged = isBridged;
        res.pending = false;

        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                res.conceptText = obj.value("concept").toString().trimmed();
                res.raw = obj.value("raw").toString().trimmed();
                res.latencyMs = obj.value("prefill_ms").toDouble(0.0) + obj.value("decode_ms").toDouble(0.0);
                if (res.conceptText.isEmpty()) res.failed = true;
            } else if (obj.value("busy").toBool(false)) {
                res.busy = true;
                res.statusNote = brLabel + QStringLiteral(" busy");
            } else {
                res.failed = true;
                res.statusNote = obj.value("error").toString(brLabel + QStringLiteral(" error"));
            }
        } else if (httpStatus == 503) {
            res.unloaded = true;
            res.statusNote = brLabel + QStringLiteral(" unloaded");
        } else {
            res.unloaded = true;
            res.statusNote = brLabel + QStringLiteral(" offline");
        }

        m_peakDecodeCache.insert(txtKey, res);
        if (txtKey == m_activePeakKey) {
            refreshHoverTextFromPeakCache();
        }
        emit hoverChanged();
        update();
    });

    emit hoverChanged();
    update();
}

void XenobraneFlightItem::refreshHoverTextFromPeakCache() {
    if (!m_pack || !m_hoverFocus.active || m_hoverFocus.cluster.empty() || m_steps.empty()) return;
    if (m_activePeakKey.isEmpty()) return;
    const auto it = m_peakDecodeCache.constFind(m_activePeakKey);
    if (it == m_peakDecodeCache.constEnd() || it->conceptText.isEmpty()) return;

    const auto &pk = *m_pack;
    const int cid = m_hoverFocus.primaryId;
    if (cid < 0 || cid >= pk.numConcepts) return;
    const auto &c = pk.concepts[static_cast<std::size_t>(cid)];
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
    const QString layerLbl = (dIdx < pk.tapLabels.size()) ? compactLayerLabel(pk.tapLabels[dIdx]) : QString("D%1").arg(dIdx);
    const int spikePct = int(std::round(clampf(std::max(m_hoverFocus.hitH, m_hoverFocus.primaryPeakH), 0.f, 1.f) * 100.f));
    m_hoverText = QString("SelfIE: %1  ·  %2  ·  spike %3%  (near: %4)")
                      .arg(it->conceptText, layerLbl)
                      .arg(spikePct)
                      .arg(c.name);
}

// ── Interactive Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch-Steer ───

QVariantList XenobraneFlightItem::sculptPins() const {
    QVariantList out;
    out.reserve(static_cast<int>(m_sculptPins.size()));
    for (const auto &p : m_sculptPins) {
        QVariantMap m;
        m["id"] = p.id;
        m["label"] = p.label;
        m["conceptId"] = p.conceptId;
        m["strength"] = double(p.strength);
        m["locked"] = p.locked;
        m["native"] = p.hasNativeVec;
        m["color"] = p.color.name();
        out.push_back(m);
    }
    return out;
}

int XenobraneFlightItem::lockedPinCount() const {
    int n = 0;
    for (const auto &p : m_sculptPins) {
        if (p.locked && std::abs(p.strength) >= 0.05f) ++n;
    }
    return n;
}

void XenobraneFlightItem::setSculptMode(const QString &mode) {
    const QString norm = (mode.trimmed().toLower() == QStringLiteral("impulse"))
                             ? QStringLiteral("impulse")
                             : QStringLiteral("sustained");
    if (m_sculptMode == norm) return;
    m_sculptMode = norm;
    emit sculptChanged();
}

std::vector<float> XenobraneFlightItem::buildContrastiveVecFromZ64(const float z64[64]) {
    if (!m_pack) return {};
    const auto &pk = *m_pack;
    const int dAnchor = sculptAnchorTap();
    ensureTapPinv(dAnchor);
    const int H = pk.hiddenDim;
    if (dAnchor < 0 || dAnchor >= static_cast<int>(m_tapPinv.size()) ||
        static_cast<int>(m_tapPinv[static_cast<std::size_t>(dAnchor)].size()) != 64 * H) {
        return {};
    }
    const float *muT = pk.muT.data() + static_cast<std::size_t>(dAnchor) * 64;
    const float *pinv = m_tapPinv[static_cast<std::size_t>(dAnchor)].data();
    float zc[64];
    for (int k = 0; k < 64; ++k) zc[k] = z64[k] - muT[k];

    // Pure zero-centered contrastive direction: delta_h = (z - mu_T) @ W_PK^+ (do NOT add mu_X back!)
    std::vector<float> out(static_cast<std::size_t>(H), 0.f);
    for (int k = 0; k < 64; ++k) {
        const float zk = zc[k];
        const float *pRow = pinv + static_cast<std::size_t>(k) * H;
        for (int i = 0; i < H; ++i) {
            out[static_cast<std::size_t>(i)] += zk * pRow[i];
        }
    }
    double sq = 0.0;
    for (int i = 0; i < H; ++i) {
        sq += double(out[static_cast<std::size_t>(i)]) * double(out[static_cast<std::size_t>(i)]);
    }
    const double rms = std::sqrt(sq / double(H) + 1e-12);
    if (rms < 1e-7) return {};
    const float invRms = float(1.0 / rms);
    for (float &v : out) v *= invRms;
    return out;
}

QJsonObject XenobraneFlightItem::serializeSculptPinJson(const SculptPin &pin) const {
    // Normalize pin.steerVec to exact unit-L2 for Qwedit's RMS-matched excitation & orthogonal ablation
    double n2 = 0.0;
    for (float v : pin.steerVec) {
        if (std::isfinite(v)) n2 += double(v) * double(v);
    }
    const float invN = float(1.0 / std::max(1e-8, std::sqrt(n2)));
    QByteArray raw(static_cast<int>(pin.steerVec.size() * sizeof(float)), Qt::Uninitialized);
    auto *dst32 = reinterpret_cast<float *>(raw.data());
    for (std::size_t i = 0; i < pin.steerVec.size(); ++i) {
        dst32[i] = std::isfinite(pin.steerVec[i]) ? (pin.steerVec[i] * invN) : 0.f;
    }

    const bool isAblate = (pin.strength < 0.f);
    // Empirically calibrated visual DiT strength (applied over semantic steps sigma >= 0.35 so
    // late detail/contrast polish remains crisp without washing out!)
    const double effStrength = isAblate
                                   ? std::min(1.5, double(-pin.strength) * 0.75)
                                   : double(pin.strength) * 0.28;

    QJsonObject obj;
    obj["id"] = pin.id;
    obj["label"] = pin.label;
    obj["strength"] = effStrength;
    obj["ablate"] = isAblate;
    obj["layer_min"] = kSculptDefaultLayerStart;
    obj["layer_max"] = kSculptDefaultLayerEnd;
    obj["apply_image"] = true;
    obj["apply_text"] = false;
    obj["sigma_min"] = 0.35;
    obj["sigma_max"] = 2.0;
    if (m_spatialSculptScoped && m_spatialProbeActive) {
        obj["box"] = QJsonArray{double(m_spatialBoxX0), double(m_spatialBoxY0),
                                double(m_spatialBoxX1), double(m_spatialBoxY1)};
    } else {
        obj["box"] = QJsonArray{0.0, 0.0, 1.0, 1.0};
    }
    obj["direction_f32_b64"] = QString::fromLatin1(raw.toBase64());
    return obj;
}

void XenobraneFlightItem::extractConceptQuery(const QString &queryText) {
    const QString q = queryText.trimmed();
    if (!m_pack || q.isEmpty()) return;
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) {
        m_sculptStatus = QStringLiteral("Server offline — click + on any search result for 0 ms W_PK^+ sculpt");
        emit sculptChanged();
        return;
    }

    if (m_extractReply) {
        QNetworkReply *old = m_extractReply.data();
        m_extractReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    const auto &pk = *m_pack;
    const int dAnchor = sculptAnchorTap();
    const int anchorBlock = (dAnchor >= 0 && dAnchor < static_cast<int>(pk.tapBlocks.size()))
                                ? pk.tapBlocks[static_cast<std::size_t>(dAnchor)]
                                : kSculptAnchorTargetBlock;

    QJsonObject payload;
    payload["prompt"] = q;

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/extract"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(30000);

    m_sculptStatus = QString("Extracting MOSS DiT vector for \"%1\" at L%2…").arg(q.left(28)).arg(anchorBlock);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_extractReply = reply;
    emit sculptChanged();

    connect(reply, &QNetworkReply::finished, this, [this, reply, q, dAnchor, anchorBlock]() {
        if (m_extractReply == reply) m_extractReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();

        if (!m_pack || netErr != QNetworkReply::NoError || body.isEmpty()) {
            m_sculptStatus = QString("Extract failed (%1)").arg(
                netErr == QNetworkReply::NoError ? QStringLiteral("empty response") : QStringLiteral("server busy/offline"));
            emit sculptChanged();
            return;
        }

        const QJsonObject obj = QJsonDocument::fromJson(body).object();
        const int H = m_pack->hiddenDim;
        const int respTaps = std::max(1, obj.value("num_taps").toInt(1));
        const QJsonArray tlArr = obj.value("tap_layers").toArray();
        int respTapIdx = 0;
        int bestDist = 9999;
        for (int ti = 0; ti < tlArr.size(); ++ti) {
            const int dist = std::abs(tlArr[ti].toInt() - anchorBlock);
            if (dist < bestDist) {
                bestDist = dist;
                respTapIdx = ti;
            }
        }
        respTapIdx = std::clamp(respTapIdx, 0, respTaps - 1);

        const QByteArray raw = QByteArray::fromBase64(obj.value("taps_f16_b64").toString().toLatin1());
        const int needBytes = static_cast<int>(sizeof(std::uint16_t)) * (respTapIdx + 1) * H;
        if (raw.size() < needBytes) {
            m_sculptStatus = QStringLiteral("Extract payload dimension mismatch");
            emit sculptChanged();
            return;
        }

        // 1. Decode [H] FP16 from anchor tap -> unit-L2 -> subtract muX[dAnchor] for zero-centered contrastive direction!
        std::vector<float> h(static_cast<std::size_t>(H));
        const auto *src16 = reinterpret_cast<const std::uint16_t *>(raw.constData()) +
                            static_cast<std::size_t>(respTapIdx) * static_cast<std::size_t>(H);
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) {
            const float v = f16BitsToF32(src16[i]);
            const float fv = std::isfinite(v) ? v : 0.f;
            h[static_cast<std::size_t>(i)] = fv;
            n2 += double(fv) * double(fv);
        }
        const float invN = 1.f / std::max(1e-8f, float(std::sqrt(n2)));

        const auto &pk = *m_pack;
        const float *muX = pk.muX.data() + static_cast<std::size_t>(dAnchor) * H;
        std::vector<float> hCentered(static_cast<std::size_t>(H));
        double cSq = 0.0;
        for (int i = 0; i < H; ++i) {
            const float d = h[static_cast<std::size_t>(i)] * invN - muX[i];
            hCentered[static_cast<std::size_t>(i)] = d;
            cSq += double(d) * double(d);
        }

        // 2. Project into 64-D Xenobrane via Plato's Key W_PK[dAnchor]
        const float *wPk = pk.wPk.data() + static_cast<std::size_t>(dAnchor) * H * 64;
        const float *muT = pk.muT.data() + static_cast<std::size_t>(dAnchor) * 64;
        std::array<float, 64> z64{};
        for (int k = 0; k < 64; ++k) z64[static_cast<std::size_t>(k)] = muT[k];
        for (int i = 0; i < H; ++i) {
            const float x = hCentered[static_cast<std::size_t>(i)];
            const float *wRow = wPk + static_cast<std::size_t>(i) * 64;
            for (int k = 0; k < 64; ++k) z64[static_cast<std::size_t>(k)] += x * wRow[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < 64; ++k) zSq += z64[static_cast<std::size_t>(k)] * z64[static_cast<std::size_t>(k)];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < 64; ++k) z64[static_cast<std::size_t>(k)] *= invZ;

        // Normalize contrastive steering direction to exact unit-RMS
        const double rms = std::sqrt(cSq / double(H) + 1e-12);
        const float invRms = float(1.0 / std::max(1e-7, rms));
        for (float &v : hCentered) v *= invRms;

        // 3. Find Top-7 nearest concepts in the 10K map + exact 3D brane coordinates
        const int C = pk.numConcepts;
        const int nTop = std::min(7, C);
        int topIdx[7]{};
        float topVal[7];
        for (int r = 0; r < nTop; ++r) topVal[r] = -9.f;
        for (int i = 0; i < C; ++i) {
            const float *u = pk.uXeno.data() + static_cast<std::size_t>(i) * 64;
            float dot = 0.f;
            for (int k = 0; k < 64; ++k) dot += u[k] * z64[static_cast<std::size_t>(k)];
            if (dot > topVal[nTop - 1]) {
                int pos = nTop - 1;
                while (pos > 0 && dot > topVal[pos - 1]) {
                    topVal[pos] = topVal[pos - 1];
                    topIdx[pos] = topIdx[pos - 1];
                    --pos;
                }
                topVal[pos] = dot;
                topIdx[pos] = i;
            }
        }

        float u3[3];
        computeAttractorFromZ(z64.data(), u3);
        float lon = 0.f, lat = 0.f;
        unitToLonLat(u3[0], u3[1], u3[2], lon, lat);

        m_hasLastExtracted = true;
        m_lastExtractedLabel = q.left(34);
        m_lastExtractedLon = lon;
        m_lastExtractedLat = lat;
        m_lastExtractedZ64 = z64;
        m_lastExtractedVec = std::move(hCentered);

        m_extractedMatches.clear();
        {
            QVariantMap exact;
            exact["id"] = -1;
            exact["isExtracted"] = true;
            exact["name"] = m_lastExtractedLabel;
            exact["domain"] = QString("Exact %1-D").arg(H);
            exact["color"] = QStringLiteral("#34d399");
            exact["cos"] = 1.0;
            m_extractedMatches.push_back(exact);
        }
        for (int r = 0; r < nTop; ++r) {
            const int cid = topIdx[r];
            const auto &c = pk.concepts[static_cast<std::size_t>(cid)];
            QString colHex = QStringLiteral("#c084fc");
            if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
                colHex = pk.domains[static_cast<std::size_t>(c.domainIdx)].color.name();
            }
            QVariantMap m;
            m["id"] = cid;
            m["isExtracted"] = false;
            m["name"] = c.name;
            m["domain"] = shortDomainName(c.domain);
            m["color"] = colHex;
            m["cos"] = double(topVal[r]);
            m_extractedMatches.push_back(m);
        }

        // Automatically drop/highlight a draggable 3D sculpt handle right at this extracted concept!
        addSculptPinFromExtracted(1.0);
        if (nTop > 0) {
            m_sculptStatus = QString("Mapped \"%1\" (near: %2 %3%4) · drag 3D orb ↑/↓")
                                 .arg(m_lastExtractedLabel, pk.concepts[static_cast<std::size_t>(topIdx[0])].name,
                                      topVal[0] >= 0.f ? "+" : "")
                                 .arg(topVal[0], 0, 'f', 2);
        } else {
            m_sculptStatus = QString("Mapped \"%1\" · drag 3D orb ↑/↓").arg(m_lastExtractedLabel);
        }
        emit sculptChanged();
        update();
    });
}

void XenobraneFlightItem::addSculptPinFromExtracted(double initialStrength) {
    if (!m_pack || !m_hasLastExtracted || static_cast<int>(m_lastExtractedVec.size()) != m_pack->hiddenDim) return;
    const float str = float(std::clamp(initialStrength, kSculptMinStrength, kSculptMaxStrength));

    for (auto &p : m_sculptPins) {
        if (p.conceptId == -1 && p.label.compare(m_lastExtractedLabel, Qt::CaseInsensitive) == 0) {
            p.lon = m_lastExtractedLon;
            p.lat = m_lastExtractedLat;
            p.z64 = m_lastExtractedZ64;
            p.steerVec = m_lastExtractedVec;
            p.strength = str;
            p.hasNativeVec = true;
            m_sculptPreviewActive = true;
            syncFrame(true);
            if (p.locked) syncSculptLocksToServer();
            emit sculptPinsChanged();
            emit sculptChanged();
            update();
            return;
        }
    }

    SculptPin pin;
    pin.id = QString("q_%1").arg(m_nextSculptId++);
    pin.label = m_lastExtractedLabel;
    pin.conceptId = -1;
    pin.lon = m_lastExtractedLon;
    pin.lat = m_lastExtractedLat;
    pin.color = QColor("#34d399");
    pin.strength = str;
    pin.locked = false;
    pin.hasNativeVec = true;
    pin.z64 = m_lastExtractedZ64;
    pin.steerVec = m_lastExtractedVec;
    m_sculptPins.push_back(std::move(pin));
    m_sculptPreviewActive = true;
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void XenobraneFlightItem::addSculptPinFromConcept(int conceptId, double initialStrength) {
    if (!m_pack || conceptId < 0 || conceptId >= m_pack->numConcepts) return;
    const auto &pk = *m_pack;
    const float str = float(std::clamp(initialStrength, kSculptMinStrength, kSculptMaxStrength));

    for (auto &p : m_sculptPins) {
        if (p.conceptId == conceptId) {
            p.strength = str;
            m_sculptPreviewActive = true;
            syncFrame(true);
            if (p.locked) syncSculptLocksToServer();
            emit sculptPinsChanged();
            emit sculptChanged();
            update();
            return;
        }
    }

    std::array<float, 64> z64{};
    const float *u = pk.uXeno.data() + static_cast<std::size_t>(conceptId) * 64;
    std::memcpy(z64.data(), u, 64 * sizeof(float));

    std::vector<float> steerVec = buildContrastiveVecFromZ64(z64.data());
    if (static_cast<int>(steerVec.size()) != pk.hiddenDim) return;

    const auto &c = pk.concepts[static_cast<std::size_t>(conceptId)];
    QColor col("#34d399");
    if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
        col = pk.domains[static_cast<std::size_t>(c.domainIdx)].color;
    }

    SculptPin pin;
    pin.id = QString("c_%1").arg(conceptId);
    pin.label = c.name.left(30);
    pin.conceptId = conceptId;
    pin.lon = pk.lon[static_cast<std::size_t>(conceptId)];
    pin.lat = pk.lat[static_cast<std::size_t>(conceptId)];
    pin.color = col;
    pin.strength = str;
    pin.locked = false;
    pin.hasNativeVec = false;
    pin.z64 = z64;
    pin.steerVec = std::move(steerVec);
    m_sculptPins.push_back(std::move(pin));
    m_sculptPreviewActive = true;
    m_sculptStatus = QString("Sculpt handle on \"%1\" (W_PK^+) · drag 3D orb ↑/↓").arg(c.name.left(28));
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void XenobraneFlightItem::setSculptPinStrength(const QString &pinId, double strength, bool commitLock) {
    const float next = float(std::clamp(strength, kSculptMinStrength, kSculptMaxStrength));
    for (auto &p : m_sculptPins) {
        if (p.id == pinId) {
            const bool changed = std::abs(p.strength - next) >= 1e-4f;
            if (changed) {
                p.strength = next;
                m_sculptPreviewActive = true;
                syncFrame(false);
                emit sculptPinStrengthChanged(p.id, double(p.strength));
                update();
            }
            if (commitLock && p.locked) {
                syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
                emit sculptChanged();
            }
            return;
        }
    }
}

void XenobraneFlightItem::toggleSculptPinLock(const QString &pinId) {
    for (auto &p : m_sculptPins) {
        if (p.id == pinId) {
            p.locked = !p.locked;
            if (p.locked && std::abs(p.strength) < 0.08f) {
                p.strength = 1.0f;
                m_sculptPreviewActive = true;
                syncFrame(false);
            }
            syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
            emit sculptPinsChanged();
            emit sculptChanged();
            update();
            return;
        }
    }
}

void XenobraneFlightItem::removeSculptPin(const QString &pinId) {
    bool removedLocked = false;
    for (auto it = m_sculptPins.begin(); it != m_sculptPins.end(); ++it) {
        if (it->id == pinId) {
            removedLocked = it->locked;
            m_sculptPins.erase(it);
            break;
        }
    }
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_sculptPreviewActive = !m_sculptPins.empty();
    if (removedLocked) {
        syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
    }
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void XenobraneFlightItem::clearSculptPins() {
    const bool hadLocks = (lockedPinCount() > 0);
    m_sculptPins.clear();
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_sculptPreviewActive = false;
    m_sculptStatus.clear();
    if (hadLocks) {
        syncSculptLocksToServer(/*forceClear=*/true);
    }
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void XenobraneFlightItem::clearGhostFork() {
    if (m_ghostRibbon.empty() && m_branchStepIdx < 0) return;
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();
    emit sculptChanged();
    update();
}

void XenobraneFlightItem::syncSculptLocksToServer(bool forceClear) {
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) return;

    if (m_lockReply) {
        QNetworkReply *old = m_lockReply.data();
        m_lockReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    QJsonObject payload;
    QJsonArray locksArr;
    if (!forceClear) {
        for (const auto &p : m_sculptPins) {
            if (p.locked && std::abs(p.strength) >= 0.05f && !p.steerVec.empty()) {
                locksArr.push_back(serializeSculptPinJson(p));
            }
        }
    }
    payload["locks"] = locksArr;

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/sculpt_locks"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(10000);

    const int nLocked = locksArr.size();
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_lockReply = reply;

    connect(reply, &QNetworkReply::finished, this, [this, reply, nLocked]() {
        if (m_lockReply == reply) m_lockReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();
        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                m_sculptStatus = (nLocked == 0)
                                     ? QStringLiteral("All DiT sculpt locks cleared")
                                     : QString("LOCKED %1 visual lock%2 on MOSS DiT (L%3-L%4)")
                                           .arg(nLocked)
                                           .arg(nLocked == 1 ? "" : "s")
                                           .arg(kSculptDefaultLayerStart)
                                           .arg(kSculptDefaultLayerEnd);
            }
        } else {
            m_sculptStatus = QStringLiteral("Failed to sync sculpt locks to qwedit-serve");
        }
        emit sculptChanged();
    });
}

void XenobraneFlightItem::runBranchFromCurrentToken() {
    if (!m_pack || m_steps.empty() || m_branchReply) return;
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) {
        m_sculptStatus = QStringLiteral("Cannot branch: server is offline or model unloaded");
        emit sculptChanged();
        return;
    }

    const int nT = static_cast<int>(m_steps.size());
    const int curIdx = std::clamp(int(std::round(m_playT)), 0, nT - 1);
    const int branchPos = m_steps[static_cast<std::size_t>(curIdx)].pos;

    // 1. Snapshot original trajectory into translucent Ghost Fork Ribbon before truncating
    m_ghostRibbon.clear();
    m_ghostRibbon.reserve(static_cast<std::size_t>(nT));
    for (int i = 0; i < nT; ++i) {
        m_ghostRibbon.push_back(m_steps[static_cast<std::size_t>(i)].pos3);
    }
    m_branchStepIdx = curIdx;

    // 2. Truncate flight to [0..curIdx] and prepare for seamless ITAP/IXEN continuation at pos = branchPos + 1
    clearPeakDecodeState();
    while (static_cast<int>(m_steps.size()) > curIdx + 1) {
        m_steps.pop_back();
    }
    m_lastIngestedPos = branchPos;
    m_playT = double(curIdx);
    m_liveFollow = true;
    m_playingFlight = false;
    m_sculptPreviewActive = false;  // Let real post-branch activations paint the terrain!
    rebuildTokenList();
    syncFrame(true);

    // 3. Serialize ONLY unlocked non-zero pins (locked pins are already active in server base_specs!)
    QJsonArray pinsArr;
    QStringList descParts;
    for (const auto &p : m_sculptPins) {
        if (std::abs(p.strength) < 0.05f || p.steerVec.empty()) continue;
        if (!p.locked) {
            pinsArr.push_back(serializeSculptPinJson(p));
        }
        descParts.push_back(QString("%1%2 %3%4")
                                .arg(p.strength >= 0.f ? "+" : "")
                                .arg(p.strength, 0, 'f', 1)
                                .arg(p.label.left(18))
                                .arg(p.locked ? " [LOCK]" : ""));
    }
    m_branchSummary = descParts.isEmpty() ? QStringLiteral("resample") : descParts.join(", ");

    QJsonObject payload;
    payload["branch_at_pos"] = branchPos;
    payload["mode"] = m_sculptMode;
    payload["max_tokens"] = 512;
    payload["suppress_prefill_taps"] = true;
    payload["pins"] = pinsArr;

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/xenobrane/branch_steer"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(180000);

    m_sculptStatus = QString("Branching from tok %1 (pos %2) · %3…")
                         .arg(curIdx + 1)
                         .arg(branchPos)
                         .arg(m_branchSummary.left(42));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_branchReply = reply;
    emit sculptChanged();
    update();

    connect(reply, &QNetworkReply::finished, this, [this, reply, curIdx]() {
        if (m_branchReply == reply) m_branchReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();

        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                const int genN = obj.value("generated_tokens").toInt(0);
                const double tps = obj.value("decode_tps").toDouble(0.0);
                m_sculptStatus = QString("Forked +%1 tok from tok %2 (%3 tok/s) · %4")
                                     .arg(genN)
                                     .arg(curIdx + 1)
                                     .arg(tps, 0, 'f', 1)
                                     .arg(m_branchSummary.left(34));
            } else {
                m_sculptStatus = QString("Branch error: %1").arg(obj.value("error").toString("unknown"));
            }
        } else {
            m_sculptStatus = QString("Branch request failed (HTTP/network error)");
        }
        emit sculptChanged();
        update();
    });
}

int XenobraneFlightItem::hitTestSculptHandle(const QPointF &pos) const {
    int best = -1;
    double bestDist = 18.0;
    for (int i = 0; i < static_cast<int>(m_sculptPins.size()); ++i) {
        const auto &p = m_sculptPins[static_cast<std::size_t>(i)];
        if (!p.handleVisible) continue;
        const double d = std::hypot(pos.x() - p.handleScr.x(), pos.y() - p.handleScr.y());
        if (d < bestDist) {
            bestDist = d;
            best = i;
        } else if (p.pillRect.adjusted(-3, -2, 3, 2).contains(pos) && best < 0) {
            best = i;
        }
    }
    return best;
}

void XenobraneFlightItem::drawSculptHandles(QPainter *painter, int W, int H, float wEase) {
    if (!m_pack || m_sculptPins.empty()) return;
    QFont pf("monospace", 8, QFont::Bold);
    QFontMetrics pfm(pf);

    for (int i = 0; i < static_cast<int>(m_sculptPins.size()); ++i) {
        auto &pin = m_sculptPins[static_cast<std::size_t>(i)];
        pin.handleVisible = false;

        const float hSurf = sampleGrid(m_curZAct, pin.lon, pin.lat);
        // Orb floats above surface and moves vertically with strength so dragging up/down feels direct!
        const float hOrb = hSurf + 0.20f + 0.12f * clampf(pin.strength, -1.2f, 2.5f);

        float bwx, bwy, bwz, brx, bry, brz, bsx, bsy, bzd;
        mapWorldPos(pin.lon, pin.lat, hSurf + 0.015f, 0.f, kActHScale, wEase, bwx, bwy, bwz);
        rotWorld(bwx, bwy, bwz, brx, bry, brz);
        if (wEase > 0.55f && brz < -0.10f) continue;
        if (!projectPt(brx, bry, brz, float(W), float(H), wEase, bsx, bsy, bzd)) continue;

        float hwx, hwy, hwz, hrx, hry, hrz, hsx, hsy, hzd;
        mapWorldPos(pin.lon, pin.lat, hOrb, 0.f, kActHScale, wEase, hwx, hwy, hwz);
        rotWorld(hwx, hwy, hwz, hrx, hry, hrz);
        if (!projectPt(hrx, hry, hrz, float(W), float(H), wEase, hsx, hsy, hzd)) continue;

        const QPointF basePt(bsx, bsy);
        const QPointF orbPt(hsx, hsy);
        const bool isPos = (pin.strength > 0.04f);
        const bool isNeg = (pin.strength < -0.04f);
        const bool isActive = (m_draggingPinIdx == i || m_hoveredPinIdx == i);

        QColor col = isPos ? (pin.locked ? QColor("#fbbf24") : QColor("#34d399"))
                           : (isNeg ? (pin.locked ? QColor("#e879f9") : QColor("#818cf8"))
                                    : QColor("#d8c9f7"));

        // 1. Base footprint ring on brane terrain
        const double baseR = isNeg ? 10.5 : 8.5;
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(col, isActive ? 2.2 : 1.5, isNeg ? Qt::DashLine : Qt::SolidLine));
        painter->drawEllipse(basePt, baseR, baseR * 0.62);

        // 2. Vertical glowing sculpt energy stem
        const double beamW = 2.0 + 1.4 * std::min(2.0, double(std::abs(pin.strength)));
        QColor glowCol = col;
        glowCol.setAlpha(95);
        painter->setPen(QPen(glowCol, beamW + 4.0, Qt::SolidLine, Qt::RoundCap));
        painter->drawLine(basePt, orbPt);
        painter->setPen(QPen(col, beamW, Qt::SolidLine, Qt::RoundCap));
        painter->drawLine(basePt, orbPt);

        // 3. Draggable 3D orb handle + pulsing lock/hover halo
        const double orbR = isActive ? 8.8 : 7.4;
        if (pin.locked || isActive) {
            const double pulse = orbR + 3.2 + 1.8 * std::sin(m_animSec * 7.0 + i);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(col, pin.locked ? 2.0 : 1.5));
            painter->drawEllipse(orbPt, pulse, pulse);
        }
        painter->setBrush(QColor(15, 8, 28, 245));
        painter->setPen(QPen(col, isActive ? 2.6 : 2.0));
        painter->drawEllipse(orbPt, orbR, orbR);

        // Crisp directional glyph inside handle orb
        painter->setFont(pf);
        painter->setPen(col);
        const QString glyph = isPos ? QString::fromUtf8("▲")
                                    : (isNeg ? QString::fromUtf8("▼") : QString::fromUtf8("≡"));
        painter->drawText(QRectF(orbPt.x() - orbR, orbPt.y() - orbR, orbR * 2.0, orbR * 2.0),
                          Qt::AlignCenter, glyph);

        // 4. Floating smoked-amethyst tag pill beside handle orb
        const QString strTxt = QString("%1%2")
                                   .arg(pin.strength >= 0.f ? "+" : "")
                                   .arg(pin.strength, 0, 'f', 1);
        const QString tag = QString("%1 %2 %3%4")
                                .arg(isNeg ? QString::fromUtf8("⊘") : (isPos ? QString::fromUtf8("▲") : QStringLiteral("·")))
                                .arg(strTxt)
                                .arg(pin.label.left(20))
                                .arg(pin.locked ? QStringLiteral(" [LOCK]") : QString());
        const double tw = pfm.horizontalAdvance(tag) + 12.0;
        const double th = 18.0;
        double px = orbPt.x() + 13.0;
        if (px + tw > W - 10.0) px = orbPt.x() - tw - 13.0;
        const QRectF pill(std::clamp(px, 8.0, std::max(8.0, double(W) - tw - 8.0)),
                          std::clamp(orbPt.y() - th * 0.5, 48.0, std::max(48.0, double(H) - th - 10.0)),
                          tw, th);
        painter->setBrush(QColor(15, 8, 28, 242));
        painter->setPen(QPen(col, (pin.locked || isActive) ? 1.8 : 1.2));
        painter->drawRoundedRect(pill, 4.0, 4.0);
        painter->setPen(isActive ? QColor("#ffffff") : col);
        painter->drawText(pill, Qt::AlignCenter, tag);

        pin.baseScr = basePt;
        pin.handleScr = orbPt;
        pin.pillRect = pill;
        pin.handleVisible = true;
    }
}

void XenobraneFlightItem::resolveHoverFocus(const QPointF &pos, bool triggerRepaint) {
    const bool prevActive = m_hoverFocus.active;
    const int prevPrimaryId = m_hoverFocus.primaryId;
    const QString prevText = m_hoverText;
    const int prevPinIdx = m_hoveredPinIdx;

    m_hoveredPinIdx = -1;
    if (m_hoverInside && !m_dragging && m_draggingPinIdx < 0) {
        m_hoveredPinIdx = hitTestSculptHandle(pos);
    }
    if (m_hoveredPinIdx >= 0 && m_hoveredPinIdx < static_cast<int>(m_sculptPins.size())) {
        const auto &pin = m_sculptPins[static_cast<std::size_t>(m_hoveredPinIdx)];
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoverFocus = HoverFocus{};
        m_hoverConcepts.clear();
        m_hoverText = QString("Drag ↑ excite / ↓ ablate: %1 (%2%3)%4")
                          .arg(pin.label, pin.strength >= 0.f ? "+" : "")
                          .arg(pin.strength, 0, 'f', 1)
                          .arg(pin.locked ? QStringLiteral(" [LOCKED]") : QString());
        setCursor(Qt::SizeVerCursor);
        if (prevActive || prevText != m_hoverText || prevPinIdx != m_hoveredPinIdx) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }
    if (m_draggingPinIdx < 0) {
        setCursor(Qt::ArrowCursor);
    }

    auto clearHover = [&]() {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoverFocus = HoverFocus{};
        m_hoverConcepts.clear();
        m_hoverText.clear();
        if (prevActive || !prevText.isEmpty()) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
    };

    if (!m_pack || m_fb.isNull() || m_pickH.empty()) {
        clearHover();
        return;
    }

    const int W = m_fb.width();
    const int H = m_fb.height();
    const int mx = int(std::round(pos.x()));
    const int my = int(std::round(pos.y()));
    if (mx < 0 || mx >= W || my < 0 || my >= H) {
        clearHover();
        return;
    }

    // Exact active-brane surface lookup with small 4px fallback for razor-sharp mountain ridges
    int hitIdx = -1;
    const int centerIdx = my * W + mx;
    if (m_pickH[static_cast<std::size_t>(centerIdx)] >= 0.f) {
        hitIdx = centerIdx;
    } else {
        static constexpr int kOff[12][2] = {
            {2, 0}, {-2, 0}, {0, 2}, {0, -2},
            {3, 3}, {-3, 3}, {3, -3}, {-3, -3},
            {4, 0}, {-4, 0}, {0, 4}, {0, -4}
        };
        for (const auto &o : kOff) {
            const int nx = mx + o[0], ny = my + o[1];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                const int idx = ny * W + nx;
                if (m_pickH[static_cast<std::size_t>(idx)] >= 0.f) {
                    hitIdx = idx;
                    break;
                }
            }
        }
    }

    if (hitIdx < 0) {
        clearHover();
        return;
    }

    const float hitLon = m_pickLon[static_cast<std::size_t>(hitIdx)];
    const float hitLat = m_pickLat[static_cast<std::size_t>(hitIdx)];
    const float hitH = m_pickH[static_cast<std::size_t>(hitIdx)];

    float ux, uy, uz;
    lonLatToUnit(hitLon, hitLat, ux, uy, uz);

    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const bool hasLive = !m_steps.empty();

    const float degPick = clampf(activeFineKernelDeg() * 1.50f, 3.0f, 12.5f);
    const float radPick = degPick * kPi / 180.f;
    const float kappaPick = 1.f / std::max(1e-5f, radPick * radPick);
    const float spikeBias = (hasLive && hitH > 0.20f) ? 0.55f : 1.0f;
    const float effKappa = kappaPick * spikeBias;
    const float dCut = std::cos(std::min(0.60f, radPick * 2.25f));

    constexpr int kKeep = 4;
    std::array<int, kKeep> bestId;
    std::array<float, kKeep> bestSc;
    bestId.fill(-1);
    bestSc.fill(-1.f);

    int fallbackId = 0;
    float fallbackDot = -2.f;

    for (int i = 0; i < C; ++i) {
        const float d = ux * pk.cU3[static_cast<std::size_t>(i) * 3 + 0] +
                        uy * pk.cU3[static_cast<std::size_t>(i) * 3 + 1] +
                        uz * pk.cU3[static_cast<std::size_t>(i) * 3 + 2];
        if (d > fallbackDot) {
            fallbackDot = d;
            fallbackId = i;
        }
        if (d < dCut) continue;

        const float wSpace = std::exp(effKappa * (d - 1.f));
        const float spikeW = hasLive
                                 ? (0.04f + m_curRes[static_cast<std::size_t>(i)])
                                 : (0.12f + pk.canopyH[static_cast<std::size_t>(i)]);
        const float sc = wSpace * spikeW;
        if (sc > bestSc[kKeep - 1]) {
            int posIdx = kKeep - 1;
            while (posIdx > 0 && sc > bestSc[static_cast<std::size_t>(posIdx - 1)]) {
                bestSc[static_cast<std::size_t>(posIdx)] = bestSc[static_cast<std::size_t>(posIdx - 1)];
                bestId[static_cast<std::size_t>(posIdx)] = bestId[static_cast<std::size_t>(posIdx - 1)];
                --posIdx;
            }
            bestSc[static_cast<std::size_t>(posIdx)] = sc;
            bestId[static_cast<std::size_t>(posIdx)] = i;
        }
    }

    if (bestId[0] < 0) {
        bestId[0] = fallbackId;
        bestSc[0] = 1.f;
    }

    HoverFocus hf;
    hf.active = true;
    hf.hitLon = hitLon;
    hf.hitLat = hitLat;
    hf.hitH = hitH;
    hf.hitSx = float(pos.x());
    hf.hitSy = float(pos.y());
    hf.primaryId = bestId[0];
    hf.primaryPeakH = sampleGrid(m_curZAct, pk.lon[static_cast<std::size_t>(hf.primaryId)],
                                 pk.lat[static_cast<std::size_t>(hf.primaryId)]);
    if (hasLive) {
        hf.primaryCos = m_rawSims[static_cast<std::size_t>(hf.primaryId)];
        int rank = 1;
        for (int i = 0; i < C; ++i) {
            if (m_rawSims[static_cast<std::size_t>(i)] > hf.primaryCos) ++rank;
        }
        hf.primaryRank = rank;
    } else {
        hf.primaryCos = pk.canopyH[static_cast<std::size_t>(hf.primaryId)];
        hf.primaryRank = -1;
    }

    m_hoverConcepts.clear();
    for (int k = 0; k < kKeep; ++k) {
        const int cid = bestId[static_cast<std::size_t>(k)];
        if (cid < 0) break;
        const auto &cm = pk.concepts[static_cast<std::size_t>(cid)];
        const QColor dcol = (cm.domainIdx >= 0 && cm.domainIdx < int(pk.domains.size()))
                                ? pk.domains[static_cast<std::size_t>(cm.domainIdx)].color
                                : QColor("#c084fc");
        HoverNeighbor nb;
        nb.conceptId = cid;
        nb.name = cm.name;
        nb.domain = (cm.domainIdx >= 0 && cm.domainIdx < int(pk.domains.size()))
                        ? pk.domains[static_cast<std::size_t>(cm.domainIdx)].shortName
                        : shortDomainName(cm.domain);
        nb.color = dcol;
        nb.cosVal = hasLive ? m_rawSims[static_cast<std::size_t>(cid)] : pk.canopyH[static_cast<std::size_t>(cid)];
        nb.score = std::max(1e-4f, bestSc[static_cast<std::size_t>(k)]);
        nb.heightFrac = hasLive ? m_curRes[static_cast<std::size_t>(cid)] : pk.canopyH[static_cast<std::size_t>(cid)];

        QVariantMap hm;
        hm["id"] = cid;
        hm["name"] = cm.name;
        hm["fullName"] = cm.fullName;
        hm["domain"] = nb.domain;
        hm["color"] = dcol.name();
        hm["cos"] = double(nb.cosVal);
        m_hoverConcepts.push_back(hm);
        hf.cluster.push_back(std::move(nb));
    }

    const auto &pc = pk.concepts[static_cast<std::size_t>(hf.primaryId)];
    const float localPeakH = std::max(hf.hitH, hf.primaryPeakH);
    const QString baseTxt = hasLive
                                ? QString("%1 · %2 · cos %3%4 (#%5)")
                                      .arg(pc.fullName, pc.domain, hf.primaryCos >= 0.f ? "+" : "")
                                      .arg(hf.primaryCos, 0, 'f', 3)
                                      .arg(hf.primaryRank)
                                : QString("%1 · %2 · canopy %3%")
                                      .arg(pc.fullName, pc.domain)
                                      .arg(int(std::round(hf.primaryCos * 100.f)));

    m_hoverFocus = std::move(hf);
    m_hoverText = baseTxt;

    if (hasLive) {
        const int stepIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
        const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
        schedulePeakDecode(stepIdx, dIdx, m_hoverFocus.primaryId, localPeakH, m_hoverFocus.cluster, /*immediate=*/false);
        refreshHoverTextFromPeakCache();
    } else {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
    }

    const bool changed = (!prevActive || prevPrimaryId != m_hoverFocus.primaryId || m_hoverText != prevText);
    if (changed) emit hoverChanged();
    if (triggerRepaint) update();
}

void XenobraneFlightItem::inspectSurfaceAt(double x, double y) {
    m_hoverPos = QPointF(x, y);
    m_hoverInside = true;
    resolveHoverFocus(m_hoverPos, true);
}

void XenobraneFlightItem::drawFocusInspectorCard(QPainter *painter, int W, int H,
                                                 const QPointF &anchorPt, int primaryId,
                                                 const std::vector<HoverNeighbor> &cluster,
                                                 float localSpikeH, bool fromCanvas) {
    if (!m_pack || primaryId < 0 || primaryId >= m_pack->numConcepts) return;
    const auto &pk = *m_pack;
    const auto &pc = pk.concepts[static_cast<std::size_t>(primaryId)];
    const bool hasLive = !m_steps.empty();
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
    const QString rawLay = (dIdx < pk.tapLabels.size()) ? pk.tapLabels[dIdx] : QString("D%1").arg(dIdx);
    const QString curLayLbl = compactLayerLabel(rawLay);
    const QColor domCol = (pc.domainIdx >= 0 && pc.domainIdx < int(pk.domains.size()))
                              ? pk.domains[static_cast<std::size_t>(pc.domainIdx)].color
                              : QColor("#c084fc");

    // Check Dual SelfIE state (Hover Visual SelfIE + Cross-Species Text SelfIE) when hovering an active live peak
    const bool wantVis = m_visualSelfieHoverEnabled && !resolvedApiBaseUrl().isEmpty();
    const bool wantTxt = m_textSelfieEnabled && (activeBridge() != nullptr || !m_decodeEndpoint.isEmpty());
    const bool isSelfIePeak =
        fromCanvas && hasLive && (wantVis || wantTxt) &&
        localSpikeH >= kSelfIeSpikeThreshold && !cluster.empty();
    const PeakDecodeEntry *selfIe = nullptr;
    const HoverVisualEntry *visIe = nullptr;
    bool selfIePending = false;
    bool selfIeBusy = false;
    bool visPending = false;
    bool visBusy = false;
    bool selfIeSubPeak = false;
    if (isSelfIePeak) {
        const int stepIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
        selfIeSubPeak = isHoverSubPeak(primaryId, cluster, localSpikeH);
        const QString pKey = makePeakDecodeKey(stepIdx, dIdx, primaryId, selfIeSubPeak);
        if (wantTxt) {
            const auto it = m_peakDecodeCache.constFind(pKey);
            if (it != m_peakDecodeCache.constEnd()) {
                selfIe = &(*it);
                selfIePending = it->pending;
                selfIeBusy = it->busy || (m_generationBusy && it->conceptText.isEmpty());
            } else if (m_generationBusy) {
                selfIeBusy = true;
            } else if (m_peakDwellTimer.isActive() && m_dwellTargetKey == pKey) {
                selfIePending = true;
            }
        }
        if (wantVis) {
            const auto vit = m_hoverVisualCache.constFind(pKey);
            if (vit != m_hoverVisualCache.constEnd()) {
                visIe = &(*vit);
                visPending = vit->pending;
                visBusy = vit->busy || (m_generationBusy && vit->thumb.isNull());
            } else if (m_generationBusy) {
                visBusy = true;
            } else if (m_peakDwellTimer.isActive() && m_dwellTargetKey == pKey) {
                visPending = true;
            }
        }
    }

    QFont titleF("monospace", 10, QFont::Bold);
    QFont heroF("monospace", 10, QFont::Bold);
    QFont subF("monospace", 8, QFont::Bold);
    QFont metF("monospace", 8);
    QFont tinyF("monospace", 7, QFont::DemiBold);
    QFontMetrics tfm(titleF);
    QFontMetrics hfm(heroF);
    QFontMetrics mfm(metF);
    QFontMetrics tinyFm(tinyF);

    const bool hasDecodedConcept = (selfIe && !selfIe->conceptText.isEmpty());
    const bool hasVisualThumb = (visIe && !visIe->thumb.isNull());
    const bool showDualCard = isSelfIePeak && (wantVis || hasDecodedConcept);
    if (showDualCard) {
        const QColor accentCol = m_spatialProbeActive
                                     ? QColor("#38bdf8")
                                     : (selfIeSubPeak ? QColor("#818cf8") : QColor("#e879f9"));
        const QString eyebrow = m_spatialProbeActive
                                    ? QStringLiteral("SPATIAL PATCH · SELFIE")
                                    : (selfIeSubPeak ? QStringLiteral("SUB-PEAK · SELFIE")
                                                     : QStringLiteral("MOSS PEAK · SELFIE"));
        QStringList latParts;
        if (hasVisualThumb && visIe->latencyMs > 0.5) {
            latParts.push_back(QString("VIS %1ms").arg(int(std::round(visIe->latencyMs))));
        } else if (hasVisualThumb) {
            latParts.push_back(QStringLiteral("VIS cached"));
        }
        if (hasDecodedConcept && selfIe->latencyMs > 0.5) {
            latParts.push_back(QString("TXT %1ms").arg(int(std::round(selfIe->latencyMs))));
        }
        const QString latTxt = latParts.join(QStringLiteral(" · "));

        const double thumbSize = wantVis ? 112.0 : 0.0;
        const double thumbPad = wantVis ? 10.0 : 0.0;
        const double rightW = 248.0;
        const double cardW = 12.0 + thumbSize + thumbPad + rightW + 10.0;

        // Right-column text sizing
        const QString brName = activeBridge() ? activeBridge()->shortName : QStringLiteral("LLM");
        QString txtHeadline;
        QColor txtHeadCol("#faf5ff");
        if (hasDecodedConcept) {
            txtHeadline = QString("\"%1\"").arg(selfIe->conceptText.left(62));
        } else if (wantTxt && selfIePending) {
            txtHeadline = QString("Decoding via %1…").arg(brName);
            txtHeadCol = QColor("#d8b4fe");
        } else if (wantTxt && selfIe && (selfIe->unloaded || selfIe->busy)) {
            txtHeadline = selfIe->statusNote.isEmpty() ? (brName + QStringLiteral(" standby")) : selfIe->statusNote;
            txtHeadCol = QColor("#8f7bb8");
        }

        double txtSecH = 0.0;
        if (!txtHeadline.isEmpty()) {
            const QRectF tb = hfm.boundingRect(QRect(0, 0, int(rightW - 6.0), 36),
                                               Qt::TextWordWrap | Qt::AlignLeft, txtHeadline);
            txtSecH = (hasDecodedConcept ? 12.0 : 0.0) + std::clamp(double(tb.height()) + 3.0, 15.0, 32.0) + 5.0;
        }

        const int nAtlas = std::min(3, static_cast<int>(cluster.size()));
        const double rightContentH = 14.0 + txtSecH + 16.0 + 13.0 + 10.0 +
                                     (nAtlas > 0 ? (15.0 + nAtlas * 14.0) : 0.0) + 14.0;
        const double bodyH = std::max(wantVis ? (thumbSize + 18.0) : 0.0, rightContentH);
        const double cardH = 12.0 + bodyH + 6.0;

        double cx = anchorPt.x() + 18.0;
        double cy = anchorPt.y() - cardH * 0.45;
        if (cx + cardW > W - 12.0) cx = anchorPt.x() - cardW - 18.0;
        cx = std::clamp(cx, 12.0, std::max(12.0, double(W) - cardW - 12.0));
        cy = std::clamp(cy, 54.0, std::max(54.0, double(H) - cardH - 14.0));

        const QRectF card(cx, cy, cardW, cardH);
        painter->setPen(QPen(accentCol, 1.4));
        painter->setBrush(QColor(15, 8, 28, 246));
        painter->drawRoundedRect(card, 6.0, 6.0);

        painter->setPen(Qt::NoPen);
        painter->setBrush(accentCol);
        painter->drawRoundedRect(QRectF(cx + 1.0, cy + 5.0, 3.0, cardH - 10.0), 1.5, 1.5);

        // Row 0: Eyebrow + latencies across full card header
        const double headY = cy + 6.0;
        painter->setFont(tinyF);
        painter->setPen(accentCol);
        painter->drawText(QRectF(cx + 10.0, headY, cardW - 130.0, 12.0), Qt::AlignVCenter | Qt::AlignLeft, eyebrow);
        if (!latTxt.isEmpty()) {
            painter->setPen(QColor("#b8a7d9"));
            painter->drawText(QRectF(cx + cardW - 126.0, headY, 116.0, 12.0), Qt::AlignVCenter | Qt::AlignRight, latTxt);
        }

        // Left column: Native 256x256 MOSS Visual SelfIE thumbnail
        if (wantVis) {
            const QRectF tRect(cx + 10.0, cy + 22.0, thumbSize, thumbSize);
            painter->save();
            QPainterPath clipPath;
            clipPath.addRoundedRect(tRect, 4.5, 4.5);
            painter->setClipPath(clipPath);
            if (hasVisualThumb) {
                painter->drawImage(tRect, visIe->thumb);
            } else {
                painter->fillRect(tRect, QColor(24, 15, 42));
                painter->setFont(tinyF);
                painter->setPen(visBusy ? QColor("#fbbf24") : QColor("#c4b5fd"));
                const QString vMsg = visBusy
                                         ? QStringLiteral("MOSS GPU\nbusy…")
                                         : (visPending ? QStringLiteral("Rendering\nVisual SelfIE…")
                                                       : QStringLiteral("Visual SelfIE\n384×384"));
                painter->drawText(tRect.adjusted(4, 4, -4, -4), Qt::AlignCenter, vMsg);
            }
            painter->restore();
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(hasVisualThumb ? accentCol : QColor("#3b285e"), 1.0));
            painter->drawRoundedRect(tRect, 4.5, 4.5);

            // Subtle caption under thumbnail
            painter->setFont(tinyF);
            painter->setPen(QColor("#9d8bc2"));
            const QString cap = selfIeSubPeak ? QStringLiteral("W_PK^+ sub-peak") : QStringLiteral("raw 3072-D peak");
            painter->drawText(QRectF(cx + 10.0, tRect.bottom() + 2.0, thumbSize, 12.0),
                              Qt::AlignCenter, cap);
        }

        // Right column: Cross-Species Text SelfIE + 10K Visual Atlas concept
        const double rx = cx + 10.0 + thumbSize + thumbPad;
        double y = cy + 22.0;

        if (!txtHeadline.isEmpty()) {
            if (hasDecodedConcept) {
                painter->setFont(tinyF);
                painter->setPen(QColor("#34d399"));
                painter->drawText(QRectF(rx, y, rightW, 11.0), Qt::AlignVCenter | Qt::AlignLeft,
                                  QString("TEXT SELFIE · %1").arg(brName));
                y += 12.0;
                painter->setFont(heroF);
            } else {
                painter->setFont(metF);
            }
            painter->setPen(txtHeadCol);
            const QRectF tb = hfm.boundingRect(QRect(0, 0, int(rightW - 6.0), 36),
                                               Qt::TextWordWrap | Qt::AlignLeft, txtHeadline);
            const double th = std::clamp(double(tb.height()) + 2.0, 14.0, 32.0);
            painter->drawText(QRectF(rx, y, rightW, th),
                              Qt::AlignVCenter | Qt::AlignLeft | Qt::TextWordWrap, txtHeadline);
            y += th + 5.0;
        }

        // Primary 10K Visual Atlas concept + layer/spike metrics
        painter->setFont(titleF);
        painter->setPen(QColor("#f5f0ff"));
        painter->drawText(QRectF(rx, y, rightW, 15.0), Qt::AlignVCenter | Qt::AlignLeft,
                          tfm.elidedText(pc.fullName, Qt::ElideRight, int(rightW - 2.0)));
        y += 16.0;

        const float primaryCos = m_rawSims[static_cast<std::size_t>(primaryId)];
        const int spikePct = int(std::round(clampf(localSpikeH, 0.f, 1.f) * 100.f));
        const QString metaTxt = QString("%1 · %2%3 · spike %4%")
                                    .arg(curLayLbl)
                                    .arg(primaryCos >= 0.f ? "+" : "")
                                    .arg(primaryCos, 0, 'f', 3)
                                    .arg(spikePct);
        painter->setFont(metF);
        painter->setPen(QColor("#c4b5fd"));
        painter->drawText(QRectF(rx, y, rightW, 12.0), Qt::AlignVCenter | Qt::AlignLeft, metaTxt);
        y += 14.0;

        // Spike intensity micro-bar
        painter->setPen(Qt::NoPen);
        painter->setBrush(QColor("#22153a"));
        painter->drawRoundedRect(QRectF(rx, y, rightW, 3.0), 1.5, 1.5);
        painter->setBrush(accentCol);
        painter->drawRoundedRect(
            QRectF(rx, y, std::max(4.0, rightW * clampf(localSpikeH, 0.f, 1.f)), 3.0), 1.5, 1.5);
        y += 7.0;

        // Nearby 10K Visual Atlas concepts
        if (nAtlas > 0) {
            painter->setPen(QPen(QColor("#2c1d47"), 1.0));
            painter->drawLine(QPointF(rx, y), QPointF(rx + rightW, y));
            y += 3.0;
            painter->setFont(tinyF);
            painter->setPen(QColor("#9d8bc2"));
            painter->drawText(QRectF(rx, y, rightW, 10.0), Qt::AlignVCenter | Qt::AlignLeft,
                              QString("NEARBY %1K ATLAS").arg(std::max(1, pk.numConcepts / 1000)));
            y += 11.0;
            painter->setFont(metF);
            for (int k = 0; k < nAtlas; ++k) {
                const auto &nb = cluster[static_cast<std::size_t>(k)];
                const QString sScore = QString("%1%2").arg(nb.cosVal >= 0.f ? "+" : "").arg(nb.cosVal, 0, 'f', 3);
                painter->setPen(QColor("#e9e2fa"));
                const QString rowTxt = QString("%1. %2").arg(k + 1).arg(nb.name);
                painter->drawText(QRectF(rx, y, rightW - 50.0, 13.0), Qt::AlignVCenter | Qt::AlignLeft,
                                  mfm.elidedText(rowTxt, Qt::ElideRight, int(rightW - 50.0)));
                painter->setPen(nb.color);
                painter->drawText(QRectF(rx + rightW - 48.0, y, 48.0, 13.0), Qt::AlignVCenter | Qt::AlignRight, sScore);
                y += 14.0;
            }
        }

        painter->setFont(tinyF);
        painter->setPen(QColor("#8f7bb8"));
        const QString hint = (m_pinnedConceptId == primaryId)
                                 ? QString::fromUtf8("★ Pinned · Shift+Click to sculpt ▲/▼")
                                 : QString::fromUtf8("Click: pin ★ · Shift+Click: sculpt ▲/▼");
        painter->drawText(QRectF(rx, cy + cardH - 14.0, rightW, 12.0), Qt::AlignVCenter | Qt::AlignLeft, hint);
        return;
    }

    // Standard 0 ms Smoked-Amethyst 10K Atlas Card (quiet terrain < 35%, sidebar hover, or SelfIE decoding/busy)
    const int nExtra = fromCanvas ? std::max(0, int(cluster.size()) - 1) : 0;
    const bool showSelfIeStrip = isSelfIePeak && (selfIePending || selfIeBusy);
    const double stripH = showSelfIeStrip ? 15.0 : 0.0;
    const double cardW = showSelfIeStrip ? 276.0 : 252.0;
    const double cardH = stripH + 65.0 + (nExtra > 0 ? (11.0 + nExtra * 14.0) : 0.0);

    double cx = anchorPt.x() + 18.0;
    double cy = anchorPt.y() - cardH * 0.45;
    if (cx + cardW > W - 12.0) cx = anchorPt.x() - cardW - 18.0;
    cx = std::clamp(cx, 12.0, std::max(12.0, double(W) - cardW - 12.0));
    cy = std::clamp(cy, 54.0, std::max(54.0, double(H) - cardH - 12.0));

    const QRectF card(cx, cy, cardW, cardH);
    painter->setBrush(QColor(13, 8, 24, 242));
    painter->setPen(QPen(domCol, 1.2));
    painter->drawRoundedRect(card, 5.0, 5.0);

    painter->setPen(Qt::NoPen);
    painter->setBrush(domCol);
    painter->drawRoundedRect(QRectF(cx, cy, 3.5, cardH), 2.0, 2.0);

    double yOff = cy;
    if (showSelfIeStrip) {
        const QColor stCol = selfIeBusy ? QColor("#fbbf24") : QColor("#e879f9");
        const QString stTxt = selfIeBusy
                                  ? QString("SELFIE · GPU busy (showing 10K atlas)")
                                  : (selfIeSubPeak ? QString("SELFIE · decoding sub-peak...")
                                                   : QString("SELFIE · decoding active peak..."));
        painter->setFont(tinyF);
        painter->setPen(stCol);
        painter->drawText(QRectF(cx + 10.0, yOff + 5.0, cardW - 20.0, 12.0), Qt::AlignVCenter | Qt::AlignLeft, stTxt);
        yOff += stripH;
    }

    // Title: Primary Concept Name (+ pinned star glyph if pinned)
    painter->setFont(titleF);
    const bool isPinned = (m_pinnedConceptId == primaryId);
    painter->setPen(QColor("#f5f0ff"));
    const QString titleStr = tfm.elidedText(pc.fullName, Qt::ElideRight, int(cardW - (isPinned ? 34 : 20)));
    painter->drawText(QRectF(cx + 10, yOff + 5, cardW - (isPinned ? 30 : 16), 16),
                      Qt::AlignVCenter | Qt::AlignLeft, titleStr);
    if (isPinned) {
        painter->setPen(QColor("#f0abfc"));
        painter->drawText(QRectF(cx + cardW - 22, yOff + 5, 16, 16), Qt::AlignCenter, QString::fromUtf8("★"));
    }

    // Domain + compact Active Layer tag
    painter->setFont(subF);
    painter->setPen(domCol);
    painter->drawText(QRectF(cx + 10, yOff + 22, cardW - 60, 12), Qt::AlignVCenter | Qt::AlignLeft,
                      pc.domain.left(26));
    painter->setPen(QColor("#d8b4fe"));
    painter->drawText(QRectF(cx + cardW - 52, yOff + 22, 44, 12), Qt::AlignVCenter | Qt::AlignRight, curLayLbl);

    // Compact numeric telemetry
    painter->setFont(metF);
    const float primaryCos = hasLive ? m_rawSims[static_cast<std::size_t>(primaryId)]
                                     : pk.canopyH[static_cast<std::size_t>(primaryId)];
    const int spikePct = int(std::round(clampf(localSpikeH, 0.f, 1.f) * 100.f));
    const int rank = (fromCanvas && m_hoverFocus.active && m_hoverFocus.primaryId == primaryId)
                         ? m_hoverFocus.primaryRank
                         : -1;
    const QString metStr = hasLive
                               ? (rank > 0
                                      ? QString("%1%2  ·  #%3  ·  %4%")
                                            .arg(primaryCos >= 0.f ? "+" : "")
                                            .arg(primaryCos, 0, 'f', 3)
                                            .arg(rank)
                                            .arg(spikePct)
                                      : QString("%1%2  ·  spike %3%")
                                            .arg(primaryCos >= 0.f ? "+" : "")
                                            .arg(primaryCos, 0, 'f', 3)
                                            .arg(spikePct))
                               : QString("%1%  ·  elev %2%")
                                     .arg(int(std::round(primaryCos * 100.f)))
                                     .arg(spikePct);
    painter->setPen(QColor("#c4b5fd"));
    painter->drawText(QRectF(cx + 10, yOff + 36, cardW - 18, 12), Qt::AlignVCenter | Qt::AlignLeft, metStr);

    // Resonance bar
    const QRectF barBg(cx + 10, yOff + 51, cardW - 20, 4.0);
    painter->setPen(Qt::NoPen);
    painter->setBrush(QColor("#22153a"));
    painter->drawRoundedRect(barBg, 2.0, 2.0);
    const float barFrac = clampf(localSpikeH, 0.04f, 1.0f);
    painter->setBrush(domCol);
    painter->drawRoundedRect(QRectF(barBg.x(), barBg.y(), barBg.width() * barFrac, barBg.height()), 2.0, 2.0);

    // Compact local spike neighbors separated by hairline purple rule
    if (nExtra > 0) {
        painter->setPen(QPen(QColor("#2c1d47"), 1.0));
        painter->drawLine(QPointF(cx + 10, yOff + 60.0), QPointF(cx + cardW - 10, yOff + 60.0));
        double yy = yOff + 64.0;
        for (int k = 1; k < int(cluster.size()); ++k) {
            const auto &nb = cluster[static_cast<std::size_t>(k)];
            painter->setPen(nb.color);
            painter->drawText(QRectF(cx + 10, yy, 10, 13), Qt::AlignVCenter | Qt::AlignLeft,
                              QString::fromUtf8("•"));
            painter->setPen(QColor("#e9e2fa"));
            const QString nStr = mfm.elidedText(nb.name, Qt::ElideRight, int(cardW - 72));
            painter->drawText(QRectF(cx + 20, yy, cardW - 70, 13), Qt::AlignVCenter | Qt::AlignLeft, nStr);
            painter->setPen(nb.color);
            const QString vStr = hasLive ? QString("%1%2").arg(nb.cosVal >= 0.f ? "+" : "").arg(nb.cosVal, 0, 'f', 2)
                                         : QString("%1%").arg(int(std::round(nb.cosVal * 100.f)));
            painter->drawText(QRectF(cx + cardW - 50, yy, 40, 13), Qt::AlignVCenter | Qt::AlignRight, vStr);
            yy += 14.0;
        }
    }
}

void XenobraneFlightItem::paint(QPainter *painter) {
    if (m_liveFrameDirty && m_liveFollow && !m_playingFlight) {
        m_liveFrameDirty = false;
        syncFrame(false);
    }

    const int W = std::max(1, int(std::round(width())));
    const int H = std::max(1, int(std::round(height())));
    if (m_fb.width() != W || m_fb.height() != H) {
        m_fb = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
        const std::size_t nPx = static_cast<std::size_t>(W * H);
        m_zbuf.resize(nPx);
        m_pickLon.resize(nPx);
        m_pickLat.resize(nPx);
        m_pickH.resize(nPx);
        m_fbDirty = true;
    }

    const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));
    const float wireMul = float(clampf(float(0.68 + 0.36 * m_wireBoldness), 0.40f, 1.9f));

    if (m_fbDirty) {
        // Backdrop + clear Z-buffer & 3D active-brane pick buffer
        rasterizeBackdrop(W, H);

        // PASS 1 — Lower Ghost Wireframes (yOff < 0, drawn BEFORE active terrain so full-model stack
        // foundation is cleanly visible underneath and subtly shines through valleys in Full Stack mode!)
        for (const auto &g : m_activeGhosts) {
            if (g.yOff < 0.f) {
                const int a = std::clamp(int(float(g.alpha) * wireMul), 28, 235);
                rasterizeCoarseWireframe(W, H, wEase, g.coarseH, g.yOff, g.hScale,
                                         g.cr, g.cg, g.cb, a, 1.05f, false, 0.f);
            }
        }

        // PASS 2 — Active Solid Sculpted 3D Brane (populates Z-buffer + exact 3D spike pick buffer!)
        // Slightly translucent in Full Stack mode (alpha=222) so lower stack wireframes stay readable!
        const int terrainAlpha = m_fullStack ? 222 : 248;
        rasterizeTerrain(W, H, wEase, terrainAlpha);

        // PASS 3 — Frozen 20-Domain Continent Canopy Wireframe (delicate lilac gossamer, softened in Full Stack)
        if (m_pack && m_showWire) {
            const float canScale = m_fullStack ? 0.36f : 0.85f;
            const int canAlpha = std::clamp(int((0.12 + 0.13 * m_wireBoldness) * 255.0 * canScale), 14, 160);
            rasterizeCoarseWireframe(W, H, wEase, m_coarseCan, kCanopyYOff, kCanopyHScale,
                                     216, 180, 254, canAlpha, 0.82f, true, 0.f);
        }

        // PASS 4 — Higher Ghost Wireframes (yOff > 0, luminous lavender floating above active brane)
        for (const auto &g : m_activeGhosts) {
            if (g.yOff > 0.f) {
                const int a = std::clamp(int(float(g.alpha) * wireMul), 28, 238);
                const float xray = m_fullStack ? 0.28f : (wEase > 0.2f ? 0.24f * wEase : 0.14f);
                rasterizeCoarseWireframe(W, H, wEase, g.coarseH, g.yOff, g.hScale,
                                         g.cr, g.cg, g.cb, a, 1.05f, true, xray);
            }
        }

        m_fbDirty = false;
        // Re-resolve surface hover without triggering recursive update() inside paint()
        if (m_hoverInside && !m_dragging) {
            resolveHoverFocus(m_hoverPos, /*triggerRepaint=*/false);
        }
    }

    painter->drawImage(0, 0, m_fb);

    if (!m_pack) {
        painter->setPen(QColor("#8c7aa8"));
        painter->setFont(QFont("monospace", 11));
        painter->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, m_statusText);
        return;
    }

    painter->setRenderHint(QPainter::Antialiasing, true);
    const auto &pk = *m_pack;
    const int NT = pk.numTaps;
    const int nT = static_cast<int>(m_steps.size());
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, NT - 1);
    const int tCur = nT > 0 ? std::clamp(int(std::floor(m_playT)), 0, nT - 1) : -1;
    const float gap = effectiveStackGap();

    // PASS 5A: Clickable Rim Layer Badges on the Wireframe Stack (in Full Stack or Ghost modes!)
    m_layerHitRects.clear();
    if ((m_fullStack || m_showAdjGhosts) && NT > 1 && wEase < 0.65f) {
        QFont rimFont("monospace", 8, QFont::Bold);
        painter->setFont(rimFont);
        QFontMetrics rfm(rimFont);

        auto drawRimBadge = [&](int li, float yOff, float hScale, bool isActive, const QColor &col) {
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(1.03f, 0.22f, 0.14f, yOff, hScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) return;
            if (sx < 12 || sx > W - 12 || sy < 52 || sy > H - 24) return;
            const QString rawLbl = (li < pk.tapLabels.size()) ? pk.tapLabels[li] : QString("L%1").arg(li);
            const QString lbl = (isActive ? QString::fromUtf8("▸ ") : QString()) + compactLayerLabel(rawLbl);
            const double tw = rfm.horizontalAdvance(lbl) + 9.0;
            const QRectF box(std::min(double(W) - tw - 8.0, double(sx) + 4.0), double(sy) - 7.5, tw, 15.0);
            m_layerHitRects.push_back(LayerHitRect{box, li});
            painter->setBrush(isActive ? QColor(36, 18, 66, 238) : QColor(13, 8, 24, 198));
            painter->setPen(QPen(col, isActive ? 1.2 : 0.75));
            painter->drawRoundedRect(box, 3.0, 3.0);
            painter->setPen(isActive ? QColor("#f5e1ff") : col);
            painter->drawText(box, Qt::AlignCenter, lbl);
        };

        for (const auto &g : m_activeGhosts) {
            if (g.yOff < 0.f) drawRimBadge(g.layerIdx, g.yOff, g.hScale, false, QColor(g.cr, g.cg, g.cb));
        }
        drawRimBadge(dIdx, 0.f, kActHScale, true, QColor("#e9d5ff"));
        for (const auto &g : m_activeGhosts) {
            if (g.yOff > 0.f) drawRimBadge(g.layerIdx, g.yOff, g.hScale, false, QColor(g.cr, g.cg, g.cb));
        }
    }

    // PASS 5B: Optional 20 Grand Domain Continent Labels (off by default to keep brane uncluttered)
    if (m_showDomainLabels && !pk.domains.empty()) {
        QFont domFont("monospace", 8, QFont::Bold);
        painter->setFont(domFont);
        QFontMetrics dfm(domFont);
        std::vector<QRectF> domPlaced;
        for (const auto &dm : pk.domains) {
            const float hC = sampleGrid(m_curZCan, dm.lon, dm.lat);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(dm.lon, dm.lat, hC, 0.14f, kCanopyHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.50f && rz < -0.08f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 24 || sx > W - 24 || sy < 56 || sy > H - 46) continue;

            const double tw = dfm.horizontalAdvance(dm.shortName) + 8.0;
            const double th = 13.0;
            const QRectF box(sx - tw * 0.5, sy - th * 0.5, tw, th);
            bool ov = false;
            for (const auto &ex : domPlaced) {
                if (box.adjusted(-3, -2, 3, 2).intersects(ex)) { ov = true; break; }
            }
            if (ov) continue;
            domPlaced.push_back(box);

            painter->setPen(Qt::NoPen);
            painter->setBrush(QColor(13, 8, 24, 188));
            painter->drawRoundedRect(box, 2.5, 2.5);
            painter->setPen(dm.color);
            painter->drawText(box, Qt::AlignCenter, dm.shortName);
        }
    }

    // PASS 5C: Luminous Orchid Token-by-Token Flight Ribbon + Counterfactual Ghost Fork Ribbon + Beacon
    if (m_showRibbon && nT > 0) {
        // 5C-0: Translucent Counterfactual Ghost Tail (pre-branch original trajectory)
        if (!m_ghostRibbon.empty() && m_branchStepIdx >= 0 &&
            m_branchStepIdx < static_cast<int>(m_ghostRibbon.size())) {
            bool hasPrevG = false;
            QPointF prevG;
            float prevLonG = 0.f;
            QPointF lastGhostPt;
            bool hasLastG = false;
            QPen ghostPen(QColor(216, 198, 240, 138), 1.8, Qt::CustomDashLine, Qt::RoundCap);
            ghostPen.setDashPattern({4.0, 4.0});
            for (int gt = m_branchStepIdx; gt < static_cast<int>(m_ghostRibbon.size()); ++gt) {
                const auto &gLayers = m_ghostRibbon[static_cast<std::size_t>(gt)];
                if (dIdx >= static_cast<int>(gLayers.size())) continue;
                const auto &u3 = gLayers[static_cast<std::size_t>(dIdx)];
                float ln, lt;
                unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
                const float hS = sampleGrid(m_curZAct, ln, lt);
                float wx, wy, wz, rx, ry, rz, sx, sy, zd;
                mapWorldPos(ln, lt, hS + 0.035f, 0.f, kActHScale, wEase, wx, wy, wz);
                rotWorld(wx, wy, wz, rx, ry, rz);
                if (wEase > 0.55f && rz < -0.05f) { hasPrevG = false; continue; }
                if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrevG = false; continue; }
                const QPointF gp(sx, sy);
                if (hasPrevG && (wEase > 0.5f || std::abs(ln - prevLonG) < 0.95f)) {
                    painter->setPen(ghostPen);
                    painter->drawLine(prevG, gp);
                }
                painter->setPen(Qt::NoPen);
                painter->setBrush(QColor(216, 198, 240, 118));
                painter->drawEllipse(gp, 1.8, 1.8);
                prevG = gp;
                prevLonG = ln;
                hasPrevG = true;
                lastGhostPt = gp;
                hasLastG = true;
            }
            if (hasLastG && lastGhostPt.x() > 16 && lastGhostPt.x() < W - 76 &&
                lastGhostPt.y() > 54 && lastGhostPt.y() < H - 30) {
                QFont gf("monospace", 7, QFont::Bold);
                painter->setFont(gf);
                QFontMetrics gfm(gf);
                const QString gLbl = QStringLiteral("ORIG TRAIL");
                const QRectF gRect(lastGhostPt.x() + 6.0, lastGhostPt.y() - 7.0,
                                   gfm.horizontalAdvance(gLbl) + 8.0, 14.0);
                painter->setBrush(QColor(15, 8, 28, 205));
                painter->setPen(QPen(QColor(216, 198, 240, 150), 0.9));
                painter->drawRoundedRect(gRect, 3.0, 3.0);
                painter->setPen(QColor(233, 218, 250, 215));
                painter->drawText(gRect, Qt::AlignCenter, gLbl);
            }
        }

        const bool hasFork = (!m_ghostRibbon.empty() && m_branchStepIdx >= 0);
        bool hasPrev = false;
        QPointF prevP;
        float prevLon = 0.f;
        for (int t = 0; t <= tCur; ++t) {
            const auto &u3 = m_steps[static_cast<std::size_t>(t)].pos3[static_cast<std::size_t>(dIdx)];
            float ln, lt;
            unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
            const float hS = sampleGrid(m_curZAct, ln, lt);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(ln, lt, hS + 0.04f, 0.0f, kActHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) { hasPrev = false; continue; }
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrev = false; continue; }

            const QPointF pp(sx, sy);
            const bool isBranchedSeg = (hasFork && t > m_branchStepIdx);
            if (hasPrev && (wEase > 0.5f || std::abs(ln - prevLon) < 0.95f)) {
                const float age = float(t + 1) / float(tCur + 1);
                QColor col = isBranchedSeg
                                 ? QColor(52, 211, 153, int((0.40f + 0.60f * age) * 255.f))
                                 : QColor(232, 121, 249, int((0.20f + 0.72f * age) * 255.f));
                painter->setPen(QPen(col, (isBranchedSeg ? 1.8 : 1.1) + 2.0 * age, Qt::SolidLine, Qt::RoundCap));
                painter->drawLine(prevP, pp);
            }
            if (isBranchedSeg) {
                painter->setPen(Qt::NoPen);
                painter->setBrush(QColor(56, 189, 248, 220));
                painter->drawEllipse(pp, 2.4, 2.4);
            }

            // Glowing FORK diamond right at the counterfactual branch point
            if (hasFork && t == m_branchStepIdx) {
                const QPolygonF dia = {
                    QPointF(pp.x(), pp.y() - 6.5),
                    QPointF(pp.x() + 6.5, pp.y()),
                    QPointF(pp.x(), pp.y() + 6.5),
                    QPointF(pp.x() - 6.5, pp.y())
                };
                painter->setBrush(QColor("#38bdf8"));
                painter->setPen(QPen(QColor("#ffffff"), 1.6));
                painter->drawPolygon(dia);

                QFont ff("monospace", 7, QFont::Bold);
                painter->setFont(ff);
                QFontMetrics ffm(ff);
                const QString fLbl = QString::fromUtf8("⑂ FORK");
                const QRectF fRect(pp.x() + 8.0, pp.y() - 8.0, ffm.horizontalAdvance(fLbl) + 8.0, 15.0);
                painter->setBrush(QColor(12, 22, 34, 232));
                painter->setPen(QPen(QColor("#38bdf8"), 1.1));
                painter->drawRoundedRect(fRect, 3.0, 3.0);
                painter->setPen(QColor("#7dd3fc"));
                painter->drawText(fRect, Qt::AlignCenter, fLbl);
            }
            prevP = pp;
            prevLon = ln;
            hasPrev = true;
        }

        float bln, blt;
        unitToLonLat(m_curBeaconU3[0], m_curBeaconU3[1], m_curBeaconU3[2], bln, blt);
        const float bhS = sampleGrid(m_curZAct, bln, blt);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(bln, blt, bhS + 0.05f, 0.0f, kActHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF bp(sx, sy);
            const bool beaconBranched = (hasFork && tCur > m_branchStepIdx);
            if (hasPrev && (wEase > 0.5f || std::abs(bln - prevLon) < 0.95f)) {
                painter->setPen(QPen(beaconBranched ? QColor("#34d399") : QColor("#f5d0fe"), 2.5,
                                     Qt::SolidLine, Qt::RoundCap));
                painter->drawLine(prevP, bp);
            }
            const double pulse = 7.0 + 2.4 * std::sin(m_animSec * 8.0);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(beaconBranched ? QColor(52, 211, 153, 195) : QColor(216, 180, 254, 185), 1.8));
            painter->drawEllipse(bp, pulse, pulse);
            painter->setBrush(Qt::white);
            painter->setPen(QPen(beaconBranched ? QColor("#38bdf8") : QColor("#a855f7"), 1.8));
            painter->drawEllipse(bp, 4.0, 4.0);
        }
    }

    // PASS 5D: 3D Vertical Depth-Evolution Pillar connecting ALL layers at current token
    if (m_showOrbit && tCur >= 0 && NT > 1) {
        struct PillarNode {
            QPointF pt;
            int layer = 0;
            bool ok = false;
        };
        std::vector<PillarNode> nodes(static_cast<std::size_t>(NT));
        for (int l = 0; l < NT; ++l) {
            const auto &u3 = m_steps[static_cast<std::size_t>(tCur)].pos3[static_cast<std::size_t>(l)];
            float ln, lt;
            unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
            const float diff = float(l) - float(m_depthT);
            const float yOff = diff * (m_fullStack ? gap : (std::abs(diff) <= 1.05f ? gap : gap * 0.72f));
            const float hUse = (l == dIdx) ? (sampleGrid(m_curZAct, ln, lt) + 0.05f) : 0.48f;
            const float hs = (l == dIdx) ? kActHScale : kGhostHScale;
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(ln, lt, hUse, yOff, hs, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.10f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            nodes[static_cast<std::size_t>(l)] = {QPointF(sx, sy), l, true};
        }

        QPen dashPen(QColor(192, 132, 252, 215), 2.2, Qt::DashLine, Qt::RoundCap);
        dashPen.setDashPattern({4.0, 3.0});
        painter->setPen(dashPen);
        for (int l = 1; l < NT; ++l) {
            if (nodes[static_cast<std::size_t>(l - 1)].ok && nodes[static_cast<std::size_t>(l)].ok) {
                painter->drawLine(nodes[static_cast<std::size_t>(l - 1)].pt, nodes[static_cast<std::size_t>(l)].pt);
            }
        }

        const int badgeStep = NT > 10 ? std::max(1, (NT - 1) / 5) : 1;
        for (int l = 0; l < NT; ++l) {
            const auto &nd = nodes[static_cast<std::size_t>(l)];
            if (!nd.ok) continue;
            const bool isCur = (l == dIdx);
            const bool isUp = double(l) > m_depthT;
            const QColor nodeCol = isCur ? QColor("#ffffff") : (isUp ? QColor("#c4b5fd") : QColor("#e879f9"));
            painter->setPen(isCur ? QPen(QColor("#e9d5ff"), 2.0) : Qt::NoPen);
            painter->setBrush(nodeCol);
            painter->drawEllipse(nd.pt, isCur ? 4.8 : 2.8, isCur ? 4.8 : 2.8);

            if (isCur || (std::abs(l - dIdx) == 1 && !m_fullStack) || (m_fullStack && (l % badgeStep == 0 || l == NT - 1))) {
                QFont f("monospace", isCur ? 9 : 8, isCur ? QFont::Bold : QFont::Normal);
                painter->setFont(f);
                const QString rawLbl = (l < pk.tapLabels.size()) ? pk.tapLabels[l] : QString("D%1").arg(l);
                const QString lbl = compactLayerLabel(rawLbl);
                const QColor txtCol = isCur ? QColor("#f5e1ff") : (isUp ? QColor("#ddd6fe") : QColor("#f0abfc"));
                QFontMetrics lfm(f);
                const QRectF b(nd.pt.x() + 7, nd.pt.y() - 7, lfm.horizontalAdvance(lbl) + 6, 13);
                painter->setPen(Qt::NoPen);
                painter->setBrush(QColor(15, 9, 28, 205));
                painter->drawRoundedRect(b, 2.5, 2.5);
                painter->setPen(txtCol);
                painter->drawText(b, Qt::AlignCenter, lbl);
            }
        }
    }

    // PASS 5E: Optional Static Top-5 Peak Callouts (OFF by default — hover any spike to inspect cleanly!)
    if (m_showPeakPins && !m_top10.empty()) {
        std::vector<QRectF> placed;
        QFont lblFont("monospace", 8, QFont::DemiBold);
        painter->setFont(lblFont);
        QFontMetrics fm(lblFont);

        for (int rank = 0; rank < std::min(5, static_cast<int>(m_top10.size())); ++rank) {
            const int id = m_top10[static_cast<std::size_t>(rank)];
            const float hS = sampleGrid(m_curZAct, pk.lon[static_cast<std::size_t>(id)], pk.lat[static_cast<std::size_t>(id)]);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(pk.lon[static_cast<std::size_t>(id)], pk.lat[static_cast<std::size_t>(id)],
                        hS + 0.03f, 0.0f, kActHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < 0.02f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;

            const auto &cm = pk.concepts[static_cast<std::size_t>(id)];
            const QColor domCol = (cm.domainIdx >= 0 && cm.domainIdx < int(pk.domains.size()))
                                      ? pk.domains[static_cast<std::size_t>(cm.domainIdx)].color
                                      : QColor("#c084fc");

            painter->setPen(Qt::NoPen);
            painter->setBrush(rank == 0 ? Qt::white : (rank < 3 ? QColor("#e879f9") : QColor("#c4b5fd")));
            painter->drawEllipse(QPointF(sx, sy), rank == 0 ? 4.0 : 3.0, rank == 0 ? 4.0 : 3.0);

            if (sx < 16 || sx > W - 150 || sy < 56 || sy > H - 46) continue;
            const QString txt = QString("%1. %2").arg(rank + 1).arg(cm.name.left(24));
            const QRectF box(sx + 8.0, sy - 8.0, fm.horizontalAdvance(txt) + 10.0, 16.0);
            bool overlaps = false;
            for (const auto &ex : placed) {
                if (box.adjusted(-4, -3, 4, 3).intersects(ex)) { overlaps = true; break; }
            }
            if (overlaps) continue;
            placed.push_back(box);

            painter->setBrush(QColor(15, 9, 28, 224));
            painter->setPen(QPen(domCol, rank == 0 ? 1.4 : 0.9));
            painter->drawRoundedRect(box, 3.0, 3.0);
            painter->setPen(rank == 0 ? QColor("#ffffff") : QColor("#ede9fe"));
            painter->drawText(box.adjusted(5, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft, txt);
        }
    }

    // PASS 5F: Search-Pinned / Click-Pinned ★ Concept Beacon
    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < pk.numConcepts) {
        const auto pid = static_cast<std::size_t>(m_pinnedConceptId);
        const float hA = sampleGrid(m_curZAct, pk.lon[pid], pk.lat[pid]);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(pk.lon[pid], pk.lat[pid], hA + 0.05f, 0.0f, kActHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.10f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const double ringR = 8.5 + 2.2 * std::sin(m_animSec * 6.5);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor("#f0abfc"), 2.1));
            painter->drawEllipse(QPointF(sx, sy), ringR, ringR);
            painter->setBrush(QColor("#fae8ff"));
            painter->setPen(Qt::NoPen);
            painter->drawEllipse(QPointF(sx, sy), 3.4, 3.4);

            QFont starFont("monospace", 9, QFont::Bold);
            painter->setFont(starFont);
            QFontMetrics sfm(starFont);
            const QString stxt = QString::fromUtf8("★ ") + pk.concepts[pid].name.left(30);
            const QRectF sbox(sx + 13.0, sy - 9.0, sfm.horizontalAdvance(stxt) + 12.0, 18.0);
            painter->setBrush(QColor(22, 12, 40, 238));
            painter->setPen(QPen(QColor("#e879f9"), 1.3));
            painter->drawRoundedRect(sbox, 3.5, 3.5);
            painter->setPen(QColor("#fae8ff"));
            painter->drawText(sbox.adjusted(6, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft, stxt);
        }
    }

    // PASS 5F-bis: Interactive 3D Concept Sculpt & Lock Drag Handles
    drawSculptHandles(painter, W, H, wEase);

    // PASS 5G: HOVER-TO-FOCUS 3D Active-Brane Spike Reticle & Dual-Mode SelfIE Inspector Card
    if (m_hoverFocus.active && m_hoverFocus.primaryId >= 0 && m_hoverFocus.primaryId < pk.numConcepts) {
        const auto pid = static_cast<std::size_t>(m_hoverFocus.primaryId);
        const auto &pc = pk.concepts[pid];
        const QColor domCol = (pc.domainIdx >= 0 && pc.domainIdx < int(pk.domains.size()))
                                  ? pk.domains[static_cast<std::size_t>(pc.domainIdx)].color
                                  : QColor("#c084fc");

        // Project both the exact surface hit point AND the primary spike concept's peak + floor drop
        float wx = 0.f, wy = 0.f, wz = 0.f, rx = 0.f, ry = 0.f, rz = 0.f;
        float hitSx = float(m_hoverPos.x());
        float hitSy = float(m_hoverPos.y());
        float hitZd = 1.f;
        mapWorldPos(m_hoverFocus.hitLon, m_hoverFocus.hitLat, m_hoverFocus.hitH + 0.015f,
                    0.f, kActHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        const bool okHit = projectPt(rx, ry, rz, float(W), float(H), wEase, hitSx, hitSy, hitZd);

        float pkSx = hitSx, pkSy = hitSy, pkZd = hitZd;
        float flSx = hitSx, flSy = hitSy, flZd = hitZd;
        mapWorldPos(pk.lon[pid], pk.lat[pid], m_hoverFocus.primaryPeakH + 0.02f,
                    0.f, kActHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        const bool okPk = projectPt(rx, ry, rz, float(W), float(H), wEase, pkSx, pkSy, pkZd);

        mapWorldPos(pk.lon[pid], pk.lat[pid], 0.0f, 0.f, kActHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        const bool okFl = projectPt(rx, ry, rz, float(W), float(H), wEase, flSx, flSy, flZd);

        // Soft lilac surface cursor ring + tether to snapped concept peak + vertical stem to floor
        if (okHit) {
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor(233, 213, 255, 115), 1.2, Qt::DashLine));
            painter->drawEllipse(QPointF(hitSx, hitSy), 6.0, 6.0);
        }
        if (okPk) {
            if (okFl && wEase < 0.4f) {
                painter->setPen(QPen(QColor(domCol.red(), domCol.green(), domCol.blue(), 155), 1.3, Qt::DotLine));
                painter->drawLine(QPointF(flSx, flSy), QPointF(pkSx, pkSy));
            }
            if (okHit && std::hypot(pkSx - hitSx, pkSy - hitSy) > 4.0) {
                painter->setPen(QPen(QColor(216, 180, 254, 185), 1.3));
                painter->drawLine(QPointF(hitSx, hitSy), QPointF(pkSx, pkSy));
            }
            const double pulseR = 8.5 + 2.0 * std::sin(m_animSec * 7.5);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(domCol, 2.0));
            painter->drawEllipse(QPointF(pkSx, pkSy), pulseR, pulseR);
            painter->setBrush(Qt::white);
            painter->setPen(QPen(QColor("#140b24"), 1.5));
            painter->drawEllipse(QPointF(pkSx, pkSy), 4.0, 4.0);
        }

        const QPointF anchorPt = okPk ? QPointF(pkSx, pkSy) : m_hoverPos;
        const float localPeakH = std::max(m_hoverFocus.hitH, m_hoverFocus.primaryPeakH);
        drawFocusInspectorCard(painter, W, H, anchorPt, m_hoverFocus.primaryId, m_hoverFocus.cluster,
                               localPeakH, /*fromCanvas=*/true);
    } else if (m_sidebarHoverId >= 0 && m_sidebarHoverId < pk.numConcepts) {
        const auto sid = static_cast<std::size_t>(m_sidebarHoverId);
        const auto &pc = pk.concepts[sid];
        const QColor domCol = (pc.domainIdx >= 0 && pc.domainIdx < int(pk.domains.size()))
                                  ? pk.domains[static_cast<std::size_t>(pc.domainIdx)].color
                                  : QColor("#c084fc");
        const float hS = sampleGrid(m_curZAct, pk.lon[sid], pk.lat[sid]);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(pk.lon[sid], pk.lat[sid], hS + 0.03f, 0.f, kActHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.10f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const double pulseR = 8.5 + 2.0 * std::sin(m_animSec * 7.5);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(domCol, 2.0));
            painter->drawEllipse(QPointF(sx, sy), pulseR, pulseR);
            painter->setBrush(Qt::white);
            painter->setPen(QPen(QColor("#140b24"), 1.5));
            painter->drawEllipse(QPointF(sx, sy), 3.8, 3.8);
            drawFocusInspectorCard(painter, W, H, QPointF(sx, sy), m_sidebarHoverId, {}, hS, /*fromCanvas=*/false);
        }
    }
}

void XenobraneFlightItem::hoverMoveEvent(QHoverEvent *event) {
    m_hoverPos = event->position();
    m_hoverInside = true;
    resolveHoverFocus(m_hoverPos, true);
}

void XenobraneFlightItem::hoverLeaveEvent(QHoverEvent *) {
    m_hoverInside = false;
    m_peakDwellTimer.stop();
    m_dwellTargetKey.clear();
    m_activePeakKey.clear();
    m_hoveredPinIdx = -1;
    if (m_draggingPinIdx < 0) setCursor(Qt::ArrowCursor);
    if (m_hoverFocus.active || !m_hoverText.isEmpty() || !m_hoverConcepts.isEmpty()) {
        m_hoverFocus = HoverFocus{};
        m_hoverConcepts.clear();
        m_hoverText.clear();
        emit hoverChanged();
        update();
    }
}

void XenobraneFlightItem::mousePressEvent(QMouseEvent *event) {
    m_pressMouse = event->position();
    m_lastMouse = event->position();
    if (event->button() == Qt::LeftButton) {
        const int hitPin = hitTestSculptHandle(event->position());
        if (hitPin >= 0 && hitPin < static_cast<int>(m_sculptPins.size())) {
            m_draggingPinIdx = hitPin;
            m_hoveredPinIdx = hitPin;
            m_dragPinStartStrength = double(m_sculptPins[static_cast<std::size_t>(hitPin)].strength);
            m_sculptPreviewActive = true;
            setCursor(Qt::SizeVerCursor);
            update();
            return;
        }
        m_dragging = true;
    }
}

void XenobraneFlightItem::mouseMoveEvent(QMouseEvent *event) {
    if (m_draggingPinIdx >= 0 && m_draggingPinIdx < static_cast<int>(m_sculptPins.size())) {
        const QPointF cur = event->position();
        m_lastMouse = cur;
        // Drag UP -> stronger excitation (+); drag DOWN -> stronger directional ablation (-)
        const double dy = m_pressMouse.y() - cur.y();
        double nextStr = std::clamp(m_dragPinStartStrength + dy * 0.015, kSculptMinStrength, kSculptMaxStrength);
        if (std::abs(nextStr) < 0.06) nextStr = 0.0;
        auto &pin = m_sculptPins[static_cast<std::size_t>(m_draggingPinIdx)];
        if (std::abs(double(pin.strength) - nextStr) > 1e-3) {
            pin.strength = float(nextStr);
            m_sculptPreviewActive = true;
            m_hoverText = QString("Sculpting %1: %2%3%4")
                              .arg(pin.label, pin.strength >= 0.f ? "+" : "")
                              .arg(pin.strength, 0, 'f', 1)
                              .arg(pin.strength < -0.04f ? QStringLiteral(" (ablate ⊘)")
                                                         : (pin.strength > 0.04f ? QStringLiteral(" (excite ▲)")
                                                                                 : QStringLiteral(" (neutral)")));
            syncFrame(false);
            emit hoverChanged();
            emit sculptPinStrengthChanged(pin.id, double(pin.strength));
            update();
        }
        return;
    }

    if (!m_dragging) return;
    const QPointF cur = event->position();
    const QPointF delta = cur - m_lastMouse;
    m_lastMouse = cur;
    m_yaw += delta.x() * 0.0075;
    const double minP = m_wrapAmt > 0.3 ? -1.45 : -0.55;
    m_pitch = std::clamp(m_pitch + delta.y() * 0.0075, minP, 1.53);
    m_fbDirty = true;
    update();
}

void XenobraneFlightItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() != Qt::LeftButton) return;
    if (m_draggingPinIdx >= 0) {
        const int pinIdx = m_draggingPinIdx;
        m_draggingPinIdx = -1;
        const bool wasLocked = (pinIdx < static_cast<int>(m_sculptPins.size()) &&
                                m_sculptPins[static_cast<std::size_t>(pinIdx)].locked);
        if (wasLocked) {
            syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
        }
        if (m_hoverInside) {
            m_hoverPos = event->position();
            resolveHoverFocus(m_hoverPos, true);
        } else {
            setCursor(Qt::ArrowCursor);
            update();
        }
        return;
    }
    m_dragging = false;
    const QPointF rel = event->position() - m_pressMouse;
    if (rel.manhattanLength() < 5.0) {
        // 1. Check click on any visible Stack Layer Rim Badge
        for (const auto &lr : m_layerHitRects) {
            if (lr.box.contains(event->position())) {
                setDepthT(double(lr.layerIdx));
                return;
            }
        }
        // 2. Click on a hovered spike: Shift+Click drops 3D sculpt handle; plain click pins ★ (+ SelfIE)
        m_hoverPos = event->position();
        m_hoverInside = true;
        resolveHoverFocus(event->position(), false);
        if (m_hoverFocus.active && m_hoverFocus.primaryId >= 0) {
            if (event->modifiers() & Qt::ShiftModifier) {
                addSculptPinFromConcept(m_hoverFocus.primaryId, 1.0);
                return;
            }
            const float localPeakH = std::max(m_hoverFocus.hitH, m_hoverFocus.primaryPeakH);
            const bool canSelfie = m_visualSelfieHoverEnabled || (m_textSelfieEnabled && activeBridge() != nullptr);
            if (m_pack && !m_steps.empty() && canSelfie &&
                localPeakH >= kSelfIeSpikeThreshold && !m_hoverFocus.cluster.empty()) {
                const int stepIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
                const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, m_pack->numTaps - 1));
                schedulePeakDecode(stepIdx, dIdx, m_hoverFocus.primaryId, localPeakH,
                                   m_hoverFocus.cluster, /*immediate=*/true);
            }
            setPinnedConceptId(m_pinnedConceptId == m_hoverFocus.primaryId ? -1 : m_hoverFocus.primaryId);
        } else {
            update();
        }
    } else if (m_hoverInside) {
        resolveHoverFocus(m_hoverPos, true);
    }
}

void XenobraneFlightItem::wheelEvent(QWheelEvent *event) {
    const int dy = event->angleDelta().y();
    if (dy == 0) return;
    const auto mods = event->modifiers();
    const bool scrollLayers = (m_fullStack && !(mods & Qt::ControlModifier)) ||
                              (mods & Qt::ShiftModifier);
    if (scrollLayers && numTaps() > 1) {
        // Smooth vertical scroll through the cortical layer stack!
        const double dir = dy > 0 ? 1.0 : -1.0;
        const double step = std::max(0.25, double(numTaps() - 1) / 14.0);
        scrollLayer(dir * step);
        event->accept();
        return;
    }
    const double factor = dy > 0 ? 1.09 : 0.92;
    m_zoom = std::clamp(m_zoom * factor, 0.55, 2.8);
    m_fbDirty = true;
    update();
}

// ============================================================================
// MOSS-Image Autobrane Exclusives: Spatial Region Probing & Visual SelfIE
// ============================================================================

void XenobraneFlightItem::setSpatialSculptScoped(bool v) {
    if (m_spatialSculptScoped == v) return;
    m_spatialSculptScoped = v;
    emit spatialChanged();
    if (lockedPinCount() > 0) {
        syncSculptLocksToServer(/*forceClear=*/false);
    }
}

void XenobraneFlightItem::setSpatialGrid(const std::vector<float> &gridNxH, int gridH, int gridW,
                                         int hiddenDim, int layerIdx) {
    if (gridH <= 0 || gridW <= 0 || hiddenDim <= 0 ||
        static_cast<int>(gridNxH.size()) < gridH * gridW * hiddenDim) {
        m_spatialGrid.clear();
        m_spatialGridH = 0;
        m_spatialGridW = 0;
        m_spatialHiddenDim = 0;
        m_spatialProbeActive = false;
        m_spatialProbeLabel.clear();
        emit spatialChanged();
        return;
    }
    m_spatialGrid = gridNxH;
    m_spatialGridH = gridH;
    m_spatialGridW = gridW;
    m_spatialHiddenDim = hiddenDim;
    m_spatialLayerIdx = layerIdx;
    m_spatialProbeActive = false;
    m_spatialBoxX0 = 0.f;
    m_spatialBoxY0 = 0.f;
    m_spatialBoxX1 = 1.f;
    m_spatialBoxY1 = 1.f;
    m_spatialProbeLabel.clear();
    emit spatialChanged();
}

void XenobraneFlightItem::probeSpatialPoint(double nx, double ny, double radius) {
    const double r = std::clamp(radius, 0.04, 0.50);
    probeSpatialBox(nx - r, ny - r, nx + r, ny + r);
}

void XenobraneFlightItem::probeSpatialBox(double x0, double y0, double x1, double y1) {
    if (!m_pack || !hasSpatialGrid()) return;
    const auto &pk = *m_pack;
    const int H = pk.hiddenDim;
    if (m_spatialHiddenDim != H) return;

    const float bx0 = clampf(float(std::min(x0, x1)), 0.f, 1.f);
    const float by0 = clampf(float(std::min(y0, y1)), 0.f, 1.f);
    const float bx1 = clampf(float(std::max(x0, x1)), 0.f, 1.f);
    const float by1 = clampf(float(std::max(y0, y1)), 0.f, 1.f);

    std::vector<double> acc(static_cast<std::size_t>(H), 0.0);
    int cnt = 0;
    for (int gy = 0; gy < m_spatialGridH; ++gy) {
        const float cy = (float(gy) + 0.5f) / float(m_spatialGridH);
        if (cy < by0 || cy > by1) continue;
        for (int gx = 0; gx < m_spatialGridW; ++gx) {
            const float cx = (float(gx) + 0.5f) / float(m_spatialGridW);
            if (cx < bx0 || cx > bx1) continue;
            const float *src = m_spatialGrid.data() +
                               static_cast<std::size_t>(gy * m_spatialGridW + gx) * static_cast<std::size_t>(H);
            for (int c = 0; c < H; ++c) acc[static_cast<std::size_t>(c)] += double(src[c]);
            ++cnt;
        }
    }
    if (cnt == 0) {
        const int gx = std::clamp(int(std::floor(0.5f * (bx0 + bx1) * float(m_spatialGridW))), 0, m_spatialGridW - 1);
        const int gy = std::clamp(int(std::floor(0.5f * (by0 + by1) * float(m_spatialGridH))), 0, m_spatialGridH - 1);
        const float *src = m_spatialGrid.data() +
                           static_cast<std::size_t>(gy * m_spatialGridW + gx) * static_cast<std::size_t>(H);
        for (int c = 0; c < H; ++c) acc[static_cast<std::size_t>(c)] = double(src[c]);
        cnt = 1;
    }

    // Find pack tap closest to m_spatialLayerIdx (L22)
    int tapIdx = sculptAnchorTap();
    int bestDist = 9999;
    for (int d = 0; d < int(pk.tapBlocks.size()); ++d) {
        const int dist = std::abs(pk.tapBlocks[static_cast<std::size_t>(d)] - m_spatialLayerIdx);
        if (dist < bestDist) {
            bestDist = dist;
            tapIdx = d;
        }
    }

    // Unit-L2 normalize -> store exact raw 3072-D vector for zero-bottleneck Spatial SelfIE ->
    // subtract muX[tapIdx] -> project via W_PK[tapIdx] + muT[tapIdx] -> unit-L2 64-D
    double n2 = 0.0;
    for (int c = 0; c < H; ++c) {
        acc[static_cast<std::size_t>(c)] /= double(cnt);
        n2 += acc[static_cast<std::size_t>(c)] * acc[static_cast<std::size_t>(c)];
    }
    const double invN = 1.0 / std::max(1e-8, std::sqrt(n2));

    m_spatialProbeRawH.resize(static_cast<std::size_t>(H));
    for (int c = 0; c < H; ++c) {
        m_spatialProbeRawH[static_cast<std::size_t>(c)] = float(acc[static_cast<std::size_t>(c)] * invN);
    }

    const float *muX = pk.muX.data() + static_cast<std::size_t>(tapIdx) * static_cast<std::size_t>(H);
    const float *wPk = pk.wPk.data() + static_cast<std::size_t>(tapIdx) * static_cast<std::size_t>(H) * 64;
    const float *muT = pk.muT.data() + static_cast<std::size_t>(tapIdx) * 64;

    std::array<float, 64> z64{};
    for (int k = 0; k < 64; ++k) z64[static_cast<std::size_t>(k)] = muT[k];
    for (int c = 0; c < H; ++c) {
        const float x = float(acc[static_cast<std::size_t>(c)] * invN) - muX[c];
        const float *wRow = wPk + static_cast<std::size_t>(c) * 64;
        for (int k = 0; k < 64; ++k) z64[static_cast<std::size_t>(k)] += x * wRow[k];
    }
    float zSq = 0.f;
    for (int k = 0; k < 64; ++k) zSq += z64[static_cast<std::size_t>(k)] * z64[static_cast<std::size_t>(k)];
    const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
    for (int k = 0; k < 64; ++k) z64[static_cast<std::size_t>(k)] *= invZ;

    m_spatialProbeZ64 = z64;
    m_spatialProbeActive = true;
    m_spatialBoxX0 = bx0;
    m_spatialBoxY0 = by0;
    m_spatialBoxX1 = bx1;
    m_spatialBoxY1 = by1;
    m_spatialProbeLabel = QString("Patch [%1..%2, %3..%4] (%5 cells)")
                              .arg(int(std::round(bx0 * 100)))
                              .arg(int(std::round(bx1 * 100)))
                              .arg(int(std::round(by0 * 100)))
                              .arg(int(std::round(by1 * 100)))
                              .arg(cnt);

    // Ensure at least one placeholder step exists so syncFrame renders the active spatial brane cleanly
    if (m_steps.empty()) {
        FlightStep rec;
        rec.seq = 0;
        rec.pos = 0;
        rec.tokenId = 0;
        rec.tokText = QStringLiteral("Spatial");
        rec.rawZ.assign(static_cast<std::size_t>(pk.numTaps), z64);
        rec.emaZ.assign(static_cast<std::size_t>(pk.numTaps), z64);
        rec.pos3.assign(static_cast<std::size_t>(pk.numTaps), std::array<float, 3>{1.f, 0.f, 0.f});
        m_steps.push_back(std::move(rec));
        m_playT = 0.0;
    }

    syncFrame(true);
    emit spatialChanged();
    if (m_spatialSculptScoped && lockedPinCount() > 0) {
        syncSculptLocksToServer(/*forceClear=*/false);
    }
    update();
}

void XenobraneFlightItem::clearSpatialProbe() {
    if (!m_spatialProbeActive) return;
    m_spatialProbeActive = false;
    m_spatialBoxX0 = 0.f;
    m_spatialBoxY0 = 0.f;
    m_spatialBoxX1 = 1.f;
    m_spatialBoxY1 = 1.f;
    m_spatialProbeLabel.clear();
    syncFrame(true);
    emit spatialChanged();
    if (m_spatialSculptScoped && lockedPinCount() > 0) {
        syncSculptLocksToServer(/*forceClear=*/false);
    }
    update();
}

void XenobraneFlightItem::renderVisualSelfieConcept(int conceptId) {
    if (!m_pack || conceptId < 0 || conceptId >= m_pack->numConcepts) return;
    const auto &pk = *m_pack;
    const float *u = pk.uXeno.data() + static_cast<std::size_t>(conceptId) * 64;
    renderVisualSelfieFromZ64(u, pk.concepts[static_cast<std::size_t>(conceptId)].name);
}

void XenobraneFlightItem::renderVisualSelfieActivePeak() {
    if (!m_pack) return;
    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < m_pack->numConcepts) {
        renderVisualSelfieConcept(m_pinnedConceptId);
        return;
    }
    if (!m_top10.empty()) {
        renderVisualSelfieConcept(m_top10[0]);
    }
}

void XenobraneFlightItem::clearVisualSelfie() {
    m_visualSelfiePath.clear();
    m_visualSelfieLabel.clear();
    emit visualSelfieChanged();
}

void XenobraneFlightItem::renderVisualSelfieFromZ64(const float z64[64], const QString &label) {
    if (!m_pack) return;
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) {
        m_sculptStatus = QStringLiteral("Server offline — cannot render Visual SelfIE peak");
        emit sculptChanged();
        return;
    }
    std::vector<float> vec = buildContrastiveVecFromZ64(z64);
    if (static_cast<int>(vec.size()) != m_pack->hiddenDim) return;

    double n2 = 0.0;
    for (float v : vec) n2 += double(v) * double(v);
    const float invN = float(1.0 / std::max(1e-8, std::sqrt(n2)));
    QByteArray raw(static_cast<int>(vec.size() * sizeof(float)), Qt::Uninitialized);
    auto *dst32 = reinterpret_cast<float *>(raw.data());
    for (std::size_t i = 0; i < vec.size(); ++i) dst32[i] = vec[i] * invN;

    if (m_visualSelfieReply) {
        QNetworkReply *old = m_visualSelfieReply.data();
        m_visualSelfieReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    QJsonObject payload;
    payload["direction_f32_b64"] = QString::fromLatin1(raw.toBase64());
    payload["strength"] = 0.45;
    payload["width"] = 512;
    payload["height"] = 512;
    payload["seed"] = 424242;
    payload["steps"] = 6;

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/render_peak"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);

    m_visualSelfieLabel = QString("Rendering Visual SelfIE: %1…").arg(label);
    m_sculptStatus = m_visualSelfieLabel;
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_visualSelfieReply = reply;
    emit visualSelfieChanged();
    emit sculptChanged();

    connect(reply, &QNetworkReply::finished, this, [this, reply, label]() {
        if (m_visualSelfieReply == reply) m_visualSelfieReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();
        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                m_visualSelfiePath = obj.value("path").toString();
                const double ms = obj.value("total_ms").toDouble(0.0);
                m_visualSelfieLabel = QString("%1 · %2s").arg(label).arg(ms / 1000.0, 0, 'f', 1);
                m_sculptStatus = QString("Visual SelfIE ready: %1").arg(m_visualSelfieLabel);
            } else {
                m_sculptStatus = QString("Visual SelfIE failed: %1").arg(obj.value("error").toString());
            }
        } else {
            m_sculptStatus = QStringLiteral("Visual SelfIE request failed (server busy/offline)");
        }
        emit visualSelfieChanged();
        emit sculptChanged();
    });
}
