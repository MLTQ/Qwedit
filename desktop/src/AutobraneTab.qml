import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Qwedit 1.0

// Native 3D MOSS-Image Autobrane & Visual Cortical Stack Observatory for Qwedit:
//   - Far-Left 8-Layer DiT Vertical Cortical Rail (L3..L39, centered on L22 semantic core)
//   - 60 FPS Phong-shaded 3D Brane + L-1/L+1 Ghosts + Full Stack + Flat <-> 3D Planet Shells
//   - Denoising Step Flight Ribbon (watch Progressive Greebling across sigma 1.0 -> 0.0!)
//   - Spatial Image Probe (hover/drag any region on the generated image -> <1 ms local Autobrane!)
//   - Interactive 3D Concept Sculpting, Orthogonal Ablation Locks & Visual SelfIE ("Render Peak")
Item {
    id: root

    property string packPath: backend.autobranePath
    property color accentColor: theme.accent
    property color accentFg: theme.accentForeground
    property int cornerRadius: Math.min(4, theme.radius)

    signal requestRegenerateSameSeed()

    readonly property bool hasFieldFocus: searchInput.activeFocus || extractInput.activeFocus
    readonly property string activeImagePath: {
        if (backend.autobraneImagePath.length > 0) return backend.autobraneImagePath
        return backend.currentImagePath
    }

    function shortPackLabel(p) {
        if (!p || p.length === 0) return "(no pack)"
        var parts = p.split("/")
        var fn = parts[parts.length - 1]
        return fn.replace(/\.bin$/i, "")
    }

    function packIndexOf(p) {
        var list = backend.autobranePacks
        for (var i = 0; i < list.length; ++i) {
            if (list[i] === p) return i
        }
        return 0
    }

    component AbPill: Rectangle {
        property string text: ""
        property bool active: false
        property bool pillEnabled: true
        property color activeColor: root.accentColor
        property string tip: ""
        signal clicked()

        height: 24
        implicitWidth: pillLbl.implicitWidth + 12
        radius: root.cornerRadius
        opacity: pillEnabled ? 1.0 : 0.42
        color: active
            ? Qt.rgba(Qt.color(activeColor).r, Qt.color(activeColor).g, Qt.color(activeColor).b, 0.24)
            : (pillMa.containsMouse ? "#27272a" : "#18181b")
        border.width: 1
        border.color: active ? activeColor : (pillMa.containsMouse ? "#52525b" : "#27272a")

        Text {
            id: pillLbl
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 10
            font.bold: parent.active
            color: parent.active ? "#f4f4f5" : "#a1a1aa"
        }
        MouseArea {
            id: pillMa
            anchors.fill: parent
            hoverEnabled: true
            enabled: parent.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: parent.clicked()
        }
        ToolTip.visible: pillMa.containsMouse && tip.length > 0
        ToolTip.text: tip
        ToolTip.delay: 350
    }

    Shortcut {
        sequence: "Up"
        enabled: root.visible && !root.hasFieldFocus && flight.numTaps > 1
        onActivated: flight.scrollLayer(1.0)
    }
    Shortcut {
        sequence: "Down"
        enabled: root.visible && !root.hasFieldFocus && flight.numTaps > 1
        onActivated: flight.scrollLayer(-1.0)
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── FAR-LEFT 8-LAYER DIT VERTICAL CORTICAL RAIL (width: 96) ─────────────────────────────
        Rectangle {
            Layout.preferredWidth: 96
            Layout.fillHeight: true
            color: "#111114"

            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: "#27272a" }

            WheelHandler {
                acceptedDevices: PointerDevice.Mouse | PointerDevice.TouchPad
                onWheel: function(ev) {
                    if (flight.numTaps <= 1) return
                    flight.scrollLayer(ev.angleDelta.y > 0 ? 0.5 : -0.5)
                    ev.accepted = true
                }
            }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 7
                spacing: 6

                Label {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    text: "DIT STACK"
                    font.family: "monospace"
                    font.pixelSize: 9
                    font.bold: true
                    font.letterSpacing: 1.0
                    color: root.accentColor
                }

                Rectangle {
                    Layout.fillWidth: true
                    height: 24
                    radius: root.cornerRadius
                    color: "#18181b"
                    border.width: 1
                    border.color: root.accentColor
                    Label {
                        anchors.centerIn: parent
                        text: {
                            var idx = Math.round(flight.depthT)
                            return (idx >= 0 && idx < flight.tapLabels.length) ? flight.tapLabels[idx] : "L22/42"
                        }
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        color: "#f4f4f5"
                    }
                }

                // Vertical depth slider + clickable layer badges
                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 4

                    Slider {
                        id: depthSlider
                        orientation: Qt.Vertical
                        Layout.fillHeight: true
                        Layout.preferredWidth: 22
                        from: 0
                        to: Math.max(1, flight.numTaps - 1)
                        stepSize: 0.05
                        value: flight.depthT
                        onMoved: flight.depthT = value
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 3

                        Repeater {
                            model: Math.max(0, flight.numTaps)
                            delegate: Rectangle {
                                required property int index
                                readonly property int tapIdx: Math.max(0, flight.numTaps - 1 - index)
                                readonly property int activeIdx: Math.round(flight.depthT)
                                readonly property bool isCur: tapIdx === activeIdx
                                readonly property bool isUp: tapIdx === activeIdx + 1
                                readonly property bool isDn: tapIdx === activeIdx - 1

                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                radius: 3
                                color: isCur
                                    ? Qt.rgba(Qt.color(root.accentColor).r, Qt.color(root.accentColor).g, Qt.color(root.accentColor).b, 0.25)
                                    : (isUp ? "#0c2233" : (isDn ? "#281326" : "#18181b"))
                                border.width: 1
                                border.color: isCur ? root.accentColor : (isUp ? "#38bdf8" : (isDn ? "#d946ef" : "#27272a"))

                                Label {
                                    anchors.centerIn: parent
                                    text: (tapIdx < flight.tapLabels.length)
                                          ? flight.tapLabels[tapIdx].replace(/\/42$/, "")
                                          : ("D" + tapIdx)
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: isCur
                                    color: isCur ? "#ffffff" : (isUp ? "#7dd3fc" : (isDn ? "#f0abfc" : "#a1a1aa"))
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: flight.depthT = tapIdx
                                }
                            }
                        }
                    }
                }

                AbPill {
                    Layout.fillWidth: true
                    text: flight.sweepingLayers ? "⏸ STOP" : "↕ SWEEP"
                    active: flight.sweepingLayers
                    tip: "Continuously sweep through all 8 MOSS DiT layers (L3 -> L39)"
                    onClicked: flight.toggleSweepLayers()
                }
            }
        }

        // ── CENTER 3D AUTOBRANE CANVAS + TOP BAR + DENOISING RIBBON ─────────────────────────────
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Top Autobrane toolbar (2 compact rows: View/Detail + Dual SelfIE Controls)
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 74
                color: "#141417"
                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: "#27272a" }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 10
                    anchors.topMargin: 5
                    anchors.bottomMargin: 5
                    spacing: 4

                    // Row 1: Pack selector + 3D View presets + Flight/Sync
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        ComboBox {
                            id: packCombo
                            Layout.preferredWidth: 250
                            Layout.preferredHeight: 28
                            font.family: "monospace"
                            font.pixelSize: 10
                            model: {
                                var out = []
                                var list = backend.autobranePacks
                                for (var i = 0; i < list.length; ++i) out.push(root.shortPackLabel(list[i]))
                                return out.length > 0 ? out : ["(building packs...)"]
                            }
                            currentIndex: root.packIndexOf(backend.autobranePath)
                            enabled: backend.autobranePacks.length > 0
                            onActivated: function(idx) {
                                if (idx >= 0 && idx < backend.autobranePacks.length) {
                                    backend.autobranePath = backend.autobranePacks[idx]
                                }
                            }
                        }

                        AbPill {
                            text: flight.wrapGlobe ? "🌍 GLOBE" : "🗺 FLAT"
                            active: flight.wrapGlobe
                            tip: "Morph between unwrapped Flat Brane and 3D Planet Concentric Shells"
                            onClicked: flight.toggleWrapGlobe()
                        }
                        AbPill {
                            text: "STACK"
                            active: flight.fullStack
                            tip: "Explode all 8 MOSS DiT layers simultaneously"
                            onClicked: flight.fullStack = !flight.fullStack
                        }
                        AbPill {
                            text: "GHOSTS"
                            active: flight.showAdjGhosts
                            tip: "Show translucent L-1 (magenta) and L+1 (cyan) adjacent branes"
                            onClicked: flight.showAdjGhosts = !flight.showAdjGhosts
                        }
                        AbPill {
                            text: "SIDE"
                            tip: "Side cortical sandwich camera preset"
                            onClicked: flight.setCameraPreset("side_stack")
                        }
                        AbPill {
                            text: "ISO"
                            tip: "Isometric overview camera preset"
                            onClicked: flight.setCameraPreset("iso")
                        }
                        AbPill {
                            text: "LABELS"
                            active: flight.showDomainLabels
                            tip: "Toggle 20-domain continent labels"
                            onClicked: flight.showDomainLabels = !flight.showDomainLabels
                        }

                        Item { Layout.fillWidth: true }

                        AbPill {
                            text: flight.playingFlight ? "⏸ PAUSE" : "▶ FLIGHT"
                            active: flight.playingFlight
                            pillEnabled: flight.tokenCount > 1
                            tip: "Animate through denoising steps (Step 1 -> Final)"
                            onClicked: flight.togglePlayFlight()
                        }
                        AbPill {
                            text: "↻ SYNC"
                            tip: "Re-sync latest run & spatial grid from qwedit-serve"
                            onClicked: {
                                backend.refreshAutobranePacks()
                                backend.fetchAutobraneRun(true)
                            }
                        }
                    }

                    // Row 2: Terrain DETAIL Slider + Hover Dual SelfIE controls (Visual + Cross-Species LLM Text)
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Label {
                            text: "DETAIL"
                            font.family: "monospace"
                            font.pixelSize: 9
                            font.bold: true
                            color: "#a1a1aa"
                        }
                        Slider {
                            id: detailSlider
                            Layout.preferredWidth: 130
                            Layout.preferredHeight: 24
                            from: 0.0
                            to: 1.0
                            stepSize: 0.02
                            value: flight.terrainDetail
                            onMoved: flight.terrainDetail = value
                            ToolTip.visible: hovered || pressed
                            ToolTip.text: "Terrain sharpness & peak detail (0% smooth continents -> 100% razor-sharp 120×60 ridges)"
                        }
                        Label {
                            text: Math.round(flight.terrainDetail * 100) + "%"
                            Layout.preferredWidth: 32
                            font.family: "monospace"
                            font.pixelSize: 10
                            font.bold: true
                            color: root.accentColor
                        }

                        Rectangle { width: 1; height: 16; color: "#27272a" }

                        AbPill {
                            text: "👁 VIS SELFIE"
                            active: flight.visualSelfieHoverEnabled
                            activeColor: "#e879f9"
                            tip: "Hover-dwell (380ms) renders MOSS's own 384×384 Visual SelfIE directly inside the 3D hover tooltip"
                            onClicked: flight.visualSelfieHoverEnabled = !flight.visualSelfieHoverEnabled
                        }

                        AbPill {
                            text: "💬 TXT SELFIE"
                            active: flight.textSelfieEnabled
                            activeColor: "#34d399"
                            pillEnabled: flight.availableTextSelfieBridges.length > 0
                            tip: "Cross-Species Neuralese SelfIE: translates MOSS L22 peak through Plato's Key bridge into a sibling local LLM"
                            onClicked: flight.textSelfieEnabled = !flight.textSelfieEnabled
                        }

                        ComboBox {
                            id: bridgeCombo
                            Layout.preferredWidth: 148
                            Layout.preferredHeight: 24
                            font.family: "monospace"
                            font.pixelSize: 9
                            visible: flight.availableTextSelfieBridges.length > 0
                            enabled: flight.textSelfieEnabled
                            opacity: flight.textSelfieEnabled ? 1.0 : 0.45
                            model: flight.availableTextSelfieBridges
                            currentIndex: flight.selectedBridgeIndex
                            onActivated: function(idx) {
                                flight.selectedBridgeIndex = idx
                            }
                        }

                        Item { Layout.fillWidth: true }

                        Label {
                            text: flight.loaded
                                  ? (flight.conceptCount.toLocaleString() + " concepts · 120×60 direct")
                                  : ""
                            font.family: "monospace"
                            font.pixelSize: 9
                            color: "#71717a"
                        }
                    }
                }
            }

            // Main 60 FPS 3D Autobrane Viewport
            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: "#0b0b0e"
                clip: true

                AutobraneFlight {
                    id: flight
                    anchors.fill: parent
                    packPath: root.packPath
                    apiBaseUrl: backend.serverUrl
                    accentColor: root.accentColor
                    generationBusy: backend.busy
                    showAdjGhosts: true
                    showDomainLabels: true
                    showRibbon: true
                    showWire: true
                    selfIeEnabled: false

                    Component.onCompleted: {
                        backend.attachAutobraneViewer(flight)
                    }
                }

                // Floating top-left HUD pill
                Rectangle {
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.margins: 12
                    radius: root.cornerRadius
                    color: Qt.rgba(14/255, 14/255, 18/255, 0.88)
                    border.width: 1
                    border.color: flight.spatialProbeActive ? "#38bdf8" : "#27272a"
                    width: Math.min(parent.width - 24, hudCol.implicitWidth + 20)
                    height: hudCol.implicitHeight + 12

                    ColumnLayout {
                        id: hudCol
                        anchors.centerIn: parent
                        spacing: 2
                        RowLayout {
                            spacing: 8
                            Label {
                                text: flight.stepLabel
                                font.family: "monospace"
                                font.pixelSize: 10
                                font.bold: true
                                color: flight.spatialProbeActive ? "#38bdf8" : root.accentColor
                            }
                            Label {
                                text: flight.hudTitle
                                font.pixelSize: 11
                                font.bold: true
                                color: "#f4f4f5"
                                elide: Text.ElideRight
                                Layout.maximumWidth: 460
                            }
                        }
                        Label {
                            text: flight.loaded
                                  ? (flight.famTag + " · " + flight.conceptCount + " concepts · drag to orbit · click peak to pin")
                                  : "Waiting for Autobrane pack in results/autobrane/*.bin…"
                            font.family: "monospace"
                            font.pixelSize: 9
                            color: "#71717a"
                            elide: Text.ElideRight
                            Layout.maximumWidth: 520
                        }
                    }
                }

                // Floating bottom-left hover tooltip when hovering spikes
                Rectangle {
                    visible: flight.hoverText.length > 0
                    anchors.left: parent.left
                    anchors.bottom: parent.bottom
                    anchors.margins: 12
                    radius: root.cornerRadius
                    color: Qt.rgba(14/255, 14/255, 18/255, 0.90)
                    border.width: 1
                    border.color: "#3f3f46"
                    width: Math.min(parent.width - 24, hoverLbl.implicitWidth + 18)
                    height: hoverLbl.implicitHeight + 10
                    Label {
                        id: hoverLbl
                        anchors.centerIn: parent
                        text: flight.hoverText
                        font.family: "monospace"
                        font.pixelSize: 10
                        color: "#e4e4e7"
                    }
                }
            }

            // Bottom Denoising Step Scrubber Strip
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 40
                color: "#141417"
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: "#27272a" }

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 10
                    spacing: 8

                    Label {
                        text: "DENOISING"
                        font.family: "monospace"
                        font.pixelSize: 9
                        font.bold: true
                        color: "#71717a"
                    }

                    Flickable {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        contentWidth: stepChipsRow.implicitWidth
                        clip: true

                        Row {
                            id: stepChipsRow
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 5

                            Repeater {
                                model: flight.flightTokens
                                delegate: Rectangle {
                                    required property var modelData
                                    required property int index
                                    readonly property bool isCur: !flight.spatialProbeActive && Math.round(flight.playT) === index
                                    height: 24
                                    width: chipLbl.implicitWidth + 14
                                    radius: root.cornerRadius
                                    color: isCur
                                        ? Qt.rgba(Qt.color(root.accentColor).r, Qt.color(root.accentColor).g, Qt.color(root.accentColor).b, 0.28)
                                        : "#18181b"
                                    border.width: 1
                                    border.color: isCur ? root.accentColor : "#27272a"
                                    Label {
                                        id: chipLbl
                                        anchors.centerIn: parent
                                        text: modelData.text || ("S" + (index + 1))
                                        font.family: "monospace"
                                        font.pixelSize: 10
                                        font.bold: isCur
                                        color: isCur ? "#ffffff" : "#a1a1aa"
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            flight.clearSpatialProbe()
                                            flight.jumpToToken(index)
                                        }
                                    }
                                }
                            }

                            Label {
                                visible: flight.flightTokens.length === 0
                                anchors.verticalCenter: parent.verticalCenter
                                text: "Generate an image in Studio to stream live MOSS denoising steps here…"
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: "#71717a"
                            }
                        }
                    }
                }
            }
        }

        // ── RIGHT INSPECTOR: SPATIAL IMAGE PROBE + SCULPTING + VISUAL SELFIE + MIND READER ──────
        Rectangle {
            Layout.preferredWidth: 356
            Layout.fillHeight: true
            color: "#141417"

            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: "#27272a" }

            Flickable {
                anchors.fill: parent
                anchors.margins: 10
                contentWidth: width
                contentHeight: rightCol.implicitHeight + 16
                clip: true

                ColumnLayout {
                    id: rightCol
                    width: parent.width
                    spacing: 10

                    // ── CARD 1: SPATIAL IMAGE PROBE (HOVER / DRAG BOX ON IMAGE) ──
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: spatialCol.implicitHeight + 16
                        radius: root.cornerRadius
                        color: "#18181b"
                        border.width: 1
                        border.color: flight.spatialProbeActive ? "#38bdf8" : "#27272a"

                        ColumnLayout {
                            id: spatialCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Label {
                                    text: "SPATIAL IMAGE PROBE (L22 16×16)"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: flight.spatialProbeActive ? "#38bdf8" : root.accentColor
                                    Layout.fillWidth: true
                                }
                                AbPill {
                                    text: "WHOLE"
                                    active: !flight.spatialProbeActive
                                    pillEnabled: flight.spatialProbeActive
                                    onClicked: {
                                        spatialProbeCanvas.hasPinnedBox = false
                                        flight.clearSpatialProbe()
                                    }
                                }
                            }

                            Item {
                                id: spatialProbeCanvas
                                Layout.fillWidth: true
                                Layout.preferredHeight: 190
                                clip: true

                                property bool draggingBox: false
                                property bool hasPinnedBox: false
                                property real boxX0: 0
                                property real boxY0: 0
                                property real boxX1: 1
                                property real boxY1: 1
                                property real hoverNx: -1
                                property real hoverNy: -1

                                Rectangle {
                                    anchors.fill: parent
                                    radius: 3
                                    color: "#0e0e10"
                                    border.width: 1
                                    border.color: "#27272a"
                                }

                                Image {
                                    id: spatialImg
                                    anchors.fill: parent
                                    anchors.margins: 2
                                    fillMode: Image.PreserveAspectFit
                                    cache: false
                                    smooth: true
                                    source: root.activeImagePath.length > 0 ? ("file://" + root.activeImagePath) : ""

                                    // Compute painted image rect inside spatialImg
                                    readonly property real imgX: (width - paintedWidth) * 0.5
                                    readonly property real imgY: (height - paintedHeight) * 0.5
                                }

                                Label {
                                    anchors.centerIn: parent
                                    visible: root.activeImagePath.length === 0
                                    text: "No image yet — hover or drag box\nafter generating to probe local patches"
                                    horizontalAlignment: Text.AlignHCenter
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    color: "#52525b"
                                }

                                // Live hover lens circle
                                Rectangle {
                                    visible: flight.hasSpatialGrid && !spatialProbeCanvas.draggingBox &&
                                             !spatialProbeCanvas.hasPinnedBox && spatialProbeCanvas.hoverNx >= 0
                                    width: Math.max(24, spatialImg.paintedWidth * 0.24)
                                    height: Math.max(24, spatialImg.paintedHeight * 0.24)
                                    radius: width * 0.5
                                    x: 2 + spatialImg.imgX + spatialProbeCanvas.hoverNx * spatialImg.paintedWidth - width * 0.5
                                    y: 2 + spatialImg.imgY + spatialProbeCanvas.hoverNy * spatialImg.paintedHeight - height * 0.5
                                    color: Qt.rgba(56/255, 189/255, 248/255, 0.14)
                                    border.width: 1.5
                                    border.color: "#38bdf8"
                                }

                                // Dragged / pinned spatial selection box
                                Rectangle {
                                    visible: flight.hasSpatialGrid && (spatialProbeCanvas.draggingBox || spatialProbeCanvas.hasPinnedBox)
                                    readonly property real nx0: Math.min(spatialProbeCanvas.boxX0, spatialProbeCanvas.boxX1)
                                    readonly property real ny0: Math.min(spatialProbeCanvas.boxY0, spatialProbeCanvas.boxY1)
                                    readonly property real nx1: Math.max(spatialProbeCanvas.boxX0, spatialProbeCanvas.boxX1)
                                    readonly property real ny1: Math.max(spatialProbeCanvas.boxY0, spatialProbeCanvas.boxY1)
                                    x: 2 + spatialImg.imgX + nx0 * spatialImg.paintedWidth
                                    y: 2 + spatialImg.imgY + ny0 * spatialImg.paintedHeight
                                    width: Math.max(6, (nx1 - nx0) * spatialImg.paintedWidth)
                                    height: Math.max(6, (ny1 - ny0) * spatialImg.paintedHeight)
                                    color: Qt.rgba(56/255, 189/255, 248/255, 0.18)
                                    border.width: 1.5
                                    border.color: "#38bdf8"
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    enabled: flight.hasSpatialGrid && spatialImg.paintedWidth > 8
                                    cursorShape: Qt.CrossCursor

                                    function normCoords(mx, my) {
                                        var nx = (mx - 2 - spatialImg.imgX) / Math.max(1, spatialImg.paintedWidth)
                                        var ny = (my - 2 - spatialImg.imgY) / Math.max(1, spatialImg.paintedHeight)
                                        return [Math.max(0, Math.min(1, nx)), Math.max(0, Math.min(1, ny))]
                                    }

                                    onPositionChanged: function(ev) {
                                        var c = normCoords(ev.x, ev.y)
                                        spatialProbeCanvas.hoverNx = c[0]
                                        spatialProbeCanvas.hoverNy = c[1]
                                        if (spatialProbeCanvas.draggingBox) {
                                            spatialProbeCanvas.boxX1 = c[0]
                                            spatialProbeCanvas.boxY1 = c[1]
                                            flight.probeSpatialBox(spatialProbeCanvas.boxX0, spatialProbeCanvas.boxY0, c[0], c[1])
                                        } else if (!spatialProbeCanvas.hasPinnedBox) {
                                            flight.probeSpatialPoint(c[0], c[1], 0.13)
                                        }
                                    }
                                    onPressed: function(ev) {
                                        var c = normCoords(ev.x, ev.y)
                                        spatialProbeCanvas.draggingBox = true
                                        spatialProbeCanvas.hasPinnedBox = false
                                        spatialProbeCanvas.boxX0 = c[0]
                                        spatialProbeCanvas.boxY0 = c[1]
                                        spatialProbeCanvas.boxX1 = c[0]
                                        spatialProbeCanvas.boxY1 = c[1]
                                    }
                                    onReleased: function(ev) {
                                        if (!spatialProbeCanvas.draggingBox) return
                                        var c = normCoords(ev.x, ev.y)
                                        spatialProbeCanvas.draggingBox = false
                                        var dx = Math.abs(c[0] - spatialProbeCanvas.boxX0)
                                        var dy = Math.abs(c[1] - spatialProbeCanvas.boxY0)
                                        if (dx < 0.03 && dy < 0.03) {
                                            // Single click toggles pinned circle probe
                                            spatialProbeCanvas.boxX0 = Math.max(0, c[0] - 0.12)
                                            spatialProbeCanvas.boxY0 = Math.max(0, c[1] - 0.12)
                                            spatialProbeCanvas.boxX1 = Math.min(1, c[0] + 0.12)
                                            spatialProbeCanvas.boxY1 = Math.min(1, c[1] + 0.12)
                                        } else {
                                            spatialProbeCanvas.boxX1 = c[0]
                                            spatialProbeCanvas.boxY1 = c[1]
                                        }
                                        spatialProbeCanvas.hasPinnedBox = true
                                        flight.probeSpatialBox(spatialProbeCanvas.boxX0, spatialProbeCanvas.boxY0,
                                                               spatialProbeCanvas.boxX1, spatialProbeCanvas.boxY1)
                                    }
                                    onExited: {
                                        spatialProbeCanvas.hoverNx = -1
                                        if (!spatialProbeCanvas.draggingBox && !spatialProbeCanvas.hasPinnedBox) {
                                            flight.clearSpatialProbe()
                                        }
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Label {
                                    text: flight.hasSpatialGrid
                                          ? (flight.spatialProbeActive ? flight.spatialProbeLabel : "Hover to probe · drag to lock box")
                                          : "Spatial grid populates on generation"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    color: "#a1a1aa"
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                                AbPill {
                                    text: "SCOPE LOCKS"
                                    active: flight.spatialSculptScoped
                                    activeColor: "#38bdf8"
                                    pillEnabled: flight.spatialProbeActive
                                    tip: "Restrict locked sculpt handles strictly to the selected spatial box"
                                    onClicked: flight.spatialSculptScoped = !flight.spatialSculptScoped
                                }
                            }
                        }
                    }

                    // ── CARD 2: 3D CONCEPT SCULPTING & LIVE EXTRACTION ──
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: sculptCol.implicitHeight + 16
                        radius: root.cornerRadius
                        color: "#18181b"
                        border.width: 1
                        border.color: flight.lockedPinCount > 0 ? "#fbbf24" : "#27272a"

                        ColumnLayout {
                            id: sculptCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Label {
                                    text: "CONCEPT SCULPTING (L14-L28)"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: flight.lockedPinCount > 0 ? "#fbbf24" : "#34d399"
                                    Layout.fillWidth: true
                                }
                                AbPill {
                                    text: "CLEAR"
                                    pillEnabled: flight.sculptPins.length > 0
                                    onClicked: flight.clearSculptPins()
                                }
                            }

                            // Free-form MOSS DiT concept extraction
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 5
                                TextField {
                                    id: extractInput
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 30
                                    placeholderText: "Extract MOSS concept (e.g. ukiyo-e, neon rain)..."
                                    font.pixelSize: 11
                                    topPadding: 4
                                    bottomPadding: 4
                                    onAccepted: {
                                        if (text.trim().length > 0) flight.extractConceptQuery(text)
                                    }
                                }
                                AbPill {
                                    text: flight.extractBusy ? "…" : "EXTRACT"
                                    active: flight.extractBusy
                                    activeColor: "#34d399"
                                    pillEnabled: !flight.extractBusy && extractInput.text.trim().length > 0
                                    onClicked: flight.extractConceptQuery(extractInput.text)
                                }
                            }

                            // Active Sculpt Pins
                            Repeater {
                                model: flight.sculptPins
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    implicitHeight: pinCol.implicitHeight + 10
                                    radius: 3
                                    color: "#111114"
                                    border.width: 1
                                    border.color: modelData.locked ? "#fbbf24" : "#27272a"

                                    ColumnLayout {
                                        id: pinCol
                                        anchors.fill: parent
                                        anchors.margins: 5
                                        spacing: 3

                                        RowLayout {
                                            Layout.fillWidth: true
                                            spacing: 4
                                            Label {
                                                text: modelData.label
                                                font.pixelSize: 10
                                                font.bold: true
                                                color: "#f4f4f5"
                                                elide: Text.ElideRight
                                                Layout.fillWidth: true
                                            }
                                            Label {
                                                text: (modelData.strength >= 0 ? "+" : "") + Number(modelData.strength).toFixed(2)
                                                      + (modelData.strength < 0 ? " ABL" : " EXC")
                                                font.family: "monospace"
                                                font.pixelSize: 9
                                                color: modelData.strength < 0 ? "#c084fc" : "#34d399"
                                            }
                                            AbPill {
                                                text: modelData.locked ? "LOCKED" : "LOCK"
                                                active: modelData.locked
                                                activeColor: "#fbbf24"
                                                onClicked: flight.toggleSculptPinLock(modelData.id)
                                            }
                                            AbPill {
                                                text: "×"
                                                onClicked: flight.removeSculptPin(modelData.id)
                                            }
                                        }

                                        Slider {
                                            Layout.fillWidth: true
                                            from: -1.8
                                            to: 2.0
                                            stepSize: 0.05
                                            value: modelData.strength
                                            onMoved: flight.setSculptPinStrength(modelData.id, value, false)
                                            onPressedChanged: if (!pressed) flight.setSculptPinStrength(modelData.id, value, true)
                                        }
                                    }
                                }
                            }

                            Label {
                                visible: flight.sculptStatus.length > 0
                                Layout.fillWidth: true
                                text: flight.sculptStatus
                                font.family: "monospace"
                                font.pixelSize: 9
                                color: "#a1a1aa"
                                wrapMode: Text.WordWrap
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Button {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 32
                                    highlighted: true
                                    enabled: backend.serverOnline && !backend.busy
                                    text: backend.busy ? "Generating…" : "Re-Generate (Same Seed)"
                                    font.pixelSize: 11
                                    Material.roundedScale: root.cornerRadius
                                    onClicked: root.requestRegenerateSameSeed()
                                }
                            }
                        }
                    }

                    // ── CARD 3: VISUAL SELFIE ("RENDER PEAK TO PIXELS") ──
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: selfieCol.implicitHeight + 16
                        radius: root.cornerRadius
                        color: "#18181b"
                        border.width: 1
                        border.color: "#27272a"

                        ColumnLayout {
                            id: selfieCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Label {
                                    text: "VISUAL SELFIE (MOUNTAIN -> PIXELS)"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: "#f472b6"
                                    Layout.fillWidth: true
                                }
                                AbPill {
                                    text: flight.visualSelfieBusy ? "RENDERING…" : "👁 RENDER PEAK"
                                    active: flight.visualSelfieBusy
                                    activeColor: "#f472b6"
                                    pillEnabled: backend.serverOnline && !backend.busy && !flight.visualSelfieBusy &&
                                                 (flight.pinnedConceptId >= 0 || flight.topConcepts.length > 0)
                                    tip: "Lift active/pinned 3D mountain via W_PK^+ and render what MOSS sees"
                                    onClicked: flight.renderVisualSelfieActivePeak()
                                }
                            }

                            Rectangle {
                                visible: flight.visualSelfiePath.length > 0
                                Layout.fillWidth: true
                                Layout.preferredHeight: 164
                                radius: 3
                                color: "#0e0e10"
                                border.width: 1
                                border.color: "#3f3f46"
                                Image {
                                    anchors.fill: parent
                                    anchors.margins: 2
                                    fillMode: Image.PreserveAspectFit
                                    cache: false
                                    source: flight.visualSelfiePath.length > 0 ? ("file://" + flight.visualSelfiePath) : ""
                                }
                            }

                            Label {
                                visible: flight.visualSelfieLabel.length > 0
                                Layout.fillWidth: true
                                text: flight.visualSelfieLabel
                                font.family: "monospace"
                                font.pixelSize: 9
                                color: "#d4d4d8"
                                elide: Text.ElideRight
                            }
                        }
                    }

                    // ── CARD 4: CONCEPT BANK SEARCH + TOP-10 VISUAL MIND READER ──
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: mindCol.implicitHeight + 16
                        radius: root.cornerRadius
                        color: "#18181b"
                        border.width: 1
                        border.color: "#27272a"

                        ColumnLayout {
                            id: mindCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Label {
                                    text: "CONCEPT ATLAS SEARCH & MIND READER"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: "#a1a1aa"
                                    Layout.fillWidth: true
                                }
                                Label {
                                    text: flight.conceptCount + " topics"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    color: "#71717a"
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                TextField {
                                    id: searchInput
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 30
                                    placeholderText: "Search concepts (e.g. Koi, Gothic, Impasto, Neon)..."
                                    font.pixelSize: 11
                                    topPadding: 4
                                    bottomPadding: 4
                                    text: flight.searchQuery
                                    onTextEdited: flight.searchQuery = text
                                }
                                AbPill {
                                    visible: flight.searchQuery.length > 0
                                    text: "×"
                                    onClicked: flight.clearSearch()
                                }
                            }

                            // Search results list
                            Repeater {
                                model: flight.searchResults
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    height: 26
                                    radius: 3
                                    color: flight.pinnedConceptId === modelData.id ? "#27272a" : "#111114"
                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 6
                                        anchors.rightMargin: 4
                                        spacing: 5
                                        Rectangle { width: 6; height: 6; radius: 3; color: modelData.color || root.accentColor }
                                        Label {
                                            text: modelData.name
                                            font.pixelSize: 10
                                            color: "#e4e4e7"
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: flight.pinnedConceptId = modelData.id
                                            }
                                        }
                                        AbPill {
                                            text: "+"
                                            tip: "Drop 3D sculpt handle on this concept"
                                            onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0)
                                        }
                                        AbPill {
                                            text: "👁"
                                            tip: "Visual SelfIE: render this concept peak"
                                            pillEnabled: backend.serverOnline && !backend.busy && !flight.visualSelfieBusy
                                            onClicked: flight.renderVisualSelfieConcept(modelData.id)
                                        }
                                    }
                                }
                            }

                            // Top-10 Active Concepts (shown when not searching)
                            Repeater {
                                model: flight.searchQuery.length === 0 ? flight.topConcepts : []
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    height: 28
                                    radius: 3
                                    color: "#111114"

                                    Rectangle {
                                        anchors.left: parent.left
                                        anchors.top: parent.top
                                        anchors.bottom: parent.bottom
                                        width: parent.width * Math.max(0.05, Math.min(1.0, modelData.pct || 0.1))
                                        radius: 3
                                        color: Qt.rgba(Qt.color(modelData.color || root.accentColor).r,
                                                       Qt.color(modelData.color || root.accentColor).g,
                                                       Qt.color(modelData.color || root.accentColor).b, 0.20)
                                    }

                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 6
                                        anchors.rightMargin: 4
                                        spacing: 5
                                        Label {
                                            text: "#" + modelData.rank
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            color: "#71717a"
                                            Layout.preferredWidth: 20
                                        }
                                        Label {
                                            text: modelData.name
                                            font.pixelSize: 10
                                            font.bold: modelData.rank <= 3
                                            color: "#f4f4f5"
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: flight.pinnedConceptId = modelData.id
                                            }
                                        }
                                        Label {
                                            text: Number(modelData.cos).toFixed(2)
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            color: "#a1a1aa"
                                        }
                                        AbPill {
                                            text: "+"
                                            tip: "Sculpt / ablate this active concept"
                                            onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0)
                                        }
                                        AbPill {
                                            text: "👁"
                                            tip: "Visual SelfIE: render this mountain"
                                            pillEnabled: backend.serverOnline && !backend.busy && !flight.visualSelfieBusy
                                            onClicked: flight.renderVisualSelfieConcept(modelData.id)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
