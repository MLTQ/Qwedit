import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

ApplicationWindow {
    id: win
    width: 1240
    height: 800
    minimumWidth: 860
    minimumHeight: 560
    visible: true
    title: "Qwedit"
    color: "#0e0e10"

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.roundedScale: theme.radius

    property int activeTab: 0   // 0 = STUDIO, 1 = AUTOBRANE
    property int imgWidth: 1024
    property int imgHeight: 1024
    property int imgSteps: 4
    property real imgCfg: 1.0
    property bool helpVisible: false
    property bool logsVisible: false
    property string toastText: ""

    readonly property int smallRadius: Math.min(4, theme.radius)
    readonly property bool textInputFocused: promptEdit.activeFocus || negEdit.activeFocus || seedEdit.activeFocus || autobraneTab.hasFieldFocus

    Connections {
        target: backend
        function onHistoryPromptSelected(prompt, seed) {
            promptEdit.text = prompt
            seedEdit.text = seed
        }
        function onToastMessage(text) {
            win.toastText = text
            toastTimer.restart()
        }
    }

    Timer {
        id: toastTimer
        interval: 2600
        onTriggered: win.toastText = ""
    }

    function triggerGenerate() {
        if (backend.busy) {
            backend.cancelGeneration()
        } else {
            backend.generate(promptEdit.text, negEdit.text, win.imgWidth, win.imgHeight,
                             win.imgSteps, win.imgCfg, seedEdit.text)
        }
    }

    // Keyboard-first Omarchy shortcuts
    Shortcut {
        sequence: "Ctrl+Return"
        context: Qt.ApplicationShortcut
        onActivated: win.triggerGenerate()
    }
    Shortcut {
        sequence: "Space"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.triggerGenerate()
    }
    Shortcut {
        sequence: "Ctrl+S"
        context: Qt.ApplicationShortcut
        onActivated: backend.saveCurrentImage()
    }
    Shortcut {
        sequence: "L"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: backend.toggleVramLoad()
    }
    Shortcut {
        sequence: "G"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.logsVisible = !win.logsVisible
    }
    Shortcut {
        sequence: "C"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: backend.copyApiCurl(promptEdit.text, win.imgWidth, win.imgHeight,
                                         win.imgSteps, win.imgCfg, seedEdit.text)
    }
    Shortcut {
        sequence: "["
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: backend.stepHistory(1)
    }
    Shortcut {
        sequence: "]"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: backend.stepHistory(-1)
    }
    Shortcut {
        sequence: "?"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.helpVisible = !win.helpVisible
    }
    Shortcut {
        sequence: "Escape"
        context: Qt.ApplicationShortcut
        onActivated: {
            if (win.helpVisible) win.helpVisible = false
            else if (win.logsVisible) win.logsVisible = false
            else if (win.textInputFocused) rootItem.forceActiveFocus()
        }
    }
    Shortcut {
        sequence: "1"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.activeTab = 0
    }
    Shortcut {
        sequence: "2"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.activeTab = 1
    }
    Shortcut {
        sequence: "Q"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: Qt.quit()
    }

    Item {
        id: rootItem
        anchors.fill: parent
        focus: true
        LayoutMirroring.enabled: Qt.application.layoutDirection === Qt.RightToLeft
        LayoutMirroring.childrenInherit: true

        ColumnLayout {
            anchors.fill: parent
            spacing: 0

            // --- TOP TELEMETRY & SERVER BAR ---
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 54
                color: "#141417"

                Rectangle {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    height: 1
                    color: "#27272a"
                }

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    spacing: 12

                    // Brand mark
                    RowLayout {
                        spacing: 8
                        Rectangle {
                            width: 10
                            height: 10
                            radius: 5
                            color: !backend.serverOnline ? "#52525b"
                                 : backend.busy ? theme.accent
                                 : backend.modelLoaded ? "#22c55e" : "#eab308"
                        }
                        Label {
                            text: "QWEDIT"
                            font.pixelSize: 14
                            font.weight: Font.Bold
                            font.letterSpacing: 1.5
                            color: "#f4f4f5"
                        }
                        Rectangle {
                            height: 20
                            width: statusLbl.implicitWidth + 14
                            radius: win.smallRadius
                            color: !backend.serverOnline ? "#27272a"
                                 : backend.busy ? theme.accent
                                 : backend.modelLoaded ? "#14532d" : "#422006"
                            Label {
                                id: statusLbl
                                anchors.centerIn: parent
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                color: backend.busy ? theme.accentForeground : "#e4e4e7"
                                text: !backend.serverOnline ? qsTr("OFFLINE")
                                    : backend.busy ? qsTr("GENERATING")
                                    : backend.modelLoaded ? qsTr("WARM") : qsTr("UNLOADED")
                            }
                        }

                        // [1] STUDIO / [2] AUTOBRANE mode pills
                        RowLayout {
                            spacing: 4
                            Layout.leftMargin: 6
                            Repeater {
                                model: [
                                    { label: "STUDIO", idx: 0 },
                                    { label: "AUTOBRANE", idx: 1 }
                                ]
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool sel: win.activeTab === modelData.idx
                                    height: 28
                                    width: tabLbl.implicitWidth + 18
                                    radius: win.smallRadius
                                    color: sel
                                        ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.24)
                                        : "#18181b"
                                    border.width: 1
                                    border.color: sel ? theme.accent : "#27272a"
                                    RowLayout {
                                        id: tabLbl
                                        anchors.centerIn: parent
                                        spacing: 5
                                        Label {
                                            text: modelData.label
                                            font.family: "monospace"
                                            font.pixelSize: 10
                                            font.weight: sel ? Font.Bold : Font.Medium
                                            color: sel ? "#ffffff" : "#a1a1aa"
                                        }
                                        Rectangle {
                                            visible: modelData.idx === 1 && backend.autobraneLockCount > 0
                                            height: 15
                                            width: lkLbl.implicitWidth + 8
                                            radius: 3
                                            color: "#fbbf24"
                                            Label {
                                                id: lkLbl
                                                anchors.centerIn: parent
                                                text: backend.autobraneLockCount + "L"
                                                font.family: "monospace"
                                                font.pixelSize: 9
                                                font.bold: true
                                                color: "#18181b"
                                            }
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: win.activeTab = modelData.idx
                                    }
                                }
                            }
                        }
                    }

                    // Model selector
                    ComboBox {
                        id: modelCombo
                        Layout.preferredWidth: 195
                        Layout.preferredHeight: 34
                        model: backend.availableModels.length > 0 ? backend.availableModels : ["(no models)"]
                        currentIndex: backend.selectedModelIndex
                        enabled: !backend.serverOwned && backend.availableModels.length > 0
                        Material.roundedScale: win.smallRadius
                        onActivated: idx => backend.selectedModelIndex = idx
                    }

                    // GPU selector (choose target GPU before starting or switch live when online)
                    ComboBox {
                        id: gpuCombo
                        Layout.preferredWidth: 195
                        Layout.preferredHeight: 34
                        model: backend.availableDevices.length > 0 ? backend.availableDevices : ["GPU 0"]
                        currentIndex: backend.selectedDeviceIndex
                        enabled: !backend.busy && backend.availableDevices.length > 0
                        Material.roundedScale: win.smallRadius
                        onActivated: idx => backend.selectedDeviceIndex = idx
                        ToolTip.visible: hovered
                        ToolTip.text: qsTr("Select CUDA GPU (switches live when server is online)")
                    }

                    // Active GPU VRAM Gauge
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.maximumWidth: 280
                        spacing: 3

                        RowLayout {
                            Layout.fillWidth: true
                            Label {
                                text: backend.gpuName
                                font.pixelSize: 11
                                color: "#a1a1aa"
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            Label {
                                property string _lang: translator.language
                                font.pixelSize: 11
                                font.family: "monospace"
                                color: "#e4e4e7"
                                text: {
                                    var _ = _lang
                                    var eng = (backend.vramEngineMib / 1024.0).toLocaleString(Qt.locale(), 'f', 2)
                                    var used = (backend.vramUsedMib / 1024.0).toLocaleString(Qt.locale(), 'f', 2)
                                    var tot = (backend.vramTotalMib / 1024.0).toLocaleString(Qt.locale(), 'f', 1)
                                    return eng + " / " + used + " / " + tot + " GiB"
                                }
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            height: 6
                            radius: win.smallRadius
                            color: "#27272a"
                            clip: true

                            // Total GPU VRAM in use
                            Rectangle {
                                height: parent.height
                                width: backend.vramTotalMib > 0
                                       ? parent.width * Math.min(1.0, backend.vramUsedMib / backend.vramTotalMib)
                                       : 0
                                color: "#52525b"
                            }
                            // Qwedit engine slice
                            Rectangle {
                                height: parent.height
                                width: backend.vramTotalMib > 0
                                       ? parent.width * Math.min(1.0, backend.vramEngineMib / backend.vramTotalMib)
                                       : 0
                                color: theme.accent
                            }
                            // 6 GiB soft budget marker
                            Rectangle {
                                x: backend.vramTotalMib > 0 ? parent.width * (6144.0 / backend.vramTotalMib) : 0
                                width: 1
                                height: parent.height
                                color: "#f4f4f5"
                                opacity: 0.45
                            }
                        }
                    }

                    Item { Layout.fillWidth: true }

                    // Server & VRAM Controls
                    Button {
                        flat: true
                        text: backend.serverOwned ? qsTr("Stop Server") : qsTr("Start Server")
                        Material.roundedScale: win.smallRadius
                        onClicked: backend.toggleServer()
                    }
                    Button {
                        flat: true
                        enabled: backend.serverOnline && !backend.busy
                        text: backend.modelLoaded ? qsTr("Unload (0 B)") : qsTr("Load VRAM")
                        Material.roundedScale: win.smallRadius
                        onClicked: backend.toggleVramLoad()
                    }
                    Button {
                        flat: true
                        text: qsTr("Copy API")
                        Material.roundedScale: win.smallRadius
                        onClicked: backend.copyApiCurl(promptEdit.text, win.imgWidth, win.imgHeight,
                                                       win.imgSteps, win.imgCfg, seedEdit.text)
                    }
                    Button {
                        flat: true
                        text: qsTr("Logs")
                        highlighted: win.logsVisible
                        Material.roundedScale: win.smallRadius
                        onClicked: win.logsVisible = !win.logsVisible
                    }
                    Button {
                        flat: true
                        text: "?"
                        implicitWidth: 34
                        Material.roundedScale: win.smallRadius
                        onClicked: win.helpVisible = !win.helpVisible
                    }
                }
            }

            // --- ERROR BANNER ---
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: backend.errorText.length > 0 ? 36 : 0
                visible: backend.errorText.length > 0
                color: "#450a0a"
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 12
                    Label {
                        text: backend.errorText
                        color: "#fecaca"
                        font.pixelSize: 12
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Button {
                        flat: true
                        text: "×"
                        onClicked: backend.clearError()
                    }
                }
            }

            // --- MAIN STACKED WORKSPACE ([0] STUDIO | [1] AUTOBRANE) ---
            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: win.activeTab

                // [0] STUDIO WORKSPACE
                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 0

                // LEFT CONTROL RAIL
                Rectangle {
                    Layout.preferredWidth: 356
                    Layout.fillHeight: true
                    color: "#121215"

                    Rectangle {
                        anchors.top: parent.top
                        anchors.bottom: parent.bottom
                        anchors.right: parent.right
                        width: 1
                        color: "#27272a"
                    }

                    ScrollView {
                        anchors.fill: parent
                        contentWidth: availableWidth
                        clip: true

                        ColumnLayout {
                            width: parent.width
                            spacing: 12

                            Item { height: 10 }

                            // Prompt Header + JSON Layout helper
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                Label {
                                    text: qsTr("Prompt")
                                    font.pixelSize: 12
                                    font.weight: Font.DemiBold
                                    color: "#a1a1aa"
                                    Layout.fillWidth: true
                                }
                                Rectangle {
                                    height: 24
                                    width: jsonBtnLbl.implicitWidth + 16
                                    radius: win.smallRadius
                                    color: "#18181b"
                                    border.width: 1
                                    border.color: "#3f3f46"
                                    Label {
                                        id: jsonBtnLbl
                                        anchors.centerIn: parent
                                        text: qsTr("JSON Layout")
                                        font.pixelSize: 11
                                        color: "#d4d4d8"
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            promptEdit.text = backend.sampleJsonLayout()
                                            promptEdit.forceActiveFocus()
                                        }
                                    }
                                }
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                Layout.preferredHeight: 156
                                radius: theme.radius
                                color: "#18181b"
                                border.width: 1
                                border.color: promptEdit.activeFocus ? theme.accent : "#27272a"

                                ScrollView {
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    TextArea {
                                        id: promptEdit
                                        wrapMode: TextArea.Wrap
                                        font.pixelSize: 13
                                        color: "#f4f4f5"
                                        background: null
                                        placeholderText: qsTr("Describe what to generate, or click JSON Layout for exact bounding boxes...")
                                        placeholderTextColor: "#71717a"
                                    }
                                }
                            }

                            // Negative prompt (shown when CFG > 1.0)
                            TextField {
                                id: negEdit
                                visible: win.imgCfg > 1.05
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                placeholderText: qsTr("Negative prompt")
                                font.pixelSize: 12
                                Material.roundedScale: win.smallRadius
                            }

                            // Resolution Presets
                            Label {
                                Layout.leftMargin: 16
                                text: qsTr("Resolution")
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                                color: "#a1a1aa"
                            }

                            GridLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                columns: 3
                                columnSpacing: 6
                                rowSpacing: 6

                                Repeater {
                                    model: [
                                        { w: 512,  h: 512,  label: "512×512" },
                                        { w: 768,  h: 768,  label: "768×768" },
                                        { w: 1024, h: 1024, label: "1024×1024" },
                                        { w: 1024, h: 768,  label: "1024×768" },
                                        { w: 768,  h: 1024, label: "768×1024" },
                                        { w: 1280, h: 768,  label: "1280×768" }
                                    ]
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property bool active: win.imgWidth === modelData.w && win.imgHeight === modelData.h
                                        Layout.fillWidth: true
                                        height: 30
                                        radius: win.smallRadius
                                        color: active ? theme.accent : "#18181b"
                                        border.width: 1
                                        border.color: active ? theme.accent : "#27272a"

                                        Label {
                                            anchors.centerIn: parent
                                            text: modelData.label
                                            font.pixelSize: 11
                                            font.family: "monospace"
                                            font.weight: active ? Font.Bold : Font.Normal
                                            color: active ? theme.accentForeground : "#d4d4d8"
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                win.imgWidth = modelData.w
                                                win.imgHeight = modelData.h
                                            }
                                        }
                                    }
                                }
                            }

                            // Steps Selector
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                Label {
                                    text: qsTr("Steps")
                                    font.pixelSize: 12
                                    font.weight: Font.DemiBold
                                    color: "#a1a1aa"
                                    Layout.fillWidth: true
                                }
                                Label {
                                    property string _lang: translator.language
                                    text: qsTr("%n steps", "", win.imgSteps)
                                    font.pixelSize: 11
                                    color: "#71717a"
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                spacing: 6
                                Repeater {
                                    model: [3, 4, 8, 20, 50]
                                    delegate: Rectangle {
                                        required property int modelData
                                        readonly property bool active: win.imgSteps === modelData
                                        Layout.fillWidth: true
                                        height: 30
                                        radius: win.smallRadius
                                        color: active ? theme.accent : "#18181b"
                                        border.width: 1
                                        border.color: active ? theme.accent : "#27272a"
                                        Label {
                                            anchors.centerIn: parent
                                            text: modelData.toString()
                                            font.pixelSize: 12
                                            font.family: "monospace"
                                            font.weight: active ? Font.Bold : Font.Normal
                                            color: active ? theme.accentForeground : "#d4d4d8"
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                win.imgSteps = modelData
                                                if (modelData <= 8) win.imgCfg = 1.0
                                            }
                                        }
                                    }
                                }
                            }

                            // Guidance Scale
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                Label {
                                    text: qsTr("Guidance (CFG)")
                                    font.pixelSize: 12
                                    font.weight: Font.DemiBold
                                    color: "#a1a1aa"
                                    Layout.fillWidth: true
                                }
                                Label {
                                    property string _lang: translator.language
                                    text: {
                                        var _ = _lang
                                        return win.imgCfg.toLocaleString(Qt.locale(), 'f', 1)
                                    }
                                    font.pixelSize: 12
                                    font.family: "monospace"
                                    color: "#e4e4e7"
                                }
                            }

                            Slider {
                                Layout.fillWidth: true
                                Layout.leftMargin: 12
                                Layout.rightMargin: 12
                                from: 1.0
                                to: 5.0
                                stepSize: 0.5
                                value: win.imgCfg
                                onMoved: win.imgCfg = value
                            }

                            // Seed
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                spacing: 8
                                TextField {
                                    id: seedEdit
                                    Layout.fillWidth: true
                                    placeholderText: qsTr("Seed") + " (" + qsTr("Random") + ")"
                                    font.pixelSize: 12
                                    font.family: "monospace"
                                    Material.roundedScale: win.smallRadius
                                }
                                Button {
                                    flat: true
                                    text: "↻"
                                    implicitWidth: 44
                                    Material.roundedScale: win.smallRadius
                                    onClicked: seedEdit.text = ""
                                }
                            }

                            // Primary Generate / Cancel CTA
                            Rectangle {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                height: 42
                                radius: theme.radius
                                color: backend.busy ? "#991b1b" : theme.accent
                                opacity: (!backend.serverOnline && !backend.busy) ? 0.45 : 1.0

                                Label {
                                    anchors.centerIn: parent
                                    text: backend.busy ? qsTr("Cancel") : qsTr("Generate")
                                    font.pixelSize: 14
                                    font.weight: Font.Bold
                                    color: backend.busy ? "#ffffff" : theme.accentForeground
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: win.triggerGenerate()
                                }
                            }

                            // Progress bar when generating
                            ColumnLayout {
                                visible: backend.busy
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                spacing: 4
                                ProgressBar {
                                    Layout.fillWidth: true
                                    indeterminate: backend.progressTotal <= 0
                                    from: 0
                                    to: Math.max(1, backend.progressTotal)
                                    value: backend.progressStep
                                }
                                Label {
                                    text: backend.progressMessage
                                    font.pixelSize: 11
                                    color: "#a1a1aa"
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                            }

                            // Save Button
                            Button {
                                Layout.fillWidth: true
                                Layout.leftMargin: 16
                                Layout.rightMargin: 16
                                enabled: backend.currentImagePath.length > 0
                                text: qsTr("Save") + " (Ctrl+S)"
                                Material.roundedScale: theme.radius
                                onClicked: backend.saveCurrentImage()
                            }

                            Item { height: 12 }
                        }
                    }
                }

                // RIGHT IMAGE STAGE + HISTORY STRIP
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 0

                    // Canvas Area
                    Item {
                        Layout.fillWidth: true
                        Layout.fillHeight: true

                        Image {
                            id: mainImg
                            anchors.fill: parent
                            anchors.margins: 20
                            fillMode: Image.PreserveAspectFit
                            asynchronous: true
                            cache: false
                            smooth: true
                            source: backend.currentImagePath.length > 0 ? ("file://" + backend.currentImagePath) : ""
                        }

                        // Empty state
                        ColumnLayout {
                            anchors.centerIn: parent
                            visible: backend.currentImagePath.length === 0
                            spacing: 10
                            Label {
                                Layout.alignment: Qt.AlignHCenter
                                text: "QWEDIT"
                                font.pixelSize: 28
                                font.weight: Font.Bold
                                font.letterSpacing: 4
                                color: "#27272a"
                            }
                            Label {
                                Layout.alignment: Qt.AlignHCenter
                                text: qsTr("Enter a prompt and press Ctrl+Enter to generate")
                                font.pixelSize: 13
                                color: "#71717a"
                            }
                        }

                        // Floating telemetry strip
                        Rectangle {
                            visible: backend.currentMeta.length > 0
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.bottom: parent.bottom
                            anchors.bottomMargin: 12
                            height: 28
                            width: Math.min(parent.width - 32, metaLbl.implicitWidth + 24)
                            radius: theme.radius
                            color: "#cc18181b"
                            border.width: 1
                            border.color: "#27272a"

                            Label {
                                id: metaLbl
                                anchors.centerIn: parent
                                text: backend.currentMeta
                                font.pixelSize: 11
                                font.family: "monospace"
                                color: "#d4d4d8"
                                elide: Text.ElideMiddle
                            }
                        }

                        // Toast notification
                        Rectangle {
                            visible: win.toastText.length > 0
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.top: parent.top
                            anchors.topMargin: 14
                            height: 30
                            width: toastLbl.implicitWidth + 24
                            radius: theme.radius
                            color: theme.accent
                            Label {
                                id: toastLbl
                                anchors.centerIn: parent
                                text: win.toastText
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                                color: theme.accentForeground
                            }
                        }
                    }

                    // History Thumbnail Strip
                    Rectangle {
                        visible: backend.history.length > 0
                        Layout.fillWidth: true
                        Layout.preferredHeight: 84
                        color: "#121215"

                        Rectangle {
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            height: 1
                            color: "#27272a"
                        }

                        ListView {
                            anchors.fill: parent
                            anchors.margins: 8
                            orientation: ListView.Horizontal
                            spacing: 8
                            clip: true
                            model: backend.history
                            delegate: Rectangle {
                                required property var modelData
                                required property int index
                                width: 68
                                height: 68
                                radius: win.smallRadius
                                color: "#18181b"
                                border.width: index === backend.historyIndex ? 2 : 1
                                border.color: index === backend.historyIndex ? theme.accent : "#27272a"
                                clip: true

                                Image {
                                    anchors.fill: parent
                                    anchors.margins: 2
                                    fillMode: Image.PreserveAspectCrop
                                    source: "file://" + modelData.path
                                    asynchronous: true
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: backend.selectHistory(index)
                                }
                            }
                        }
                    }

                    // Collapsible Server Console Drawer
                    Rectangle {
                        visible: win.logsVisible
                        Layout.fillWidth: true
                        Layout.preferredHeight: 180
                        color: "#09090b"

                        Rectangle {
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            height: 1
                            color: "#27272a"
                        }

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 4
                            Label {
                                text: qsTr("Server Console")
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                color: "#a1a1aa"
                            }
                            ScrollView {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                TextArea {
                                    readOnly: true
                                    text: backend.consoleLog
                                    font.family: "monospace"
                                    font.pixelSize: 11
                                    color: "#a1a1aa"
                                    background: null
                                }
                            }
                        }
                    }
                }
                } // end [0] STUDIO WORKSPACE

                // [1] AUTOBRANE 3D VISUAL CORTICAL STACK
                AutobraneTab {
                    id: autobraneTab
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    onRequestRegenerateSameSeed: {
                        var p = promptEdit.text.trim().length > 0 ? promptEdit.text : backend.autobranePrompt
                        var s = backend.lastSeed.length > 0 ? backend.lastSeed
                              : (backend.autobraneSeed.length > 0 ? backend.autobraneSeed : seedEdit.text)
                        if (p.length > 0) {
                            promptEdit.text = p
                            seedEdit.text = s
                            backend.generate(p, negEdit.text, win.imgWidth, win.imgHeight,
                                             win.imgSteps, win.imgCfg, s)
                        }
                    }
                }
            } // end StackLayout
        }

        // --- KEYBOARD SHORTCUTS OVERLAY (?) ---
        Rectangle {
            visible: win.helpVisible
            anchors.fill: parent
            color: "#b3000000"

            MouseArea {
                anchors.fill: parent
                onClicked: win.helpVisible = false
            }

            Rectangle {
                anchors.centerIn: parent
                width: 420
                height: helpCol.implicitHeight + 40
                radius: theme.radius
                color: "#18181b"
                border.width: 1
                border.color: "#3f3f46"

                ColumnLayout {
                    id: helpCol
                    anchors.fill: parent
                    anchors.margins: 20
                    spacing: 10

                    Label {
                        text: qsTr("Shortcuts")
                        font.pixelSize: 16
                        font.weight: Font.Bold
                        color: "#f4f4f5"
                    }

                    Repeater {
                        model: [
                            ["1 / 2",              "Switch Studio / Autobrane"],
                            ["Ctrl+Enter / Space", qsTr("Generate") + " / " + qsTr("Cancel")],
                            ["Ctrl+S",             qsTr("Save")],
                            ["L",                  qsTr("Load VRAM") + " / " + qsTr("Unload (0 B)")],
                            ["C",                  qsTr("Copy API")],
                            ["[ / ]",              "Previous / next history image"],
                            ["G",                  qsTr("Logs")],
                            ["?",                  qsTr("Shortcuts")],
                            ["Q",                  qsTr("Quit")]
                        ]
                        delegate: RowLayout {
                            required property var modelData
                            Layout.fillWidth: true
                            Rectangle {
                                width: 145
                                height: 24
                                radius: win.smallRadius
                                color: "#27272a"
                                Label {
                                    anchors.centerIn: parent
                                    text: modelData[0]
                                    font.family: "monospace"
                                    font.pixelSize: 11
                                    color: theme.accent
                                }
                            }
                            Label {
                                text: modelData[1]
                                font.pixelSize: 12
                                color: "#e4e4e7"
                                Layout.fillWidth: true
                            }
                        }
                    }
                }
            }
        }
    }
}
