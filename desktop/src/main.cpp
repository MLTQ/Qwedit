// qwedit — native Qt Quick Omarchy studio for local GPU image generation.

#include <QGuiApplication>
#include <QIcon>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QUrl>

#include "backend.h"
#include "portalfilepicker.h"
#include "theme.h"
#include "translator.h"
#include "xenobrane_flight.h"

int main(int argc, char *argv[]) {
    QGuiApplication app(argc, argv);
    app.setApplicationName("qwedit");
    app.setApplicationVersion("0.1.0");
    app.setDesktopFileName("qwedit");
    app.setWindowIcon(QIcon::fromTheme("qwedit"));

    QQuickStyle::setStyle("Material");
    qmlRegisterType<XenobraneFlightItem>("Qwedit", 1, 0, "AutobraneFlight");

    Translator translator;
    app.installTranslator(&translator);

    Theme theme;
    PortalFilePicker picker;
    Backend backend(&picker);

    QQmlApplicationEngine engine;
    QObject::connect(&translator, &Translator::changed, &engine, &QQmlEngine::retranslate);
    engine.rootContext()->setContextProperty("translator", &translator);
    engine.rootContext()->setContextProperty("theme", &theme);
    engine.rootContext()->setContextProperty("backend", &backend);
    engine.load(QUrl("qrc:/Main.qml"));
    if (engine.rootObjects().isEmpty())
        return 1;

    return app.exec();
}
